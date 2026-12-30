#!/usr/bin/env python3
"""Compile one .sel program for every target and check that the answers are the same.

    python3 tools/compare.py prog.sel [--data in.npz] [--seed N] [--sidecar chip.json]
    python3 tools/compare.py --random 200 --seed 7      # random programs
    python3 tools/compare.py --suite ../sel/conformance/suite.json

It reads the compilers from checkouts of sel, sel2metal and sel2rtl beside this
repository, or from the directory given with --compilers, and builds none of
them: `make` in sel2metal makes the cpu and Metal targets, `make WASM=1` the
WebAssembly one. It needs numpy, and jax and scipy for sel.

Two references, the sel interpreter and sel2metal on cpu, are compared first;
every other target is then compared with them. One line per target says `same`,
`other minimum`, `different`, `refused` or `not run`. Only the first two count
as an answer. owl/behaviors/compare-targets.md is the whole rule.

A program may say, in a comment that starts a line:

    -- compare: unique f                        another minimum of f is a failure
    -- compare: tolerance y 1e-3 because ...    y magnifies small differences
    -- compare: refused because ...             every target should refuse this

--known FILE lists disagreements that do not fail, one a line, as
`case | target | reason`, where the reason is part of the reported one. A listed
one that now agrees fails.

Exit status: 0 the answers are the same, 1 they are not or too little ran to
say, 2 the question could not be asked.
"""
import argparse
import concurrent.futures
import dataclasses
import json
import math
import multiprocessing
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
import types
import unicodedata

import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent

SAME, OTHER, DIFFERENT = "same", "other minimum", "different"
REFUSED, NOT_RUN = "refused", "not run"
WORST = [SAME, OTHER, REFUSED, DIFFERENT]
UNLIKE = "{} disagrees with it: see that line"

# owl/behaviors/compare-targets.md, "tolerances": where no compiler's spec states one.
VALUE_TOL = 1e-10
OBJECTIVE_TOL = 1e-7
FEASIBLE = 1e-6

GPU = ["metal-f32", "metal-df64", "cuda-f64", "cuda-df64", "cuda-f32", "cuda-tc", "webgpu-f32"]
SINGLE = {"metal-f32", "cuda-f32", "cuda-tc", "webgpu-f32"}
TARGETS = ["sel compile", "cpu-wasm-f64", *GPU, "verilog"]
REFERENCES = ["sel", "cpu"]

# A strategy that evaluates a selection at its start and takes no step.
HOLD = "sgd(0.0, 1)"
HOLD_GAME = "gda(0.0, 1)"
SECONDS = 300           # the longest one build or run may take


class Usage(Exception):
    """The question could not be asked: exit 2."""


# --- a case -------------------------------------------------------------------

@dataclasses.dataclass
class Case:
    id: str
    source: str
    data: dict = dataclasses.field(default_factory=dict)
    seed: int = 0
    sidecar: dict = None
    only: list = None               # compare these names, not every definition
    expect_refused: bool = False
    base: pathlib.Path = None       # where the program's own files are

    def __post_init__(self):
        self.unique, self.wider = set(), {}
        for line in re.findall(r"^[ \t]*--[ \t]*compare:[ \t]*(.*?)[ \t]*$", self.source, re.M):
            if m := re.fullmatch(r"unique (\S+)", line):
                self.unique.add(m[1])
            elif m := re.fullmatch(r"tolerance (\S+) (\S+) because (.+)", line):
                try:
                    self.wider[m[1]] = (float(m[2]), m[3])
                except ValueError:
                    raise Usage(f"{self.id}: {m[2]} is not a tolerance")
            elif re.fullmatch(r"refused because .+", line):
                self.expect_refused = True
            else:
                raise Usage(f"{self.id}: cannot read '-- compare: {line}'")
        self.defs = definitions(self.source)
        for name in [*self.unique, *self.wider]:
            if name not in self.defs:
                raise Usage(f"{self.id}: '-- compare:' names {name}, which the program "
                            "does not define")
        self.names = [n for n, d in self.defs.items() if not d.function]
        if self.only is not None:
            self.names = [n for n in self.names if n in self.only]


@dataclasses.dataclass
class Definition:
    text: str
    function: bool      # it takes arguments, so it has no answer of its own


def definitions(source):
    """The program's top-level definitions by name. It is read as text, not by
    either compiler's parser, so neither decides what is compared."""
    out = {}
    # both compilers call a Greek letter by its name: α is alpha
    code = re.sub("[\u0391-\u03c9]", lambda m: unicodedata.name(m[0]).split()[-1].lower()
                  if "SMALL" in unicodedata.name(m[0], "") else m[0], re.sub(r"--.*", "", source))
    for statement in re.split(r"\n(?=\S)", "\n" + code):
        m = re.match(r"\s*([^\W\d]\w*)\s*(\([^)]*\))?\s*(\[[^=\n]*?\])?\s*=(?!=)", statement)
        if not m:
            continue
        old = out.get(m[1])
        out[m[1]] = Definition((old.text if old else "") + statement[m.end():] + " " + (m[3] or ""),
                               bool(m[2]) or bool(old and old.function))
    return out


def reaches(case, name):
    """The program's own names that `name` depends on, itself included."""
    seen, todo = set(), [name]
    while todo:
        n = todo.pop()
        if n in seen or n not in case.defs:
            continue
        seen.add(n)
        words = set(re.findall(r"[^\W\d]\w*", case.defs[n].text))
        todo += words
        # `@ ||y - X ?w||` makes w a name the rest of the program can use
        todo += [d for d, v in case.defs.items() if words & set(re.findall(r"\?(\w+)", v.text))]
    return seen


def draws(source):
    """What in the program draws its own random numbers, or None. rng, rngstep
    and rngunit give the same bits everywhere and are not among them."""
    code = re.sub(r"--.*", "", source)
    for pattern, what in ((r"~\s*(?:N|U)\b", "a draw from a distribution"),
                          (r"\bvia\b[^\n]*\bseeds\b", "random starting points ('seeds')"),
                          (r"\bvia\b[^\n]*\bbatch\b", "random batches ('batch')"),
                          (r"^\w+\([^)]*\)\s*\?[^=\n]*\[[^\]]*,", "a module's random starting weights")):
        if re.search(pattern, code, re.M):
            return what
    return None


# --- answers ------------------------------------------------------------------

@dataclasses.dataclass
class Value:
    value: np.ndarray


@dataclasses.dataclass
class Solve:
    verdict: bool               # does the build claim an answer; None: it gives no verdict
    point: dict                 # unknown -> array; None: it gives no solution
    objective: float = None     # None: it reports none
    violation: float = 0.0


@dataclasses.dataclass
class Refusal:
    reason: str


@dataclasses.dataclass
class Crash:
    reason: str


@dataclasses.dataclass
class Run:
    """What one build gave for one case."""
    answers: dict = dataclasses.field(default_factory=dict)
    where: str = ""             # the hardware and software that ran it
    not_run: str = None         # why nothing ran
    no_build: object = None     # a Refusal or a Crash of the whole build

    def answered(self, name):
        return isinstance(self.answers.get(name), (Value, Solve))


NOTHING = Refusal("it is not a number or an array")


def one_line(text, width=200):
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[:width - 3] + "..."


def every(case, what):
    return Run({n: what for n in case.names})


# --- the sel interpreter ------------------------------------------------------

def strategy(case, name, points, solver=None):
    """A `via` line for one selection that starts at `points`: its own solver,
    or `solver`, with the options of its own line that are not a start."""
    own, lines = None, re.sub(r"--.*", "", case.source)
    for m in re.finditer(rf"^{re.escape(name)}[ \t]+via[ \t]+(.*(?:\n[ \t]+\S.*)*)", lines, re.M):
        own = " ".join(m[1].split())
    if solver == HOLD and re.match(r"\s*(@\+?|[_^])\s*(\[[^=]*?\])?\s*(@\+?|[_^])\s*\[", case.defs[name].text):
        solver = HOLD_GAME          # a minimum over a maximum, or the other way round
    options = ""
    if own:
        key = re.search(r"\s(?=(?:disc|quad|samples|iterations|steps|start|warmup|wd|clip|"
                        r"decay|measure|workers)\b)", own)
        head, options = (own[:key.start()], own[key.start():]) if key else (own, "")
        options = re.sub(r"\sstart\s+(?:\w+\s*:\s*)?.*?(?=\s(?:disc|quad|samples|iterations|"
                         r"steps|start|warmup|wd|clip|decay|measure|workers)\b|$)", "", options)
        if solver:                  # options that only a descent reads
            options = re.sub(r"\s(?:steps|warmup|wd|clip|decay|iterations)\s+\S+", "", options)
        solver = solver or head
    for unknown, at in points.items():
        if np.ndim(at) == 1 and "disc" not in options and \
                re.search(rf"\b{re.escape(unknown)}\s*:[^,\]]*->", case.defs[name].text):
            options += f" disc {unknown}: cheb({np.size(at)})"
    return (solver or "lbfgs(100) >> newton(25)") + options


def keep_compiled(kept=[]):
    """jax compiles the same few computations again for every target compared:
    keep them on disk for as long as this process and its workers run."""
    if "JAX_COMPILATION_CACHE_DIR" not in os.environ:
        kept.append(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
        os.environ["JAX_COMPILATION_CACHE_DIR"] = kept[0].name
        os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"


class Sel:
    """The interpreter, in this process."""
    name = "sel"

    def __init__(self, root):
        self.root, self.sel = root, None
        if (root / "sel" / "src" / "sel").is_dir():
            sys.path.insert(0, str(root / "sel" / "src"))
        keep_compiled()
        try:
            import sel
            self.sel = sel
            self.where = f"sel {getattr(sel, '__version__', '')} on this processor".replace("  ", " ")
        except ImportError as e:
            self.missing = f"sel cannot be imported from {root / 'sel'}: {e}"

    def deliberate(self, error):
        from sel import lexer, parser
        return isinstance(error, (self.sel.SelError, parser.ParseError, lexer.LexError))

    def failure(self, error):
        if self.deliberate(error):
            return Refusal(one_line(error))
        return Crash(f"crashed: {type(error).__name__}: {one_line(error)}")

    def program(self, case):
        return self.sel.Program(case.source, data=dict(case.data), seed=case.seed,
                                base_dir=str(case.base) if case.base else None)

    @staticmethod
    def solved(w):
        point = {}
        for k, v in w.values.items():
            point[k] = np.asarray(getattr(v, "coefficients", v), dtype=float)
        return Solve(bool(w.converged), point, float(w.objective), float(w.violation or 0.0))

    def run(self, case):
        if self.sel is None:
            return Run(not_run=self.missing)
        try:
            p = self.program(case)
            chosen = {n for n in p.selections() if isinstance(p[n], self.sel.values.Selection)}
        except Exception as e:
            return dataclasses.replace(every(case, self.failure(e)), where=self.where)
        run = Run(where=self.where)
        for n in case.names:
            if n in chosen:
                try:
                    run.answers[n] = self.solved(p.run(n))
                except Exception as e:
                    run.answers[n] = self.failure(e)
        self.read(p, case, run)
        return run

    @staticmethod
    def number(v):
        """A function, a module or a data set has no answer of its own."""
        try:
            return NOTHING if callable(v) else Value(np.asarray(v, dtype=float))
        except (TypeError, ValueError):
            return NOTHING

    def read(self, p, case, run):
        """Every definition that is not a selection, as p now has it."""
        for n in case.names:
            if n not in run.answers:
                try:
                    run.answers[n] = self.number(p.eval(n))
                except Exception as e:
                    run.answers[n] = self.failure(e)

    def place(self, case, points):
        """The program with these solutions put into its selections: what each
        selection's objective and constraints are there, and every other value."""
        run, p = Run(where=self.where), self.program(case)
        for n in [n for n in case.names if n in points]:
            try:
                via = strategy(case, n, points[n], HOLD)
                run.answers[n] = self.solved(p.run(n, via=via, start=points[n]))
            except Exception as e:
                run.answers[n] = self.failure(e)
        self.read(p, case, run)
        return run

    def resolve(self, case, points, name):
        """Solve `name` again from points[name]. (answer, a lower objective
        nearby or None)"""
        try:
            p = self.program(case)
            for n in [n for n in case.names if n in points and n != name]:
                p.run(n, via=strategy(case, n, points[n], HOLD), start=points[n])
            w = p.run(name, via=strategy(case, name, points[name]), start=points[name])
            return self.solved(w), lower_nearby(w)
        except Exception as e:
            return self.failure(e), None


def lower_nearby(w):
    """A better objective at a feasible point close to a witness's, or None:
    random and axis directions at 1e-2 to 1e-5 of the answer's size."""
    if w.problem is None or w.point is None:
        return None
    x = np.asarray(w.point, dtype=float)
    if x.size == 0 or not np.all(np.isfinite(x)):
        return None
    rng = np.random.default_rng(0)
    base, steps = max(1.0, float(np.abs(x).max())), []
    for r in (1e-2, 1e-3, 1e-4, 1e-5):
        d = rng.normal(size=(64, x.size))
        steps.append(r * base * d / np.linalg.norm(d, axis=1, keepdims=True))
        for k in rng.permutation(x.size)[:64]:      # the axes reach the faces of a box
            d = np.zeros((2, x.size))
            d[:, k] = r * base, -r * base
            steps.append(d)
    near = w.problem.pull_back(x + np.vstack(steps))
    eq, ineq = w.problem.constraints(near)
    ok = (np.abs(eq).max(axis=-1, initial=0.0) <= 1e-9) & (ineq.max(axis=-1, initial=-1.0) <= 0.0)
    ok &= np.linalg.norm(near - x, axis=1) <= 2e-2 * base * math.sqrt(x.size)
    if not ok.any():
        return None
    down = -1.0 if w.kind in ("argmax", "max") else 1.0
    here = down * float(w.problem.objective(x))
    there = down * np.asarray(w.problem.objective(near[ok]), dtype=float)
    there = there[np.isfinite(there)]
    if not there.size:
        return None
    drop, spread = here - there.min(), max(there.max(), here) - min(there.min(), here)
    if drop > 1e-6 * spread and drop > 1e-10 * max(1.0, abs(here)):
        return down * float(there.min())
    return None


# --- sel compile --------------------------------------------------------------

def dotted(params):
    """A module's parameters are a dictionary inside this one: net.w, net.b."""
    for k, v in params.items():
        if isinstance(v, dict):
            yield from ((f"{k}.{inner}", x) for inner, x in dotted(v))
        else:
            yield k, v


class SelCompile:
    """The Python module `sel compile` writes, run in this process."""
    name = "sel compile"

    def __init__(self, reference):
        self.ref = reference

    def emit(self, case):
        from sel.compiler import compile_source
        return compile_source(case.source, dict(case.data) or None, seed=case.seed,
                              base_dir=str(case.base) if case.base else None)

    def failure(self, error):
        from sel.compiler import CompileError
        if self.ref.deliberate(error) or isinstance(error, (CompileError, NotImplementedError)):
            return Refusal(one_line(error))
        last = traceback.extract_tb(error.__traceback__)[-1]
        if last.filename == "compared.py" and self.code[last.lineno - 1].lstrip().startswith("raise "):
            return Refusal(one_line(error))         # the module's own check, not a crash
        return Crash(f"crashed: {type(error).__name__}: {one_line(error)}")

    def run(self, case):
        if self.ref.sel is None:
            return Run(not_run=self.ref.missing)
        where = "its module, on this processor"
        try:
            module = types.ModuleType("compared")
            text = self.emit(case)
            self.code = text.splitlines()
            exec(compile(text, "compared.py", "exec"), module.__dict__)
            made = module.program(**{k: np.asarray(v) for k, v in case.data.items()
                                     if k in module.program.__kwdefaults__
                                     or k in module.program.__code__.co_varnames},
                                  seed=case.seed)
        except Exception as e:
            return dataclasses.replace(every(case, self.failure(e)), where=where)
        run = Run(where=where)
        for n in case.names:
            try:
                run.answers[n] = self.answer(made, n)
            except Exception as e:
                run.answers[n] = self.failure(e)
        return run

    @staticmethod
    def answer(made, n):
        if not hasattr(made, n) and not hasattr(made, f"{n}_solve"):
            n += "_"                    # how the module spells a name that Python or it uses
        if hasattr(made, f"{n}_solve"):
            params, info = getattr(made, f"{n}_solve")()
            return Solve(bool(info["converged"]),
                         {k: np.asarray(v, dtype=float) for k, v in dotted(params)},
                         float(info["objective"]))
        if not hasattr(made, n):
            raise NotImplementedError("the module does not define it")
        v = getattr(made, n)
        v = v() if callable(v) else v
        if callable(v):
            raise NotImplementedError("it is a function, which has no answer of its own")
        return Value(np.asarray(v, dtype=float))


# --- sel2metal ----------------------------------------------------------------

ANSWERS = {"stationary", "eigen", "saddle", "root"}     # sel2metal's own list
# how sel2metal says that the hardware, or the build for it, is not here
ABSENT = re.compile(r"this build has no \w+ (?:execution )?backend|GPU (?:device )?(?:is )?unavailable"
                    r"|WebGPU is unavailable|no \w+(?: or \w+)? (?:GPU|device|adapter)")


class Sel2Metal:
    """One backend of the sel2metal command."""

    def __init__(self, root, backend):
        self.name, self.backend = backend, backend
        folder = root / "sel2metal"
        if backend == "cpu-wasm-f64":
            self.backend = "cpu"
            self.program, self.first = folder / "build-wasm" / "sel2metal.js", ["node"]
            self.missing = f"no {self.program}: `make WASM=1` in sel2metal builds it"
            if self.program.exists() and not shutil.which("node"):
                self.missing = "node is not installed"
        else:
            built = [folder / b / "sel2metal" for b in
                     (["build-webgpu"] if backend == "webgpu-f32" else []) +
                     ["build", "build-portable"]]
            self.program = next((b for b in built if b.exists()), built[-2])
            self.first = []
            self.missing = f"no {self.program}: `make` in sel2metal builds it"
        self.ready = self.program.exists() and (not self.first or bool(shutil.which("node")))
        if self.ready and backend in GPU:       # ask once whether the hardware is here
            code, _, err, _ = self.call(Case("probe", "y = 1 + 1\n"), ["y"])
            if code and ABSENT.search(err):
                self.ready, self.missing = False, one_line(err).removeprefix("refused: ")

    def call(self, case, names, extra="", data=()):
        """(exit status, stdout, stderr, arrays)"""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            (tmp / "p.sel").write_text(case.source.rstrip("\n") + "\n" + extra)
            command = [*self.first, str(self.program), "run", str(tmp / "p.sel"), *names,
                       "--backend", self.backend, "--seed", str(case.seed),
                       "--out", str(tmp / "out.npz")]
            data = {**case.data, **dict(data)}
            if data:
                np.savez(tmp / "in.npz", **data)
                command += ["--data", str(tmp / "in.npz")]
            if case.base:
                command += ["--data-dir", str(case.base)]
            try:
                r = subprocess.run(command, capture_output=True, text=True, timeout=SECONDS,
                                   cwd=tmp)
            except subprocess.TimeoutExpired:
                return -1, "", f"gave no answer in {SECONDS} s", {}
            arrays = {}
            if (tmp / "out.npz").exists():
                with np.load(tmp / "out.npz") as z:
                    arrays = {k: np.asarray(z[k]) for k in z.files}
            return r.returncode, r.stdout, r.stderr, arrays

    def run(self, case):
        if not self.ready:
            return Run(not_run=self.missing)
        return self.ask(case, case.names)

    def ask(self, case, names, extra="", data=()):
        """All the names at once; if that is refused, each alone, to see which."""
        code, out, err, arrays = self.call(case, names, extra, data)
        if code == 0:
            return self.parse(names, out, arrays)
        message = one_line(re.sub(r"^(refused|error): ", "", err.strip() or out.strip()))
        if code and ABSENT.search(message):
            return Run(not_run=message)
        if len(names) > 1:
            run = Run()
            for n in names:
                one = self.ask(case, [n], extra, data)
                run.answers.update(one.answers)
                run.where = run.where or one.where
            return run
        # exit 2 is a refusal, and so is a syntax error, which has a place in the text
        told = code == 2 or (code == 1 and re.match(r"error: line \d+", err))
        return Run({n: Refusal(message) if told else Crash(f"crashed: {message or code}")
                    for n in names}, where=self.name)

    def parse(self, names, out, arrays):
        run = Run(where=self.name)
        blocks = re.split(r"^(?=\S)", out, flags=re.M)
        for block in blocks:
            m = re.match(r"(\S+) (?:\((argmin|argmax|min|max)\):|=)", block)
            if not m or m[1] not in names:
                continue
            n, w = m[1], re.search(r"witness: \{(.*)\}", block, re.S)
            backend = re.search(r'backend: "?([^",}]+(?:\([^)]*\))?)', w[1]) if w else None
            if backend:
                run.where = backend[1].strip()
            if not m[2]:
                if n in arrays:
                    run.answers[n] = Value(arrays[n].astype(float))
                continue
            field = lambda k: re.search(rf"{re.escape(k)}: ([^,}}]+)", w[1])
            point = {k[len(n) + 1:]: v.astype(float) for k, v in arrays.items()
                     if k.startswith(n + ".")}
            status = field("status")[1].strip().strip('"')
            violated = field("c_viol")
            run.answers[n] = Solve(status in ANSWERS, point, float(field("objective")[1]),
                                   float(violated[1]) if violated else 0.0)
        for n in names:
            run.answers.setdefault(n, Crash("crashed: exit 0, but it printed no answer"))
        return run

    # as a reference

    def with_starts(self, case, points, solver, only=()):
        extra, data = "", {}
        for n in case.names:
            if n not in points:
                continue
            extra += f"{n} via {strategy(case, n, points[n], None if n in only else solver)}"
            for unknown, at in points[n].items():
                key = f"start_{n}_{unknown}".replace(".", "_")
                extra += f" start {unknown}: {key}"
                data[key] = at
            extra += "\n"
        return extra, data

    def place(self, case, points):
        run = self.ask(case, case.names, *self.with_starts(case, points, HOLD))
        # its projection onto linear equalities may move a point; the objective
        # there is then another point's, and `judge` is told so
        for n, at in points.items():
            a = run.answers.get(n)
            if isinstance(a, Solve):
                a.moved = any(np.shape(a.point.get(k)) != np.shape(v) or not np.allclose(
                    a.point[k], v, rtol=1e-9, atol=1e-9) for k, v in at.items())
        return run

    def resolve(self, case, points, name):
        """sel2metal refuses its own certificate when it finds a lower point
        nearby, and calls the solve `refuted`."""
        run = self.ask(case, [name], *self.with_starts(case, points, HOLD, only=(name,)))
        return run.answers.get(name, Crash("crashed")), None


# --- sel2rtl ------------------------------------------------------------------

class Verilog:
    """sel2rtl's module, in every simulator that is installed."""
    name = "verilog"

    def __init__(self, root):
        self.root = root / "sel2rtl"

    def build(self, case, folder):
        """Build case.sidecar's module and add its answer to the program, as
        the definition `verilog_answer`. (what went wrong or None)"""
        side = case.sidecar
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        (folder / "p.sel").write_text(case.source)
        (folder / "p.json").write_text(json.dumps({**side, "data": "in.npz"}))
        np.savez(folder / "in.npz", **case.data)
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(
            [str(self.root / "src"), str(self.root.parent / "sel" / "src")])}
        try:
            r = subprocess.run([sys.executable, "-m", "sel2rtl.cli", "build", str(folder / "p.sel"),
                                "--data", str(folder / "in.npz"), "--out", str(folder)],
                               capture_output=True, text=True, env=env, timeout=SECONDS)
        except subprocess.TimeoutExpired:
            return Crash(f"crashed: no build in {SECONDS} s")
        text = r.stdout + r.stderr
        if m := re.search(r"REFUSED\. (.*)", text, re.S):
            # too far from the float answer is a wrong answer, not a missing feature
            return (Crash if "refusing the build" in m[1] else Refusal)(one_line(m[1]))
        if not (folder / f"{side['name']}_report.json").exists():
            return Crash(f"crashed: {one_line(text)[-160:]}")
        return None

    def prepare(self, case, folder):
        self.folder, self.stop, self.solved = folder, None, None
        side = case.sidecar
        if side is None:
            return
        if not self.root.is_dir():
            return
        self.stop = self.build(case, folder)
        if self.stop:
            return
        report = json.loads((folder / f"{side['name']}_report.json").read_text())
        constants = {**side.get("constants", {}), **report.get("solved_constants", {})}
        if any(isinstance(v, dict) for v in constants.values()):
            self.stop = Refusal("a solved function is baked in, and its value cannot be "
                                "written back into the program")
            return
        call = side["float_check"]["call"]
        for k, v in constants.items():
            call = call.replace("{" + k + "}", json.dumps(v))
            if k not in case.defs and k not in case.data and "{" + k + "}" not in \
                    side["float_check"]["call"]:
                case.data[k] = np.asarray(v, dtype=float)
        if "solve" in side:
            binds = side["solve"].get("bind", {})
            if set(map(str, binds.values())) <= set(re.findall(r"\w+", json.dumps(binds))) and \
                    all(re.fullmatch(r"\w+", str(v)) for v in binds.values()):
                self.solved = (side["solve"]["target"],
                               {v: np.asarray(report["solved_constants"][k], dtype=float)
                                for k, v in binds.items()})
        case.source = case.source.rstrip("\n") + f"\nverilog_answer = {call}\n"
        case.defs = definitions(case.source)
        case.names.append("verilog_answer")

    def run(self, case):
        if case.sidecar is None:
            return Run(no_build=Refusal("no sidecar, which sets the word format and the error bound"))
        if not self.root.is_dir():
            return Run(not_run=f"no checkout of sel2rtl at {self.root}")
        if self.stop:
            return Run(no_build=self.stop)
        name = case.sidecar["name"]
        ran, skipped, wrong = self.simulate(name)
        if not ran:
            return Run(not_run="no Verilog simulator ran: " + "; ".join(skipped))
        where = " and ".join(ran) + (f" ({'; '.join(skipped)})" if skipped else "")
        if wrong:
            return Run({"verilog_answer": Crash(wrong)}, where=where)
        with np.load(self.folder / f"{name}_traces.npz") as z:
            traces = {k: np.asarray(z[k], dtype=float) for k in z.files if k != "_meta"}
            meta = json.loads(str(z["_meta"]))
        if not meta.get("aligned_with_sel"):
            return Run({"verilog_answer": Refusal("its registers do not line up with sel's steps, "
                                                  "so no value can be compared")}, where=where)
        register = case.sidecar["float_check"]["register"].split("__")[0]
        found = {tuple(map(int, k.split("__")[1:])): v for k, v in traces.items()
                 if k.split("__")[0] == register}
        out = np.full((len(next(iter(found.values()))),
                       *np.max(list(found), axis=0).astype(int) + 1), np.nan) \
            if () not in found else found[()]
        if () not in found:
            for index, v in found.items():
                out[(slice(None), *index)] = v
        run = Run({"verilog_answer": Value(out)}, where=where)
        if self.solved:
            run.answers[self.solved[0]] = Solve(True, self.solved[1])
        return run

    def simulate(self, name):
        """(the simulators that ran, why others did not, the first bit that
        is wrong). The testbench holds the word expected at every step, so
        simulators that each match it match one another."""
        files = [str(self.folder / f"{name}.v"), str(self.folder / f"{name}_tb.v")]
        ran, skipped, wrong = [], [], None
        obj = self.folder / "verilator"
        kernel = self.root / "node_modules" / "@owaveform" / "kernel"
        for tool, commands in (
                ("Icarus", [["iverilog", "-o", str(self.folder / "sim.vvp"), *files],
                            ["vvp", str(self.folder / "sim.vvp")]]),
                ("Verilator", [["verilator", "--binary", "--timing", "--top-module", "tb",
                                "-Wno-fatal", "-j", "2", "--Mdir", str(obj), *files],
                               [str(obj / "Vtb")]]),
                ("owaveform", [["node", str(self.root / "src" / "verify_slice.mjs"), "build",
                                str(self.folder), name]])):
            if not shutil.which(commands[0][0]):
                skipped.append(f"{tool} is not installed")
                continue
            if tool == "owaveform" and not kernel.is_dir():
                skipped.append("owaveform is not installed in sel2rtl")
                continue
            try:
                for c in commands:
                    r = subprocess.run(c, capture_output=True, text=True, timeout=SECONDS)
                    if r.returncode:
                        break
                text = r.stdout + r.stderr
            except subprocess.TimeoutExpired:
                text = f"no verdict in {SECONDS} s"
            ran.append(tool)
            if not re.search(r"RTL OK: \d+ steps bit-exact", text):
                bad = re.search(r"MISMATCH.*|RTL FAIL.*", text)
                wrong = wrong or f"{tool}: {one_line(bad[0] if bad else text)[-160:]}; " \
                                 "tolerance: bit for bit"
        return ran, skipped, wrong


# --- tolerances ---------------------------------------------------------------

class Tolerances:
    """Read from the compilers' own specs, so that a change there is a change here."""

    def __init__(self, root):
        self.rows, self.plain, self.solved = {}, None, None
        try:
            text = (root / "sel2metal" / "owl" / "constraints.md").read_text()
            for line in text.splitlines():
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if len(cells) == 2 and "`" in cells[0]:
                    limits = [(float(x), about.strip(" ;,.")) for x, about in
                              re.findall(r"`(\d+(?:\.\d+)?e-\d+)`([^`]*)", cells[1])]
                    for backend in re.findall(r"`([\w-]+)`", cells[0]):
                        if backend in GPU and limits:
                            self.rows[backend] = limits
        except OSError:
            pass
        try:
            text = (root / "sel" / "owl" / "components" / "compiler.md").read_text()
            if re.search(r"plain definitions evaluate bit for bit", text):
                self.plain = 0.0
            if m := re.search(r"match `Program\.run` within `(\S+?)`", text):
                self.solved = float(m[1])
        except OSError:
            pass

    def value(self, target, case, name):
        text = " ".join(case.defs[n].text for n in reaches(case, name))
        if target == "sel compile":
            if self.plain is not None and not re.search(r"[@_^]\s*[\[+|]|%\[", text):
                return self.plain
            return self.solved or VALUE_TOL
        limits = self.rows.get(target)
        if not limits:
            if target in GPU:
                raise Usage(f"sel2metal's owl/constraints.md states no tolerance for {target}")
            return VALUE_TOL
        if target == "webgpu-f32" and re.search(r"[+*^_]\s*\[|\|\||\bwhere\b|\[t\b| \. ", text):
            return next((x for x, about in limits if "reductions" in about), limits[0][0])
        if "f32" in target and coupled(text):
            return next((x for x, about in limits if "coupled recurrences" in about), limits[0][0])
        return limits[0][0]

    def objective(self, target, case, name):
        return self.value(target, case, name) if target in SINGLE else OBJECTIVE_TOL


def coupled(text):
    """Do two recurrences read each other's last step?"""
    steps = re.findall(r"([^\W\d]\w*)\[(\w+)\s*(?::[^\]]*)?\]\s*=([^\n]*)", text)
    reads = {a: {b for b, _, _ in steps if b != a and re.search(
        rf"\b{b}\[\w+\s*-", " ".join(r for n, _, r in steps if n == a))} for a, _, _ in steps}
    return any(a in reads.get(b, ()) for a, bs in reads.items() for b in bs)


# --- the comparison -----------------------------------------------------------

@dataclasses.dataclass
class Finding:
    status: str
    detail: str = ""


def show(x):
    return format(float(x), ".12g")


def compare_values(name, got, want, tol, absolute=False):
    """The first element that is not the same, or None. `tol` is a share of
    max(1, |want|), or of nothing for an absolute one."""
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    if got.shape != want.shape:
        return Finding(DIFFERENT, f"{name} has shape {got.shape}, the reference {want.shape}")
    with np.errstate(invalid="ignore", over="ignore"):
        finite = np.isfinite(want) & np.isfinite(got)
        near = np.abs(got - want) <= tol * (1.0 if absolute else np.maximum(1.0, np.abs(want)))
    alike = np.where(finite, near, (got == want) | (np.isnan(got) & np.isnan(want)))
    if alike.all():
        return None
    at = tuple(int(i) for i in np.argwhere(~alike)[0])
    place = f"{name}[{', '.join(map(str, at))}]" if at else name
    limit = "bit for bit" if tol == 0 else f"{tol:g}" + (
        "" if absolute else " of max(1, |reference|)")
    return Finding(DIFFERENT, f"{place} = {show(got[at])}, reference {show(want[at])}, "
                              f"tolerance {limit}")


def close(a, b, tol):
    if not (math.isfinite(a) and math.isfinite(b)):
        return a == b or (a != a and b != b)
    return abs(a - b) <= tol * max(1.0, abs(b))


class Comparison:
    """One case: the references first, then every other target."""

    def __init__(self, case, references, targets, tolerances, quick=None):
        self.case, self.references, self.targets = case, references, targets
        self.tolerances = tolerances
        self.lines, self.notes, self.runs = {}, [], {}
        self.agreed = False
        self.quick = quick          # shrinking: ask only this target
        self.judges = references    # who may certify an answer; a reference never its own

    def tolerance(self, target, name, of="value"):
        t = getattr(self.tolerances, of)(target, self.case, name) if target not in REFERENCES \
            else (VALUE_TOL if of == "value" else OBJECTIVE_TOL)
        if name in self.case.wider:
            stated, why = self.case.wider[name]
            if stated > t:
                note = f"the program states tolerance {stated:g} for {name}: {why}"
                if note not in self.notes:
                    self.notes.append(note)
                return stated
        return t

    # one target against one reference

    def solve(self, target, name, got, ref, own, points):
        """Is this solve right? `own` is every reference's own answer to it."""
        want = own[ref.name]
        if got.verdict is None or got.point is None:
            return Finding(REFUSED, f"{name}: it gives no verdict and no solution to check")
        if bool(got.verdict) != bool(want.verdict):
            said = lambda v: "an answer" if v else "no answer"
            return Finding(DIFFERENT, f"{name}: it reports {said(got.verdict)}, objective "
                           f"{show(got.objective) if got.objective is not None else 'unstated'}; "
                           f"the reference reports {said(want.verdict)}, objective "
                           f"{show(want.objective)}")
        if not got.verdict:
            return Finding(SAME)
        tol = self.tolerance(target, name, "objective")
        there = self.placed.answers.get(name)
        if not isinstance(there, Solve):
            return Finding(DIFFERENT, f"{name}: its solution cannot be put into the reference: "
                                      f"{there.reason if there else 'no such selection'}")
        moved = getattr(there, "moved", False)
        reported = got.objective if got.objective is not None else there.objective
        if not close(reported, there.objective, tol):
            return Finding(DIFFERENT, f"{name}: objective {show(reported)} reported, "
                           f"{show(there.objective)} in the reference at its solution, "
                           f"tolerance {tol:g} of max(1, |reference|)")
        broken = got.violation if moved else there.violation
        if not broken <= FEASIBLE:
            return Finding(DIFFERENT, f"{name}: a constraint is missed by {broken:.3g} at its "
                                      f"solution, reference 0, tolerance {FEASIBLE:g}")
        if any(close(reported, o.objective, tol) for o in own.values() if o.verdict):
            return Finding(SAME)
        why = []
        for r in self.judges:
            if r.name not in own:
                continue
            again, lower = r.resolve(self.case, points, name)
            if lower is not None:
                why.append(f"{r.name} finds {show(lower)} beside it")
                break
            if not isinstance(again, Solve):
                why.append(f"{r.name} cannot solve from there: {again.reason}")
            elif not again.verdict:
                why.append(f"{r.name} does not certify it")
            elif not close(again.objective, there.objective, tol):
                why.append(f"{r.name} goes from there to {show(again.objective)}")
                break
            else:
                if name in self.case.unique:
                    return Finding(DIFFERENT, f"{name}: objective {show(reported)}, reference "
                                   f"{show(want.objective)}, tolerance {tol:g}: another minimum, "
                                   "and the program says its minimum is unique")
                return Finding(OTHER, f"{name}: objective {show(reported)}, reference "
                                      f"{show(want.objective)}; {r.name} certifies it")
        return Finding(DIFFERENT, f"{name}: objective {show(reported)}, reference "
                       f"{show(want.objective)}, tolerance {tol:g} of max(1, |reference|); "
                       + "; ".join(why))

    def check(self, target, run, serving, solves_only=False):
        """`run` against the references. serving: name -> the reference that
        stands for it."""
        case, found = self.case, []
        names = [n for n in case.names if n in run.answers or target != "verilog"]
        points = {n: a.point for n, a in run.answers.items()
                  if isinstance(a, Solve) and a.verdict and a.point and n in serving
                  and self.runs[serving[n].name].answers[n].verdict}
        placed = {}
        compared = 0
        for n in names:
            got, ref = run.answers.get(n), serving.get(n)
            if ref is None:
                found.append(Finding(DIFFERENT, f"{n}: it gives an answer that both references "
                                                "refuse") if isinstance(got, (Value, Solve))
                             else Finding(REFUSED, f"{n}: {got.reason if got else 'no answer'}"))
                continue
            if ref.name not in placed:
                needs = {k: p for k, p in points.items() if serving[k] is ref}
                placed[ref.name] = ref.place(case, needs) if needs else self.runs[ref.name]
            self.placed = placed[ref.name]
            want = self.runs[ref.name].answers[n]
            if isinstance(got, Refusal) or got is None:
                found.append(Finding(REFUSED, f"{n}: {got.reason if got else 'no answer'}"))
            elif isinstance(got, Crash):
                found.append(Finding(DIFFERENT, f"{n}: {got.reason}"))
            elif isinstance(want, Solve):
                if isinstance(got, Value):      # a compiled min or max: its value and no more
                    bad = compare_values(n, got.value, want.objective,
                                         self.tolerance(target, n, "objective"))
                    found.append(bad if bad and want.verdict else Finding(
                        REFUSED, f"{n}: it gives no verdict and no solution to check"))
                    continue
                own = {r.name: self.runs[r.name].answers[n] for r in self.judges
                       if self.runs[r.name].answered(n)}
                found.append(self.solve(target, n, got, ref, own, points))
                compared += 1
            elif not solves_only:
                behind = [s for s in reaches(case, n) if s != n and isinstance(
                    self.runs[ref.name].answers.get(s), Solve)]
                if any(s not in points for s in behind) and target != "verilog":
                    continue        # it rests on a solve that has no answer to compare
                if behind:
                    want = self.placed.answers[n]
                if not isinstance(want, Value):
                    found.append(Finding(DIFFERENT, f"{n}: the reference cannot evaluate it at "
                                                    f"its solution: {want.reason}"))
                    continue
                if target == "verilog":
                    bound = float(case.sidecar["float_check"]["max_error"])
                    steps = min(len(got.value), len(np.atleast_1d(want.value)))
                    bad = compare_values(n, got.value[:steps], want.value[:steps], bound, True)
                else:
                    bad = compare_values(n, got.value, want.value, self.tolerance(target, n))
                found.append(bad or Finding(SAME))
                compared += 1
        return self.worst(found, compared, len(names))

    @staticmethod
    def worst(found, compared, asked):
        if not found:
            return Finding(REFUSED, "nothing in it could be compared")
        top = max(found, key=lambda f: WORST.index(f.status))
        same = sum(f.status in (SAME, OTHER) for f in found)
        if top.status == SAME:
            return Finding(SAME, f"{same} answer{'s' * (same != 1)}")
        rest = sum(f.status == top.status for f in found) - 1
        if rest and rest == len(found) - 1 and len({f.detail.split(": ", 1)[-1] for f in found}) == 1:
            return Finding(top.status, top.detail.split(": ", 1)[-1])
        more = f" (and {rest} more)" if rest else ""
        if top.status == REFUSED and same:
            more += f"; the other {same} are the same"
        return Finding(top.status, top.detail + more)

    # the whole case

    def go(self):
        case = self.case
        for r in self.references:
            self.runs[r.name] = r.run(case)
            case.names = [n for n in case.names if self.runs[r.name].answers.get(n) is not NOTHING]
        runs = [self.runs[r.name] for r in self.references]
        answered = [r for r in self.references
                    if any(self.runs[r.name].answered(n) for n in case.names)]
        serving = {n: next((r for r in self.references if self.runs[r.name].answered(n)), None)
                   for n in case.names}
        self.serving = {n: r for n, r in serving.items() if r}
        for r, run in zip(self.references, runs):
            self.lines[r.name] = self.reference_line(r, run)
        both = [n for n in case.names if all(run.answered(n) for run in runs)]
        for r, run in zip(self.references, runs):
            for n in case.names:
                if isinstance(run.answers.get(n), Crash):
                    self.lines[r.name] = Finding(DIFFERENT, f"{n}: {run.answers[n].reason}")
        if len(answered) == 2 and both:
            first, second = self.references
            shared = dataclasses.replace(self.runs[second.name], answers={
                n: a for n, a in self.runs[second.name].answers.items() if n in both})
            reverse = dataclasses.replace(self.runs[first.name], answers={
                n: a for n, a in self.runs[first.name].answers.items() if n in both})
            found = self.pair(second, shared, first, both)
            if found.status != DIFFERENT and any(isinstance(a, Solve) for a in reverse.answers.values()):
                back = self.pair(first, reverse, second, both, solves_only=True)
                if WORST.index(back.status) > WORST.index(found.status):
                    found = dataclasses.replace(back, detail=f"checking sel's answer: {back.detail}")
            if found.status in (DIFFERENT, OTHER):
                self.lines[second.name] = found
        self.agreed = bool(answered) and all(
            self.lines[r.name].status in (SAME, OTHER, REFUSED) for r in self.references)
        if len(answered) == 2 and not self.agreed:
            for r, other in zip(self.references, reversed(self.references)):
                if self.lines[r.name].status in (SAME, OTHER):
                    self.lines[r.name] = Finding(DIFFERENT, UNLIKE.format(other.name))
        for t in self.targets:
            if self.quick and t.name != self.quick:
                continue
            if answered and not self.agreed:
                self.runs[t.name] = Run(not_run="the references disagree, so nothing could judge it")
            else:
                self.runs[t.name] = t.run(case)
            run = self.runs[t.name]
            if run.not_run:
                self.lines[t.name] = Finding(NOT_RUN, run.not_run)
            elif run.no_build:
                self.lines[t.name] = Finding(REFUSED if isinstance(run.no_build, Refusal)
                                             else DIFFERENT, run.no_build.reason)
            elif not answered:
                self.lines[t.name] = self.unopposed(run)
            else:
                f = self.check(t.name, run, self.serving)
                if len(answered) == 1 and f.status in (SAME, OTHER):
                    f.detail += f"; one reference ({answered[0].name})"
                elif f.status in (SAME, OTHER) and any(n not in both for n in self.serving):
                    f.detail += "; one reference for " + ", ".join(
                        n for n in self.serving if n not in both)
                self.lines[t.name] = f
        return self

    def pair(self, who, run, ref, names, solves_only=False):
        case, self.case = self.case, dataclasses.replace(self.case)
        self.case.names, self.case.defs, self.judges = names, case.defs, [ref]
        try:
            serving = {n: ref for n in names}
            return self.check(who.name, run, serving, solves_only)
        finally:
            self.case, self.judges = case, self.references

    def reference_line(self, r, run):
        if run.not_run:
            return Finding(NOT_RUN, run.not_run)
        refused = [f"{n}: {a.reason}" for n, a in run.answers.items()
                   if isinstance(a, Refusal) and n in self.case.names]
        if refused:
            some = f" (and {len(refused) - 1} more)" if len(refused) > 1 else ""
            return Finding(REFUSED, refused[0] + some)
        count = sum(run.answered(n) for n in self.case.names)
        return Finding(SAME, f"{count} answer{'s' * (count != 1)}") if count else \
            Finding(REFUSED, "the program defines nothing that has an answer")

    def unopposed(self, run):
        """A target's line when there is no reference to compare it with."""
        for kind, status in ((Crash, DIFFERENT), (Refusal, REFUSED)):
            for n, a in run.answers.items():
                if isinstance(a, kind):
                    return Finding(status, f"{n}: {a.reason}")
        return Finding(DIFFERENT, "it gives an answer that both references refuse")


# --- the verdict on a case ----------------------------------------------------

def failures(comparison, known, required):
    """(why the case fails, the known lines it used)"""
    case, lines, out, used = comparison.case, comparison.lines, [], set()
    refs = [r.name for r in comparison.references]

    def listed(target, detail):
        hits = {k for k in known if k[0] == case.id and k[1] == target and k[2] in detail}
        used.update(hits)
        return bool(hits)

    if case.expect_refused:
        for t, f in lines.items():
            if f.status not in (REFUSED, NOT_RUN) and not listed(t, f.detail):
                out.append(f"{t} does not refuse it, and every target should")
            elif f.status == NOT_RUN and (t in required or t in refs):
                out.append(f"{t} is required and did not run")
        return out, used
    excused = False
    for t in refs:
        f = lines[t]
        if f.status == DIFFERENT and f.detail in [UNLIKE.format(r) for r in refs]:
            continue                    # the other reference's line says how
        if f.status in (DIFFERENT, REFUSED):
            if listed(t, f.detail):
                excused = True
            else:
                out.append("the references disagree" if f.status == DIFFERENT
                           else f"{t} refuses it, so only one reference answers"
                           if any(lines[r].status != REFUSED for r in refs)
                           else "both references refuse it")
        elif f.status == NOT_RUN:
            out.append(f"the reference {t} did not run")
    others = {t: f for t, f in lines.items() if t not in refs}
    for t, f in others.items():
        if f.status == DIFFERENT and not listed(t, f.detail):
            out.append(f"{t} is different")
        elif f.status == REFUSED:
            listed(t, f.detail)
        elif f.status == NOT_RUN and t in required:
            out.append(f"{t} is required and did not run")
    if comparison.agreed and not any(f.status in (SAME, OTHER) or listed(t, f.detail)
                                     for t, f in others.items()):
        out.append("no other target answered")
    return list(dict.fromkeys(out)), used


def read_known(path):
    out = []
    for i, line in enumerate(pathlib.Path(path).read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = tuple(p.strip() for p in line.split("|", 2))
        if len(parts) != 3 or not all(parts):
            raise Usage(f"{path}:{i}: write it as `case | target | reason`")
        if parts[1] not in REFERENCES + TARGETS:
            raise Usage(f"{path}:{i}: there is no target '{parts[1]}'")
        out.append(parts)
    return out


# --- random programs ----------------------------------------------------------
#
# A program is a list of definitions. An expression is a tuple whose head is a
# format string for its tail, so that cutting one down is a walk over tuples.

KINDS = ["values", "gradients", "recurrences", "solves"]


class Random:
    def __init__(self, seed, index):
        self.rng = np.random.default_rng([seed, index])
        self.kind = KINDS[index % len(KINDS)]
        self.n = int(self.rng.integers(2, 5))

    def pick(self, *options):
        return options[int(self.rng.integers(len(options)))]

    def number(self, lo=-2.0, hi=2.0):
        # full float64 digits as often as short ones: a build that rounds its constants is wrong
        x = float(self.rng.uniform(lo, hi))
        return (repr(x if self.rng.random() < 0.5 else round(x, 2)),)

    def smooth(self, leaves, depth):
        """An expression that stays finite and does not magnify its inputs much."""
        if depth == 0 or self.rng.random() < 0.15:
            return self.pick(*leaves) if self.rng.random() < 0.75 else self.number()
        a, b = (self.smooth(leaves, depth - 1) for _ in range(2))
        return self.pick(
            ("({} + {})", a, b), ("({} - {})", a, b), ("({} * {})", a, b),
            ("({} / (1 + {}^2))", a, b), ("sin({})", a), ("cos({})", a), ("tanh({})", a),
            ("exp(0 - {}^2)", a), ("sqrt(1 + {}^2)", a), ("log(1 + {}^2)", a),
            ("max({}, {})", a, b), ("abs({})", a)) if self.kind != "solves" else self.pick(
            ("({} + {})", a, b), ("sin({})", a), ("tanh({})", a), ("exp(0 - {}^2)", a))

    def parts(self):
        n, one = self.n, lambda *v: [(x,) for x in v]
        if self.kind == "values":
            return {"v": ("v[i: 0..%d] = {}" % (n - 1), self.smooth(one("d[i]", "e[i]"), 3)),
                    "s": ("s = +[i: 0..%d] {}" % (n - 1), self.smooth(one("d[i]", "v[i]"), 2)),
                    "m": ("m = A v + {} d", self.number()),
                    "y": ("y = {}", self.smooth(one("s", "m[0]", "d[1]"), 3))}
        if self.kind == "gradients":
            return {"h": ("h(x) = (+[i: 0..%d] {}) + {}" % (n - 1),
                          self.smooth(one("x[i]", "d[i]"), 3), self.smooth(one("x[0]", "x[1]"), 2)),
                    "g": ("g = '[x] h(x)\n    where x = e",),
                    "y": ("y = h(g) + {}", self.number())}
        if self.kind == "recurrences":
            t = int(self.rng.integers(3, 13))
            step = lambda *v: self.smooth(one(*v), 2)
            return {"r": ("r = p\n    where p[t: 0..%d] = {} * p[t-1] + {} * sin(q[t-1]) + 0.3 * tanh({})\n"
                          "          p[0] = {}\n"
                          "          q[t: 0..%d] = {} * q[t-1] + 0.3 * cos(p[t-1])\n"
                          "          q[0] = {}" % (t, t),
                          self.number(-0.6, 0.6), self.number(-0.3, 0.3), step("p[t-1]", "q[t-1]", "d[0]"),
                          self.number(), self.number(-0.6, 0.6), self.number()),
                    "y": ("y = {} + r[%d]" % t, step("r[1]", "d[1]"))}
        well = self.pick(("{} * (x[i] - d[i])^2", self.number(0.5, 2.0)),
                         ("{} * (x[i]^2 - 1)^2 + 0.3 * (x[i] - d[i])^2", self.number(0.2, 1.0)))
        limits = self.pick("", " st x[0] + x[1] = {}", " st x[0] >= {}", " st x[0]^2 + x[1]^2 <= {}")
        return {"f": ("f = @[x: [%d]] (+[i: 0..%d] ({})) + 0.2 * {}%s" % (n, n - 1, limits),
                      well, self.smooth(one("x[0]", "x[1]", "d[0]"), 2),
                      *([self.number(0.5, 2.0)] if limits else [])),
                "y": ("y = {} f + e", self.number())}

    def data(self):
        r = lambda *s: np.round(self.rng.uniform(-1.5, 1.5, size=s), 3)
        return {"d": r(self.n), "e": r(self.n), "A": r(self.n, self.n)}


def written(tree):
    return tree[0].format(*map(written, tree[1:])) if len(tree) > 1 else tree[0]


def random_case(seed, index, parts=None, data=None):
    if parts is None:
        r = Random(seed, index)
        data, parts = r.data(), r.parts()
    source = "\n".join(written(p) for p in parts.values()) + "\n"
    used = set(re.findall(r"\w+", source))
    case = Case(f"random {seed}/{index}", source, {k: v for k, v in data.items() if k in used})
    case.parts, case.whole = parts, data
    return case


def smaller(parts):
    """Every program one cut smaller than this one, the largest cuts first."""
    for name in reversed(list(parts)):
        rest = {k: v for k, v in parts.items() if k != name}
        text = "\n".join(written(p) for p in rest.values())
        if rest and not re.search(rf"\b{name}\b", text):
            yield rest

    def cuts(tree):
        for i, child in enumerate(tree[1:], 1):
            if child != ("1",):
                yield (*tree[:i], ("1",), *tree[i + 1:])
            for grand in child[1:]:
                yield (*tree[:i], grand, *tree[i + 1:])
            for c in cuts(child):
                yield (*tree[:i], c, *tree[i + 1:])
    for name, tree in parts.items():
        for c in cuts(tree):
            yield {**parts, name: c}


def shrink(case, still, tries=150):
    """The smallest program found that still disagrees in the same way."""
    seed, index = map(int, case.id.split()[1].split("/"))
    found = True
    while found and tries > 0:
        found = False
        for parts in smaller(case.parts):
            tries -= 1
            if tries < 0:
                break
            less = random_case(seed, index, parts, case.whole)
            if len(less.source) < len(case.source) and still(less):
                case, found = less, True
                break
    return case


# --- the command --------------------------------------------------------------

def load_data(path):
    path = pathlib.Path(path)
    try:
        if path.suffix == ".json":
            return {k: np.asarray(v, dtype=float) for k, v in json.loads(path.read_text()).items()}
        with np.load(path) as z:
            return {k: np.asarray(z[k]) for k in z.files}
    except (OSError, ValueError) as e:
        raise Usage(f"{path}: {e}")


def suite_cases(path):
    try:
        cases = json.loads(pathlib.Path(path).read_text())["cases"]
    except (OSError, ValueError, KeyError) as e:
        raise Usage(f"{path}: not a conformance suite: {e}")
    for c in cases:
        kinds = {k["kind"] for k in c["checks"]}
        only = [k["name"] for k in c["checks"] if k["kind"] == "refused"] or None
        yield Case(c["id"], c["source"], only=only,
                   expect_refused=bool(kinds & {"refused", "syntax_error"}))


def program_case(args):
    path = pathlib.Path(args.program)
    if not path.is_file():
        raise Usage(f"{path}: no such program")
    side, data = None, {}
    if args.sidecar:
        try:
            side = json.loads(pathlib.Path(args.sidecar).read_text())
            side["float_check"]["max_error"], side["float_check"]["call"], side["name"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise Usage(f"{args.sidecar}: not a sidecar with an error bound: {e!r}")
        if isinstance(side.get("data"), str) and not args.data:
            data = load_data(pathlib.Path(args.sidecar).parent / side["data"])
    if args.data:
        data = load_data(args.data)
    return Case(path.name, path.read_text(), data, args.seed, side, base=path.resolve().parent)


def machine():
    name = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        name = r.stdout.strip() or name
    return f"{name}, {platform.system()}"


class Command:
    def __init__(self, root, known=(), required=()):
        root = pathlib.Path(root).resolve()
        sel = Sel(root)
        self.references = [sel, Sel2Metal(root, "cpu")]
        self.targets = [SelCompile(sel), Sel2Metal(root, "cpu-wasm-f64"),
                        *(Sel2Metal(root, b) for b in GPU), Verilog(root)]
        self.tolerances = Tolerances(root)
        self.known, self.required = list(known), set(required)
        for t in self.required - set(TARGETS):
            raise Usage(f"there is no target '{t}': {', '.join(TARGETS)}")

    def compare(self, case, quick=None):
        what = draws(case.source)
        if what:
            raise Usage(f"{case.id}: the program has {what}, which differs between builds: "
                        "supply the numbers as data")
        if set(case.data) & set(case.defs):
            raise Usage(f"{case.id}: the data names {', '.join(set(case.data) & set(case.defs))}, "
                        "which the program defines")
        with tempfile.TemporaryDirectory() as tmp:
            for t in self.targets:
                if isinstance(t, Verilog):
                    t.prepare(case, pathlib.Path(tmp) / "verilog")
            return Comparison(case, self.references, self.targets, self.tolerances, quick).go()

    def shrunk(self, case, comparison):
        """Step 6: a smaller program with the same target still wrong."""
        bad = next(t for t, f in comparison.lines.items() if f.status == DIFFERENT)
        quick = bad if bad not in REFERENCES else "none"

        def way(f):
            return f.status, re.sub(r"[-+\d.e]+|nan|inf", "#", f.detail.split("; ")[0])

        def still(less):
            f = self.compare(less, quick).lines.get(bad)
            return f is not None and way(f) == way(comparison.lines[bad])
        return shrink(case, still)

    def report(self, case, one_of_many=False):
        """Compare one case and say what came of it."""
        try:
            c = self.compare(case)
        except Usage as e:
            if not one_of_many:
                raise
            return Report(case.id, case.seed, {t: Finding(NOT_RUN, "the case could not be asked")
                                               for t in [*REFERENCES, *TARGETS]}, [], {}, [str(e)], set())
        why, used = failures(c, self.known, self.required)
        r = Report(case.id, case.seed, c.lines, c.notes, {t: x.where for t, x in c.runs.items()},
                   why, used)
        if why and hasattr(case, "parts") and any(f.status == DIFFERENT for f in c.lines.values()):
            r.smaller = self.shrunk(case, c)
        return r


@dataclasses.dataclass
class Report:
    id: str
    seed: int
    lines: dict
    notes: list
    where: dict
    why: list
    used: set
    smaller: Case = None

    def print(self, brief):
        """All of it, or only what is not `same`."""
        odd = {t for t, f in self.lines.items() if f.status in (OTHER, DIFFERENT)
               or (self.why and t in REFERENCES and f.status != SAME)}
        if brief and not odd and not self.why:
            return
        print(self.id if brief else f"{self.id}, seed {self.seed}, on {machine()}")
        for t, f in self.lines.items():
            if not brief or t in odd:
                on = f" [{self.where[t]}]" if not brief and self.where.get(t) else ""
                print(f"  {f.status:<14}{t:<14}{f.detail}{on}")
        for note in self.notes:
            print(f"  note: {note}")
        for k in sorted(self.used):
            print(f"  listed: {' | '.join(k[1:])}")
        for w in self.why:
            print(f"  FAILS: {w}")
        if self.smaller:
            print(f"  the smallest program found that still disagrees, from {self.id}:")
            for row in self.smaller.source.splitlines():
                print(f"    {row}")
            for k, v in self.smaller.data.items():
                print(f"    -- data {k} = {json.dumps(v.tolist())}")


def summary(reports):
    """One line per target over many programs: what it said, and on what it ran."""
    print(f"\n{len(reports)} programs, {sum(bool(r.why) for r in reports)} failed, on {machine()}")
    for t in [*REFERENCES, *TARGETS]:
        found = [r.lines[t] for r in reports]
        counts = [(s, sum(f.status == s for f in found)) for s in (*WORST, NOT_RUN)]
        on = {r.where.get(t) for r in reports} - {None, "", t} or {
            f.detail for f in found if f.status == NOT_RUN}
        print(f"  {t:<14}{', '.join(f'{n} {s}' for s, n in counts if n)}"
              + (f" [{'; '.join(sorted(on))}]" if on else ""))


def in_worker(case, settings, made={}):
    """One case in a process of its own pool, which keeps its Command."""
    if not made:
        made["command"] = Command(*settings)
    return made["command"].report(case, True)


def reports(cases, settings, jobs):
    if jobs == 1 or len(cases) == 1:
        command = Command(*settings)
        yield from (command.report(c, len(cases) > 1) for c in cases)
        return
    keep_compiled()
    with concurrent.futures.ProcessPoolExecutor(
            jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        yield from pool.map(in_worker, cases, [settings] * len(cases))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 epilog="owl/behaviors/compare-targets.md has the whole rule.")
    ap.add_argument("program", nargs="?", help="a .sel program")
    ap.add_argument("--data", help="its inputs: an .npz, or a .json object of lists")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sidecar", help="sel2rtl's sidecar for it, with the error bound you set")
    ap.add_argument("--random", type=int, metavar="N", help="compare N random programs from --seed")
    ap.add_argument("--suite", help="compare every case of a conformance suite")
    ap.add_argument("--known", help="a list of disagreements that do not fail")
    ap.add_argument("--require", action="append", default=[], metavar="TARGET",
                    help="fail if this target does not run")
    ap.add_argument("--jobs", type=int, default=1, help="how many programs to compare at once")
    ap.add_argument("--compilers", default=str(REPO.parent),
                    help="the directory that holds sel, sel2metal and sel2rtl")
    args = ap.parse_args(argv)
    try:
        if sum(x is not None for x in (args.program, args.random, args.suite)) != 1:
            raise Usage("name one program, or --random N, or --suite FILE")
        if args.random is not None and args.random < 1 or args.jobs < 1:
            raise Usage("--random and --jobs count up from 1")
        if args.random:
            print(f"{args.random} random programs from seed {args.seed}")
            cases = [random_case(args.seed, i) for i in range(args.random)]
        else:
            cases = list(suite_cases(args.suite)) if args.suite else [program_case(args)]
        known = read_known(args.known) if args.known else []
        done = []
        for r in reports(cases, (args.compilers, known, args.require), args.jobs):
            r.print(brief=len(cases) > 1)
            sys.stdout.flush()
            done.append(r)
        if len(cases) > 1:
            summary(done)
        stale = [k for k in known if not any(k in r.used for r in done)]
        for k in stale:
            print(f"FAILS: listed, but it now agrees: {' | '.join(k)}")
        ok = bool(done) and not stale and not any(r.why for r in done)
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1
    except Usage as e:
        print(f"compare.py: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
