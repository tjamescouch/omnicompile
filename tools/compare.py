#!/usr/bin/env python3
"""Compile one .sel program for every target and check that the answers are the same.

    python3 tools/compare.py prog.sel [--data in.npz] [--seed N] [--sidecar chip.json]
    python3 tools/compare.py --random 200 --seed 7      # random programs
    python3 tools/compare.py --suite ../sel/conformance/suite.json

It reads the compilers from checkouts of sel, sel2metal and sel2rtl beside this
repository, or from the directory given with --compilers, and builds none of
them: in sel2metal, `make` makes the cpu and Metal targets, and
`make WASM=1 EIGEN=DIR build-wasm/sel2metal.js` the WebAssembly one. A build
older than its sources is a failure, unless --allow-stale is given. It needs
numpy, and jax and scipy for sel.

Two references, the sel interpreter and sel2metal on cpu, are compared first;
every other target is then compared with them. What has to be compared is written
down before a target runs, and it is `same` only if all of that was. One line per
target says `same`, `other minimum`, `no answer`, `unchecked`, `different`,
`refused` or `not run`. owl/behaviors/compare-targets.md is the whole rule.

A program may say, in a comment that starts a line:

    -- compare: unique f                        another minimum of f is a failure
    -- compare: tolerance y 1e-3 because ...    y magnifies small differences
    -- compare: refused because ...             every target should refuse this

--known FILE lists disagreements that do not fail, one a line, as
`case | target | what is reported | why it is listed`, where the third is part of
the reported text and fits one difference only. A verdict is listed with a bound on
its objective, `f: it reports no answer, objective 0 within 1e-6`, and a crash with
its message. The target `all` stands for the case itself: nothing in it was
answered, or part of it never compared. A listed one that is gone fails.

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
import weakref

import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent

SAME, OTHER, DIFFERENT = "same", "other minimum", "different"
NO_ANSWER, REFUSED, NOT_RUN = "no answer", "refused", "not run"
UNCHECKED = "unchecked"     # something that had to be compared was not
OUTSIDE = "outside"         # of one name: a chip was never asked for it
WORST = [OUTSIDE, SAME, OTHER, NO_ANSWER, UNCHECKED, REFUSED, DIFFERENT]
UNLIKE = "{} disagrees with it: see that line"

# owl/behaviors/compare-targets.md, "tolerances": where no compiler's spec states one.
VALUE_TOL = 1e-10
OBJECTIVE_TOL = 1e-7
FEASIBLE = 1e-6

GPU = ["metal-f32", "metal-df64", "cuda-f64", "cuda-df64", "cuda-f32", "cuda-tc", "webgpu-f32"]
SINGLE = {"metal-f32", "cuda-f32", "cuda-tc", "webgpu-f32"}
TARGETS = ["sel compile", "cpu-wasm-f64", *GPU, "verilog"]
REFERENCES = ["sel", "cpu"]
ALL = "all"             # in a known-differences file: the case, not one target
SHARE = ("a tolerance is a share of max(1, |reference|), so a value much smaller than it is "
         "barely tested; Verilog's is absolute")

# A strategy that evaluates a selection at its start and takes no step.
HOLD = "sgd(0.0, 1)"
HOLD_GAME = "gda(0.0, 1)"
SECONDS = 300           # the longest one build or run may take


class Usage(Exception):
    """The question could not be asked: exit 2."""


def positive(x, what):
    """A tolerance or an error bound. One that is infinite would pass anything."""
    try:
        if not isinstance(x, bool) and math.isfinite(float(x)) and float(x) > 0:
            return float(x)
    except (TypeError, ValueError):
        pass
    raise Usage(f"{what} is {x}: it must be a finite number above 0")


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
                self.wider[m[1]] = (positive(m[2], f"{self.id}: the tolerance of {m[1]}"), m[3])
            elif re.fullmatch(r"refused because .+", line):
                self.expect_refused = True
            else:
                raise Usage(f"{self.id}: cannot read '-- compare: {line}'")
        if self.sidecar is not None:
            positive(self.sidecar["float_check"]["max_error"], f"{self.id}: the sidecar's max_error")
        self.read(as_text(self.source))

    def read(self, statements):
        """Take the program's definitions from its statements. One that has no
        name cannot be compared, and is kept to be told as such."""
        self.defs, self.loose = {}, []
        for s in statements:
            if s.kind == "nameless":
                self.loose.append(f"`{one_line(s.text, 60)}`: not compared: it has no name to ask for")
            elif s.kind in ("value", "function"):
                old = self.defs.get(s.name)         # a recurrence and its first values
                self.defs[s.name] = s if not old else Statement(
                    s.kind if old.kind == "value" else old.kind, s.name, old.text + " " + s.text,
                    old.needs | s.needs, old.makes | s.makes, old.inner or s.inner)
        for name in [*self.unique, *self.wider]:
            if name not in self.defs:
                raise Usage(f"{self.id}: '-- compare:' names {name}, which the program "
                            "does not define")
        self.names = [n for n, d in self.defs.items() if d.kind == "value"]
        if self.only is not None:
            self.names = [n for n in self.names if n in self.only]


@dataclasses.dataclass
class Statement:
    """One statement at the top of a program."""
    kind: str           # value, function (no answer of its own), solver, type or nameless
    name: str
    text: str           # for a definition, what follows its `=`
    needs: set = dataclasses.field(default_factory=set)     # the names it reads
    makes: set = dataclasses.field(default_factory=set)     # `?w` makes w a name others can read
    inner: bool = False     # it holds a solve that has no name of its own


def as_text(source):
    """The statements, read as text: for a program that sel's parser refuses.
    What this cannot read is `nameless`, so it is never dropped."""
    out = []
    # both compilers call a Greek letter by its name: α is alpha
    code = re.sub("[\u0391-\u03c9]", lambda m: unicodedata.name(m[0]).split()[-1].lower()
                  if "SMALL" in unicodedata.name(m[0], "") else m[0], re.sub(r"--.*", "", source))
    for text in re.split(r"\n(?=\S)", "\n" + code):
        m = re.match(r"\s*([^\W\d]\w*)\s*(\([^)]*\))?\s*(\[[^=\n]*?\])?\s*=(?!=)", text)
        if m:
            body = text[m.end():] + " " + (m[3] or "")
            out.append(Statement("function" if m[2] else "value", m[1], body,
                                 set(re.findall(r"[^\W\d]\w*", body)),
                                 set(re.findall(r"\?(\w+)", body))))
        elif m := re.match(r"\s*([^\W\d]\w*)(?:\s+(via)\b|\s*:|\s*\([^)]*\)\s*\?)", text):
            out.append(Statement("solver" if m[2] else "function" if "?" in m[0] else "type",
                                 m[1], text))
        elif text.strip():
            out.append(Statement("nameless", "", text))
    return out


def as_parsed(source):
    """The statements, from sel's own parser, which reads every one or none."""
    from sel import nodes as N, printer
    from sel.evaluator import walk
    from sel.parser import parse

    def free(node, bound=frozenset()):
        """The names it reads from outside itself: a local one is not among them."""
        if isinstance(node, (tuple, list)):
            return set().union(*(free(x, bound) for x in node))
        if isinstance(node, N.Name):
            return {node.id} - bound
        if not dataclasses.is_dataclass(node):
            return set()
        own = set()
        if isinstance(node, (N.Def, N.Module)):
            own = {*(node.params or ()), *(d.name for d in (*node.where, *getattr(node, "decls", ())))}
            own |= {getattr(i, "name", getattr(i, "id", None)) for i in getattr(node, "index", ()) or ()}
        elif isinstance(node, N.Lambda):
            own = {p for p in node.params if isinstance(p, str)}
        elif isinstance(node, N.Binder):
            own = {n for b in node.binds for n in getattr(b, "names", (getattr(b, "name", None),))}
        return free([getattr(node, f.name) for f in dataclasses.fields(node)], bound | own)

    def solve(node):
        """A min or max over an unknown. One over an index, as in `min[i] v[i]`,
        is only a reduction."""
        return isinstance(node, N.Binder) and node.kind in ("argmin", "argmax", "min", "max") and (
            not node.binds or any(isinstance(b, (N.BindType, N.BindRel)) or
                                  isinstance(b, N.BindVar) and b.name in top for b in node.binds))

    def read(s):
        text = printer.to_ascii([s]).strip()
        if isinstance(s, N.Strategy):
            return Statement("solver", s.target, text)
        if isinstance(s, N.TypeDecl):
            return Statement("type", s.name, text)
        if not isinstance(s, (N.Def, N.Module)):
            return Statement("nameless", "", text)
        within = [s]
        if isinstance(s, N.Def) and s.params is None and s.index is None and solve(s.body):
            top = s.body.body if solve(s.body.body) else s.body     # a game is one solve
            within = [top.body, *top.constraints, *s.body.constraints, *s.where]
        left, _, right = text.partition("=")
        return Statement("function" if isinstance(s, N.Module) or s.params is not None else "value",
                         s.name, right + " " + left[len(s.name):], free(s),
                         {p.name for p in walk(s) if isinstance(p, N.Param)},
                         any(solve(n) for part in within for n in walk(part)))
    tree = parse(source)
    top = {s.name for s in tree if isinstance(s, (N.Def, N.Module))}
    return [read(s) for s in tree]


def reaches(case, name):
    """The program's own names that `name` depends on, itself included."""
    seen, todo = set(), [name]
    while todo:
        n = todo.pop()
        if n in seen or n not in case.defs:
            continue
        seen.add(n)
        needs = case.defs[n].needs
        todo += [*needs, *(d for d, v in case.defs.items() if needs & v.makes)]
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

def numeric(x):
    """An answer as an integer array, float64, or complex128.

    Integers stay integers: float64 cannot tell 2^53 from 2^53+1, and sel keeps
    those apart. A complex value is kept only if some imaginary part is not
    exactly zero. Every answer is converted here, so that no part is dropped."""
    if x is None:
        raise TypeError("there is no number")       # numpy would make it nan
    x = np.asarray(x)
    if x.dtype.kind == "b":
        return x.astype(float)
    if np.iscomplexobj(x) and not np.all(x.imag == 0):
        return x.astype(complex)
    real = x.real
    if real.dtype.kind in "iu":
        return real
    return real.astype(float)


def parsed_number(text):
    """A number printed by a build: real, or complex with i or j."""
    text = str(text).strip().strip('"')
    try:
        return float(text)
    except ValueError:
        z = complex(text.replace("i", "j").replace("I", "j"))
        return z.real if z.imag == 0 else z


def ordered(x):
    """The same, where only a real number has a meaning: a complex one is an error."""
    x = numeric(x)
    if np.iscomplexobj(x):
        raise ValueError("a complex number, where only a real one can be judged")
    return x


def missed(x):
    """By how much constraints are missed. A complex figure counts by its size."""
    x = numeric(x).item()
    return abs(x) if isinstance(x, complex) else x


@dataclasses.dataclass
class Value:
    value: np.ndarray
    due: int = None             # how many steps a chip was fed, which may be more than sel takes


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
    steps: dict = dataclasses.field(default_factory=dict)   # simulator -> [steps due, checked]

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


class Apart:
    """The interpreter and its compiler, in a process of their own: a run that
    does not end, or that takes its process down, can then be told as such."""

    def __init__(self, root):
        self.root, self.process = root, None
        keep_compiled()

    def start(self):
        context = multiprocessing.get_context("spawn")
        self.pipe, far = context.Pipe()
        self.process = context.Process(target=serve, args=(far, self.root), daemon=True)
        self.process.start()
        far.close()
        weakref.finalize(self, self.process.kill)
        self.answer()

    def answer(self):
        try:
            if self.pipe.poll(SECONDS):
                return self.pipe.recv()
            reason = f"gave no answer in {SECONDS} s"
        except (EOFError, OSError):
            self.process.join(5)
            reason = f"its process ended, exit {self.process.exitcode}"
        self.process.kill()
        self.process.join()
        self.process = None
        return Crash(f"crashed: {reason}")

    def ask(self, who, what, *args):
        """The answer of that method, or a Crash."""
        if self.process is None:
            self.start()
        if self.process is None:
            return Crash("crashed: sel did not start")
        try:
            self.pipe.send((who, what, args))
        except OSError:
            pass                        # it has ended: `answer` says how
        return self.answer()


def serve(pipe, root):
    """The other side of Apart."""
    sel = Sel(root)
    parts = {"sel": sel, "sel compile": SelCompile(sel)}
    pipe.send(None)
    while True:
        try:
            who, what, args = pipe.recv()
        except EOFError:
            return
        try:
            result = getattr(parts[who], what)(*args)
        except Exception as e:
            result = Crash(f"crashed: {type(e).__name__}: {one_line(e)}")
        pipe.send(result)


class Remote:
    """`sel` or `sel compile`, asked through Apart."""

    def __init__(self, name, apart):
        self.name, self.apart = name, apart

    def whole(self, case, result):
        return every(case, result) if isinstance(result, Crash) else result

    def statements(self, source):
        """What sel's parser reads, or None if it cannot."""
        result = self.apart.ask(self.name, "statements", source)
        return result if isinstance(result, list) else None

    def run(self, case):
        return self.whole(case, self.apart.ask(self.name, "run", case))

    def place(self, case, points):
        return self.whole(case, self.apart.ask(self.name, "place", case, points))

    def resolve(self, case, points, name):
        result = self.apart.ask(self.name, "resolve", case, points, name)
        return (result, None) if isinstance(result, Crash) else result


class Sel:
    """The interpreter, in this process."""
    name = "sel"

    def __init__(self, root):
        self.root, self.sel = root, None
        if (root / "sel" / "src" / "sel").is_dir():
            sys.path.insert(0, str(root / "sel" / "src"))
        try:
            import jax
            import sel
            self.sel = sel
            self.on = f"jax {jax.__version__} on {jax.default_backend()}"
            self.where = f"sel, {self.on}"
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
            point[k] = numeric(getattr(v, "coefficients", v))
        return Solve(bool(w.converged), point, numeric(w.objective).item(),
                     math.nan if w.violation is None else missed(w.violation))

    def statements(self, source):
        return as_parsed(source)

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
            return NOTHING if callable(v) else Value(numeric(v))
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
    x = ordered(w.point)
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
    ok = np.abs(eq).max(axis=-1, initial=0.0) <= 1e-9
    ok &= ordered(ineq).max(axis=-1, initial=-1.0) <= 0.0
    ok &= np.linalg.norm(near - x, axis=1) <= 2e-2 * base * math.sqrt(x.size)
    if not ok.any():
        return None
    down = -1.0 if w.kind in ("argmax", "max") else 1.0
    here = down * ordered(w.problem.objective(x)).item()
    there = down * ordered(w.problem.objective(near[ok]))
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
    """The Python module `sel compile` writes, run in the same process as sel."""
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
        where = f"its module, {self.ref.on}"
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
                         {k: numeric(v) for k, v in dotted(params)},
                         numeric(info["objective"]).item())
        if not hasattr(made, n):
            raise NotImplementedError("the module does not define it")
        v = getattr(made, n)
        v = v() if callable(v) else v
        if callable(v):
            raise NotImplementedError("it is a function, which has no answer of its own")
        return Value(numeric(v))


# --- sel2metal ----------------------------------------------------------------

ASSUMED = ", assumed: the output does not say"
ANSWERS = {"stationary", "eigen", "saddle", "root"}     # sel2metal's own list
# how sel2metal says that the hardware, or the build for it, is not here
ABSENT = re.compile(r"this build has no \w+ (?:execution )?backend|GPU (?:device )?(?:is )?unavailable"
                    r"|WebGPU is unavailable|no \w+(?: or \w+)? (?:GPU|device|adapter)")


def built(root, backend):
    """The sel2metal program that has this backend, whether or not it exists."""
    folder = root / "sel2metal"
    if backend == "cpu-wasm-f64":
        return folder / "build-wasm" / "sel2metal.js"
    choice = [folder / b / "sel2metal" for b in
              (["build-webgpu"] if backend == "webgpu-f32" else []) + ["build", "build-portable"]]
    return next((b for b in choice if b.exists()), choice[-2])


def older(program):
    """What is wrong with the age of this sel2metal build, or None. The compiler
    wrote what each object was made from beside it, in a .d file; a build that
    left no such record cannot be shown to be newer than its sources."""
    if not program.exists():
        return None
    folder, beside = program.parent.parent, program.parent
    made = [program, *beside.glob("sel2metal.wasm")]
    sources, unknown, objects = {"Makefile"}, False, 0
    for stem in sorted({f.stem for end in ("o", "d") for f in beside.glob(f"*.{end}")}):
        origin = [f"src/{stem}", f"src/{stem}.cpp", f"portable/wasm/{stem}.cpp"]
        if stem == "api" or not any((folder / x).is_file() for x in origin):
            continue                    # a test's or a tool's, not this program's
        objects += (beside / f"{stem}.o").exists()
        if (beside / f"{stem}.d").exists():
            sources |= {w.rstrip(":") for w in (beside / f"{stem}.d").read_text().split()
                        if re.match(r"(src|portable)/", w)}
        else:
            unknown = True
    if not objects:
        return "has no object files beside it, so its age against its sources is unknown"
    if unknown:
        for d in ("src", "portable"):
            sources |= {str(f.relative_to(folder)) for f in (folder / d).rglob("*") if f.is_file()}
    at = min(m.stat().st_mtime for m in made)
    for name in sorted(sources):
        if name != "Makefile" and not (folder / name).exists():
            return f"is older than {name}, which is gone"
        if (folder / name).exists() and (folder / name).stat().st_mtime > at:
            return f"is older than {name}"
    return None


def stale(program):
    """How that is told, or None."""
    wrong = older(program)
    return wrong and (f"{'/'.join(program.parts[-3:])} {wrong}: build it again "
                      "(`make -B` if make finds nothing to do), or pass --allow-stale")


def stale_builds(root):
    root = pathlib.Path(root).resolve()
    programs = dict.fromkeys(built(root, b) for b in ("cpu", "cpu-wasm-f64", "webgpu-f32"))
    return [s for s in map(stale, programs) if s]


class Sel2Metal:
    """One backend of the sel2metal command."""

    def __init__(self, root, backend, allow_stale=False):
        self.name, self.backend, self.first = backend, backend, []
        self.program = built(root, backend)
        self.missing = f"no {self.program}: `make` in sel2metal builds it"
        if backend == "cpu-wasm-f64":
            self.backend, self.first = "cpu", ["node"]
            self.missing = (f"no {self.program}: `make WASM=1 EIGEN=DIR build-wasm/sel2metal.js` "
                            "in sel2metal builds it")
            if self.program.exists() and not shutil.which("node"):
                self.missing = "node is not installed"
        self.ready = self.program.exists() and (not self.first or bool(shutil.which("node")))
        self.stale, self.old = None, ""
        if self.ready and (told := stale(self.program)):
            if allow_stale:
                self.old = ", a stale build"
            else:
                self.ready, self.stale, self.missing = False, told, told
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
        """All the names at once; if that is refused, each alone, to see which. A
        crash is every name's: what one of them does alone does not excuse it.
        The hardware was there at the start, so nothing here is `not run`."""
        code, out, err, arrays = self.call(case, names, extra, data)
        if code == 0:
            return self.parse(names, out, arrays)
        message = one_line(re.sub(r"^(refused|error): ", "", err.strip() or out.strip()))
        # exit 2 is a refusal, and so is a syntax error, which has a place in the text
        told = code == 2 or (code == 1 and re.match(r"error: line \d+", err))
        if told and len(names) > 1:
            run = Run()
            for n in names:
                one = self.ask(case, [n], extra, data)
                run.answers.update(one.answers)
                run.where = run.where or one.where
            if any(not run.answered(n) for n in names):
                return run
            message = f"it refuses these together, though none alone: {message}"
        return Run({n: Refusal(message) if told else Crash(f"crashed: {message or f'exit {code}'}")
                    for n in names}, where="" if told else self.name + ASSUMED + self.old)

    def asked_for(self, said):
        """Is the backend that the output names the one this target stands for?"""
        if self.name == "cpu":
            return said.startswith("cpu") and not said.startswith("cpu-wasm")
        return re.match(re.escape(self.name) + r"(?![\w-])", said) is not None

    def parse(self, names, out, arrays):
        run, said, untold = Run(), None, []
        blocks = re.split(r"^(?=\S)", out, flags=re.M)
        for block in blocks:
            m = re.match(r"(\S+) (?:\((argmin|argmax|min|max)\):|=)", block)
            if not m or m[1] not in names:
                continue
            n, w = m[1], re.search(r"witness: \{(.*)\}", block, re.S)
            backend = re.search(r'backend: "?([^",}]+(?:\([^)]*\))?)', w[1]) if w else None
            if backend:
                here = backend[1].strip()
                if not self.asked_for(here):
                    said = here
                    run.answers[n] = Crash(f"asked for {self.name}, but it ran on {here}")
                    continue
                said = said or here
            else:
                untold.append(n)
            if not m[2]:
                if n in arrays:
                    run.answers[n] = Value(numeric(arrays[n]))
                continue
            field = lambda k: re.search(rf"{re.escape(k)}: ([^,}}]+)", w[1]) if w else None
            if not (field("status") and field("objective")):
                run.answers[n] = Crash("crashed: exit 0, but it printed no status and objective")
                continue
            point = {k[len(n) + 1:]: numeric(v) for k, v in arrays.items()
                     if k.startswith(n + ".")}
            status = field("status")[1].strip().strip('"')
            violated = field("c_viol")
            try:
                objective = parsed_number(field("objective")[1])
                violation = parsed_number(violated[1]) if violated else 0.0
            except (TypeError, ValueError):
                run.answers[n] = Crash("crashed: exit 0, but its objective or constraint "
                                       "figure is not a number")
                continue
            run.answers[n] = Solve(status in ANSWERS, point, objective, violation)
        for n in names:
            run.answers.setdefault(n, Crash("crashed: exit 0, but it printed no answer"))
        run.where = (said or self.name + ASSUMED) + (
            f", assumed for {', '.join(untold)}" if said and untold else "") + self.old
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
        return self.ask(case, case.names, *self.with_starts(case, points, HOLD))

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
        if "eval" in side or not side["float_check"].get("register"):
            self.stop = Refusal("its sidecar gives " + ("an `eval`, which is asked anew at each step"
                                if "eval" in side else "no float_check.register") +
                                ": this check compares a register, over all the steps of one call")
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
                               {v: numeric(report["solved_constants"][k])
                                for k, v in binds.items()})
        case.source = case.source.rstrip("\n") + f"\nverilog_answer = {call}\n"

    def run(self, case):
        if case.sidecar is None:
            return Run(no_build=Refusal("no sidecar, which sets the word format and the error bound"))
        if not self.root.is_dir():
            return Run(not_run=f"no checkout of sel2rtl at {self.root}")
        if self.stop:
            return Run(no_build=self.stop)
        name = case.sidecar["name"]
        with np.load(self.folder / f"{name}_traces.npz") as z:
            traces = {k: numeric(z[k]) for k in z.files if k != "_meta"}
            meta = json.loads(str(z["_meta"]))
        streams = [s["name"] if isinstance(s, dict) else s for s in case.sidecar.get("streams", [])]
        fed = max({len(case.data[s]) for s in streams if np.ndim(case.data.get(s))} or {meta["steps"]})
        steps, skipped, wrong = self.simulate(name, fed)
        if not steps:
            return Run(not_run="no Verilog simulator ran: " + "; ".join(skipped))
        where = " and ".join(steps) + (f" ({'; '.join(skipped)})" if skipped else "")
        said = lambda what: Run({"verilog_answer": what}, where=where, steps=steps)
        if wrong:
            return said(Crash(wrong))
        if not meta.get("aligned_with_sel"):
            return said(Refusal("its registers do not line up with sel's steps, so no value can be "
                                "compared"))
        register = case.sidecar["float_check"]["register"].split("__")[0]
        found = {tuple(map(int, k.split("__")[1:])): v for k, v in traces.items()
                 if k.split("__")[0] == register}
        if not found:
            return said(Crash(f"it gives no output for the register {register}"))
        out = np.full((len(next(iter(found.values()))),
                       *np.max(list(found), axis=0).astype(int) + 1), np.nan,
                      np.result_type(*found.values())) \
            if () not in found else found[()]
        if () not in found:
            for index, v in found.items():
                out[(slice(None), *index)] = v
        due = fed + bool(meta["includes_initial"])
        if len(out) != due:
            return said(Crash(f"its output has {len(out)} steps, and its input makes {due}"))
        run = said(Value(out, due))
        if self.solved:
            run.answers[self.solved[0]] = Solve(True, self.solved[1])
        return run

    def simulate(self, name, due):
        """({each simulator here: [the steps due, the steps it checked]}, why
        others did not run, the first thing that is wrong). The testbench holds
        the word expected at every step, so simulators that each match it match
        one another."""
        files = [str(self.folder / f"{name}.v"), str(self.folder / f"{name}_tb.v")]
        obj = self.folder / "verilator"
        kernel = self.root / "node_modules" / "@owaveform" / "kernel"
        tools = {
            "Icarus": [["iverilog", "-o", str(self.folder / "sim.vvp"), *files],
                       ["vvp", str(self.folder / "sim.vvp")]],
            "Verilator": [["verilator", "--binary", "--timing", "--top-module", "tb",
                           "-Wno-fatal", "-j", "2", "--Mdir", str(obj), *files], [str(obj / "Vtb")]],
            "owaveform": [["node", str(self.root / "src" / "verify_slice.mjs"), "build",
                           str(self.folder), name]]}
        skipped = [f"{t} is not installed" for t, c in tools.items() if not shutil.which(c[0][0])]
        steps = {t: [due, 0] for t, c in tools.items() if shutil.which(c[0][0])}
        if "owaveform" in steps and not kernel.is_dir():
            skipped.append("owaveform is not installed in sel2rtl")
            del steps["owaveform"]
        wrong = None
        for tool in steps:
            try:
                for c in tools[tool]:
                    r = subprocess.run(c, capture_output=True, text=True, timeout=SECONDS)
                    if r.returncode:
                        break
                code, text = r.returncode, r.stdout + r.stderr
            except subprocess.TimeoutExpired:
                code, text = None, f"no verdict in {SECONDS} s"
            ok = re.search(r"RTL OK: (\d+) steps bit-exact", text)
            bad = re.search(r"MISMATCH.*|RTL FAIL.*", text)
            if ok and not bad and code == 0:
                steps[tool][1] = int(ok[1])
                if int(ok[1]) != due:
                    wrong = wrong or f"{tool}: its testbench checked {ok[1]} of the {due} steps"
            else:
                why = bad[0] if bad else f"exit {code} after {ok[0]}" if ok else text
                wrong = wrong or f"{tool}: {one_line(why)[-160:]}; tolerance: bit for bit"
        return steps, skipped, wrong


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
                    for x, _ in limits:
                        positive(x, "a tolerance in sel2metal's owl/constraints.md")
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
                self.solved = positive(m[1], "the tolerance in sel's owl/components/compiler.md")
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

class Due:
    """Everything that has to be compared before a target may be called `same`,
    written down before it runs: (name, what) -> [how many, how many were]. A
    comparison marks what it did, and nothing else does, so what no rule
    thought of is left unmarked."""

    def __init__(self):
        self.items = {}

    def owe(self, name, what, count=1):
        self.items.setdefault((name, what), [0, 0])[0] += int(count)

    def mark(self, name, what, count=1):
        self.items.setdefault((name, what), [0, 0])[1] += int(count)

    def missing(self, name):
        mine = {what: c for (n, what), c in self.items.items() if n == name}
        return [f"{what} ({done} of {of})" if of > 1 else what
                for what, (of, done) in mine.items() if of != done] if mine else ["everything"]


# what a certified solve owes
VERDICT, WHOLE, OBJECTIVE = "verdict", "whole solution", "objective at its solution"
MET, MINIMUM = "constraints at its solution", "minimum"


@dataclasses.dataclass
class Finding:
    """What came of comparing one name."""
    status: str
    detail: str = ""
    name: str = ""
    limit: str = ""         # the tolerance it is the same within
    rests: str = ""         # why it was not compared at all
    alone: bool = False     # one reference stands for it, not two
    must: str = ""          # a line that lists it has to say this
    bounded: bool = False   # one that lists it has to bound the objective
    then: str = ""          # what it is once some target was compared with it


def unchecked(name, why, then=""):
    return Finding(UNCHECKED, f"{name}: not compared: {why}", name, rests=why, then=then)


@dataclasses.dataclass
class Line:
    """What the report says of one target."""
    status: str
    detail: str = ""
    parts: list = dataclasses.field(default_factory=list)       # each Finding that is not right
    same: list = dataclasses.field(default_factory=list)        # the names that are
    limits: list = dataclasses.field(default_factory=list)
    unanswered: list = dataclasses.field(default_factory=list)
    skipped: list = dataclasses.field(default_factory=list)


def limit(tol, absolute=False):
    return "bit for bit" if tol == 0 else f"{tol:g}" + (" absolute" if absolute else "")


def summed(found, reference=""):
    """One Line for all the findings of a target. `reference`: the only one
    there is, when only one answers."""
    if not found:
        return Line(REFUSED, "nothing in it could be compared")
    top = max(found, key=lambda f: WORST.index(f.status))
    same = [f for f in found if f.status in (SAME, OTHER)]
    wrong = [f for f in found if f.status in (REFUSED, DIFFERENT)]
    if len(wrong) == len(found) > 1 and len({(f.status, f.detail.split(": ", 1)[-1]) for f in found}) == 1:
        wrong = [Finding(top.status, top.detail.split(": ", 1)[-1])]    # the whole program's
        top = wrong[0]
    within = {}
    for f in same:
        if f.limit:
            within.setdefault(f.limit, []).append(f.name)
    ranked = sorted(within, key=lambda x: -len(within[x]))
    told = "".join(f", tolerance {x}" if x == ranked[0] else f", {x} for {', '.join(within[x])}"
                   for x in ranked)
    line = Line(UNCHECKED if top.status == OUTSIDE else top.status, top.detail,
                wrong + [f for f in found if f.status == UNCHECKED], [f.name for f in same], ranked,
                [f.name for f in found if f.status == NO_ANSWER],
                [f"{f.name} ({f.rests})" for f in found if f.rests])
    more = []
    rest = sum(f.status == top.status for f in (wrong if top in wrong else found)) - 1
    if top.status in (OTHER, REFUSED, DIFFERENT):
        more = [top.detail + (f" (and {rest} more)" if rest else "")]
        if same and top.status == REFUSED:
            more += [f"the other {len(same)} {'is' if len(same) == 1 else 'are'} the same{told}"]
    elif same:
        more = [f"{len(same)} answer{'s' * (len(same) != 1)}"
                f"{' the same' * (top.status != SAME)}{told}"]
    alone = [f.name for f in same if f.alone]
    if alone:
        more += [f"one reference ({reference})" if reference else
                 f"one reference for {', '.join(alone)}"]
    if line.unanswered:
        more += [f"no answer: {', '.join(line.unanswered)}"]
    if line.skipped:
        more += [f"not compared: {', '.join(line.skipped)}"]
    line.detail = "; ".join(more)
    return line


def show(x):
    x = numeric(x).item()
    if isinstance(x, complex):
        return f"{x.real:.17g}{x.imag:+.17g}i"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return format(x, ".17g")


def alike(got, want, tol, absolute=False):
    """Which elements are the same: the real part and the imaginary part, each by
    the tolerance. One with an imaginary part is never the same as one without.
    An integer is the same as another number only when that number is exactly it,
    so a float that lost a digit past 2^53 does not pass."""
    def part(got, want):
        got, want = np.asarray(got), np.asarray(want)
        if got.dtype.kind in "iu" or want.dtype.kind in "iu":
            return _alike_whole(got, want)
        with np.errstate(invalid="ignore", over="ignore"):
            finite = np.isfinite(want) & np.isfinite(got)
            near = np.abs(got - want) <= tol * (1.0 if absolute else np.maximum(1.0, np.abs(want)))
        return np.where(finite, near, (got == want) | (np.isnan(got) & np.isnan(want)))
    return part(got.real, want.real) & part(got.imag, want.imag) & ((got.imag == 0) == (want.imag == 0))


def _alike_whole(got, want):
    """Exact agreement when at least one side is an integer array."""
    got, want = np.broadcast_arrays(np.asarray(got), np.asarray(want))
    if got.dtype.kind in "iu" and want.dtype.kind in "iu":
        return got == want
    out = np.empty(got.shape, dtype=bool)
    for index in np.ndindex(got.shape):
        a, b = got[index], want[index]
        out[index] = _whole_equals(a, b)
    return out


def _whole_equals(a, b):
    """Python compares an int with a float exactly; numpy would round the int."""
    if isinstance(a, np.generic):
        a = a.item()
    if isinstance(b, np.generic):
        b = b.item()
    if isinstance(a, complex) or isinstance(b, complex):
        return False
    try:
        if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
            return int(a) == int(b)
        if isinstance(a, (int, np.integer)):
            return bool(np.isfinite(b) and float(b) == int(a))
        if isinstance(b, (int, np.integer)):
            return bool(np.isfinite(a) and float(a) == int(b))
    except (OverflowError, ValueError):
        return False
    return False


def compare_values(name, got, want, tol, absolute=False, due=None):
    """The first element that is not the same, or None. `tol` is a share of
    max(1, |want|), or of nothing for an absolute one. Marks in `due` what was."""
    got, want = numeric(got), numeric(want)
    if got.shape != want.shape:
        return Finding(DIFFERENT, f"{name} has shape {got.shape}, the reference {want.shape}")
    right = alike(got, want, tol, absolute)
    if due:
        due.mark(name, "shape")
        due.mark(name, "elements", right.sum())
    if right.all():
        return None
    at = tuple(int(i) for i in np.argwhere(~right)[0])
    place = f"{name}[{', '.join(map(str, at))}]" if at else name
    wrong = int((~right).sum())
    must = f"{name}: {wrong} of {right.size} elements differ" if wrong > 1 else ""
    return Finding(DIFFERENT, f"{must}{', the first ' if must else ''}{place} = {show(got[at])}, "
                   f"reference {show(want[at])}, tolerance {limit(tol, absolute)}"
                   + ("" if tol == 0 or absolute else " of max(1, |reference|)"), must=must)


def close(a, b, tol):
    return bool(alike(numeric(a), numeric(b), tol))


def moved(answer, at):
    """Did a reference judge another point than this one? sel2metal projects a
    start onto the linear equalities."""
    return any(k not in answer.point or np.shape(answer.point[k]) != np.shape(v) or not np.allclose(
        answer.point[k], v, rtol=1e-9, atol=1e-9) or np.any(
        (np.imag(answer.point[k]) == 0) != (np.imag(v) == 0)) for k, v in at.items())


def apart(got, want):
    """Is one solution complex where the other is real? Nothing may then be put
    into the reference, which could drop a part."""
    for k, v in got.point.items():
        kinds = ["complex" if np.iscomplexobj(numeric(x)) else "real"
                 for x in (v, (want.point or {}).get(k, 0.0))]
        if kinds[0] != kinds[1]:
            return f"its solution has {k} that is {kinds[0]}, where the reference's is {kinds[1]}"
    return None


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

    def lacks(self, name, got, want):
        """What is missing from the solution of a certified solve, or None. It
        is held to the unknowns of the reference's own solution."""
        if not got.point:
            return "its solution is missing"
        for k, v in (want.point or {}).items():
            if k not in got.point:
                return f"its solution lacks {k}"
            function = re.search(rf"\b{re.escape(k)}\s*:[^,\]]*->", self.case.defs[name].text)
            if np.size(got.point[k]) != np.size(v) and not function:    # coefficients may differ
                return (f"its solution has {k} of shape {np.shape(got.point[k])}, the reference "
                        f"{np.shape(v)}")
        for k, v in got.point.items():
            if not np.size(v) or not np.all(np.isfinite(v)):
                return f"its solution has {k} that is not a number"
        return apart(got, want)

    def solve(self, target, name, got, ref, own, points):
        """Is this solve right? `own` is every reference's own answer to it."""
        want = own[ref.name]
        if got.verdict is None or got.point is None:
            if not got.verdict:
                return Finding(REFUSED, f"{name}: it gives no verdict and no solution to check")
        if bool(got.verdict) != bool(want.verdict):
            said = lambda v: "an answer" if v else "no answer"
            return Finding(DIFFERENT, f"{name}: it reports {said(got.verdict)}, objective "
                           f"{show(got.objective) if got.objective is not None else 'unstated'}; "
                           f"the reference reports {said(want.verdict)}, objective "
                           f"{show(want.objective)}", bounded=True)
        self.due.mark(name, VERDICT)
        if not got.verdict:
            return Finding(NO_ANSWER)
        if what := self.lacks(name, got, want):
            return Finding(REFUSED if target == "verilog" and what != apart(got, want) else DIFFERENT,
                           f"{name}: it reports an answer, but {what}")
        self.due.mark(name, WHOLE)
        tol = self.tolerance(target, name, "objective")
        there = self.placed(ref).answers.get(name)
        if not isinstance(there, Solve):
            return Finding(DIFFERENT, f"{name}: its solution cannot be put into the reference: "
                                      f"{there.reason if there else 'no such selection'}")
        reported = got.objective if got.objective is not None else there.objective
        if not close(reported, there.objective, tol):
            return Finding(DIFFERENT, f"{name}: objective {show(reported)} reported, "
                           f"{show(there.objective)} in the reference at its solution, "
                           f"tolerance {tol:g} of max(1, |reference|)")
        self.due.mark(name, OBJECTIVE)
        # the target's own word for its constraints is not enough, nor is that
        # of a reference which moved the solution before it looked
        for r in [ref, *(r for r in self.references if r is not ref)]:
            held = self.placed(r).answers.get(name)
            if isinstance(held, Solve) and not moved(held, points[name]):
                if not held.violation <= FEASIBLE:
                    return Finding(DIFFERENT, f"{name}: a constraint is missed by {held.violation:.3g} "
                                   f"at its solution, reference 0, tolerance {FEASIBLE:g}")
                self.due.mark(name, MET)
                break
        if any(close(reported, o.objective, tol) for o in own.values() if o.verdict):
            self.due.mark(name, MINIMUM)
            return Finding(SAME, limit=limit(tol))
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
                self.due.mark(name, MINIMUM)
                return Finding(OTHER, f"{name}: objective {show(reported)}, reference "
                                      f"{show(want.objective)}; {r.name} certifies it",
                               limit=limit(tol))
        return Finding(DIFFERENT, f"{name}: objective {show(reported)}, reference "
                       f"{show(want.objective)}, tolerance {tol:g} of max(1, |reference|); "
                       + "; ".join(why))

    def owed(self, serving):
        """All that has to be compared of a target. A chip's steps are added
        by its own run, which counts them before it starts a simulator."""
        due = Due()
        for n in self.case.names:
            want = self.runs[serving[n].name].answers[n] if n in serving else None
            if isinstance(want, Solve):
                for what in [VERDICT] + [WHOLE, OBJECTIVE, MET, MINIMUM] * want.verdict:
                    due.owe(n, what)
            elif isinstance(want, Value):
                due.owe(n, "shape")
                due.owe(n, "elements", np.size(want.value))
        return due

    def simulated(self, run):
        """The steps that each simulator owes for a chip's answer, and did."""
        chip = "verilog_answer" if "verilog_answer" in self.case.names else next(iter(run.answers), "")
        for tool, (steps, done) in (run.steps or {"any simulator": (1, 0)}).items():
            self.due.owe(chip, f"steps in {tool}", steps)
            self.due.mark(chip, f"steps in {tool}", done)

    def check(self, target, run, serving, both, solves_only=False):
        """A Finding for each name of `run` against the references. serving:
        name -> the reference that stands for it. both: what two stand for."""
        case, found = self.case, []
        if target == "verilog":
            self.simulated(run)
        points = {n: a.point for n, a in run.answers.items()
                  if isinstance(a, Solve) and a.verdict and n in serving
                  and self.runs[serving[n].name].answers[n].verdict
                  and not self.lacks(n, a, self.runs[serving[n].name].answers[n])}
        placed = {}

        def put(ref):
            """The program as this reference has it with the target's solutions in it."""
            if ref.name not in placed:
                placed[ref.name] = ref.place(case, points) if points else self.runs[ref.name]
            return placed[ref.name]
        self.placed = put
        for n in case.names:
            f = self.one(target, run, serving.get(n), n, points, solves_only)
            if f:
                f.name, f.alone = n, n not in both
                found.append(f)
            elif not solves_only:
                found.append(unchecked(n, "nothing came of it"))
        for i, f in enumerate(found):
            if f.status in (SAME, OTHER, NO_ANSWER) and (left := self.due.missing(f.name)):
                found[i] = unchecked(f.name, "never looked at: " + ", ".join(left))
        return found

    def one(self, target, run, ref, n, points, solves_only):
        case, got = self.case, run.answers.get(n)
        if n not in run.answers and target == "verilog" and n != "verilog_answer":
            return Finding(OUTSIDE, rests="not in the Verilog")
        if ref is None:
            return Finding(DIFFERENT, f"{n}: it gives an answer that both references refuse") \
                if isinstance(got, (Value, Solve)) else \
                Finding(REFUSED, f"{n}: {got.reason if got else 'it gave nothing'}")
        want = self.runs[ref.name].answers[n]
        if isinstance(got, Refusal) or got is None:
            return Finding(REFUSED, f"{n}: {got.reason if got else 'it gave nothing'}")
        if isinstance(got, Crash):
            return Finding(DIFFERENT, f"{n}: {got.reason}")
        if isinstance(want, Solve):
            if isinstance(got, Value):      # a compiled min or max: its value and no more
                bad = compare_values(n, got.value, want.objective,
                                     self.tolerance(target, n, "objective"))
                return bad if bad and want.verdict else Finding(
                    REFUSED, f"{n}: it gives no verdict and no solution to check")
            own = {r.name: self.runs[r.name].answers[n] for r in self.judges
                   if self.runs[r.name].answered(n)}
            return self.solve(target, n, got, ref, own, points)
        if solves_only:
            return None
        if isinstance(got, Solve):
            return Finding(DIFFERENT, f"{n}: it gives a solve, the reference a value")
        behind = {s: a for s in sorted(reaches(case, n)) if s != n
                  and isinstance(a := self.runs[ref.name].answers.get(s), Solve)}
        # a chip has no solve of its own: its constants were solved for it
        open_ = [s for s, a in behind.items()
                 if (not a.verdict if target == "verilog" else s not in points)]
        if open_:
            return unchecked(n, f"rests on {', '.join(open_)}")
        if behind:
            want = self.placed(ref).answers[n]
        if not isinstance(want, Value):
            return Finding(DIFFERENT, f"{n}: the reference cannot evaluate it at its solution: "
                           + getattr(want, "reason", "it gives a solve"))
        if target == "verilog":
            bound = float(case.sidecar["float_check"]["max_error"])
            wanted, out = np.atleast_1d(want.value), got.value
            if len(out) == got.due and len(out) > len(wanted):
                self.notes.append(f"steps verilog was fed past the end of the reference's answer, "
                                  f"which are not compared: {len(out) - len(wanted)}")
                out = out[:len(wanted)]
            return compare_values(n, out, wanted, bound, True, self.due) or \
                Finding(SAME, limit=limit(bound, True))
        tol = self.tolerance(target, n)
        return compare_values(n, got.value, want.value, tol, due=self.due) or \
            Finding(SAME, limit=limit(tol))

    # the whole case

    def go(self):
        case, refs = self.case, self.references
        self.unread, self.loose = [], list(case.loose)
        for r in refs:
            run = self.runs[r.name] = r.run(case)
            self.unread += [n for n in case.names if run.answers.get(n) == NOTHING]
            case.names = [n for n in case.names if n not in self.unread]
        runs = [self.runs[r.name] for r in refs]
        answered = [r for r, run in zip(refs, runs) if any(run.answered(n) for n in case.names)]
        serving = {n: r for n in case.names
                   for r in reversed(refs) if self.runs[r.name].answered(n)}   # sel, if it can
        both = [n for n in case.names if all(run.answered(n) for run in runs)]
        self.refer(runs, both)
        self.agreed = bool(answered) and all(self.lines[r.name].status in (
            SAME, OTHER, NO_ANSWER, UNCHECKED, REFUSED) for r in refs)
        for t in self.targets:
            if self.quick and t.name != self.quick:
                continue
            self.due = self.owed(serving)
            if answered and not self.agreed:
                self.runs[t.name] = Run(not_run="the references disagree, so nothing could judge it")
            else:
                self.runs[t.name] = t.run(case)
            run = self.runs[t.name]
            if run.not_run:
                self.lines[t.name] = Line(NOT_RUN, run.not_run)
            elif run.no_build:
                self.lines[t.name] = summed([Finding(
                    REFUSED if isinstance(run.no_build, Refusal) else DIFFERENT, run.no_build.reason)])
            elif not answered:
                self.lines[t.name] = self.unopposed(run)
            else:
                self.lines[t.name] = summed(self.check(t.name, run, serving, both),
                                            answered[0].name if len(answered) == 1 else "")
        self.settle()
        return self

    def settle(self):
        """What only one reference answers was compared if a target agreed with
        it. Then say which parts of the program nothing here was compared by."""
        case, refs = self.case, [r.name for r in self.references]
        same = {n for t, line in self.lines.items() if t not in refs for n in line.same + line.unanswered}
        for r in refs:
            if self.agreed and any(f.then and f.name in same for f in self.found[r]):
                self.lines[r] = summed([Finding(f.then, name=f.name, alone=True)
                                        if f.then and f.name in same else f for f in self.found[r]])
        if case.only is not None:
            return
        read = set().union(*(reaches(case, n) for n in case.names))
        for n, d in case.defs.items():
            if n not in read and n not in case.names:
                self.loose.append(f"{n}: not compared: it is " + (
                    "a function" if d.kind == "function" else "not a number or an array") +
                    ", and nothing that has an answer uses it")
        inner = [n for n, d in case.defs.items() if d.inner and n in read]
        if inner:
            self.notes.append("a solve inside an expression has no name to ask a verdict by, so it "
                              f"is compared by value only: in {', '.join(inner)}")

    def refer(self, runs, both):
        """The lines of the two references: each one's own refusals and crashes,
        and what each finds in the other's answers."""
        first, second = self.references
        found = self.found = {}
        for r, run in zip(self.references, runs):
            found[r.name] = []
            for n in self.case.names:
                a = run.answers.get(n)
                if isinstance(a, (Refusal, Crash)):
                    found[r.name].append(Finding(REFUSED if isinstance(a, Refusal) else DIFFERENT,
                                                 f"{n}: {a.reason}", n))
                elif a is not None and n not in both:
                    solved = isinstance(a, Value) or a.verdict
                    found[r.name].append(unchecked(n, f"only {r.name} answers it",
                                                   SAME if solved else NO_ANSWER))
        if both:
            ahead = self.pair(second, first, both)
            wrong = {f.name for f in ahead if f.status == DIFFERENT}
            found[second.name] += ahead
            if any(isinstance(runs[0].answers[n], Solve) for n in both):
                found[second.name] += [
                    dataclasses.replace(f, detail=f"checking {first.name}'s answer: {f.detail}")
                    for f in self.pair(first, second, both, solves_only=True)
                    if f.status == DIFFERENT and f.name not in wrong]
            found[first.name] += [dataclasses.replace(f, status=SAME if f.status == OTHER else f.status)
                                  for f in ahead if f.status != DIFFERENT]
        for r, run in zip(self.references, runs):
            self.lines[r.name] = Line(NOT_RUN, run.not_run) if run.not_run else \
                summed(found[r.name]) if found[r.name] or both else \
                Line(REFUSED, "the program defines nothing that has an answer")
        for r, other in zip(self.references, reversed(self.references)):
            if self.lines[other.name].status == DIFFERENT and both and (
                    not found[r.name] or self.lines[r.name].status in (SAME, NO_ANSWER, UNCHECKED)) and \
                    self.lines[other.name].detail != UNLIKE.format(r.name):
                self.lines[r.name] = Line(DIFFERENT, UNLIKE.format(other.name), [
                    p for p in self.lines[r.name].parts if p.status == UNCHECKED])

    def pair(self, who, ref, names, solves_only=False):
        """One reference held to the other, over the names both answer."""
        case, self.case = self.case, dataclasses.replace(self.case)
        self.case.names, self.case.defs, self.judges = names, case.defs, [ref]
        run = self.runs[who.name]
        run = dataclasses.replace(run, answers={n: run.answers[n] for n in names})
        serving = {n: ref for n in names}
        self.due = self.owed(serving)
        try:
            return self.check(who.name, run, serving, names, solves_only)
        finally:
            self.case, self.judges = case, self.references

    def answered(self):
        """Did any target but the references give an answer that was right?"""
        return any(line.same for t, line in self.lines.items()
                   if t not in [r.name for r in self.references])

    def unopposed(self, run):
        """A target's line when there is no reference to compare it with."""
        return summed([Finding(DIFFERENT, f"{n}: {a.reason}") if isinstance(a, Crash) else
                       Finding(REFUSED, f"{n}: {a.reason}") if isinstance(a, Refusal) else
                       Finding(DIFFERENT, f"{n}: it gives an answer that both references refuse")
                       for n, a in run.answers.items()])


# --- the verdict on a case ----------------------------------------------------

def lists(text, part):
    """Does a known line's text list this difference? A verdict is listed with
    its objective: `f: it reports no answer, objective 0 within 1e-6`."""
    if m := re.fullmatch(r"(.*\bobjective) (\S+) within (\S+)", text):
        said = re.search(re.escape(m[1]) + r" ([^\s;,]+)", part.detail)
        try:
            return bool(said) and abs(float(said[1]) - float(m[2])) <= float(m[3])
        except ValueError:                  # it states none
            return False
    crash = re.search(r"crashed: (?:\S+\s?){1,4}", part.detail)     # its kind is not enough
    return text in part.detail and part.must in text and not part.bounded and \
        (not crash or crash[0].strip() in text)


def failures(comparison, known, required):
    """(why the case fails, the known lines it used)"""
    case, lines, out, used = comparison.case, comparison.lines, [], set()
    refs = [r.name for r in comparison.references]

    def unlisted(target, parts):
        """The parts that no known line lists. A line lists one part, so that it
        cannot hide another."""
        left = list(parts)
        for k in (k for k in known if k[:2] == (case.id, target)):
            hits = [p for p in parts if lists(k[2], p)]
            if hits:
                used.add(k)
            if len(hits) > 1:
                out.append(f"the listed '{k[2]}' fits {len(hits)} differences of {target}: "
                           "list each by itself")
            left = [p for p in left if len(hits) != 1 or p is not hits[0]]
        return left

    def told(what, target, left):
        """`what`, and which part is not listed when others are."""
        some = len(left) < sum(p.status != UNCHECKED for p in lines[target].parts)
        return what + (f"; not listed: {'; '.join(p.detail for p in left)}" if some else "")

    for t in [*comparison.references, *comparison.targets]:
        if getattr(t, "stale", None) and t.name in lines:
            out.append(t.stale)         # never listed: build it again
    if case.expect_refused:
        for t, f in lines.items():
            if f.status == NOT_RUN:
                if t in required or t in refs:
                    out.append(f"{t} is required and did not run")
            elif f.status != REFUSED and unlisted(t, f.parts or [Finding(f.status, f.detail)]):
                out.append(f"{t} does not refuse it, and every target should")
        return list(dict.fromkeys(out)), used
    disagree = False
    for t in refs:
        f = lines[t]
        if f.status == NOT_RUN:
            out.append(f"the reference {t} did not run")
            disagree = True
        elif f.status in (DIFFERENT, REFUSED) and f.detail not in [UNLIKE.format(r) for r in refs]:
            left = unlisted(t, [p for p in f.parts if p.status != UNCHECKED] or
                            [Finding(f.status, f.detail)])
            if any(p.status == DIFFERENT for p in left):
                out.append(told("the references disagree", t, left))
                disagree = True
            elif left:
                out.append(told(f"{t} refuses it, so only one reference answers"
                                if any(lines[r].status != REFUSED for r in refs)
                                else "both references refuse it", t, left))
    # what the references could not compare is the case's; more than that is a target's
    whole = list(dict.fromkeys([*comparison.loose, *(
        p.detail for r in refs for p in lines[r].parts if p.status == UNCHECKED)]))
    out += [p.detail for p in unlisted(ALL, [Finding(UNCHECKED, w) for w in whole])]
    good = False
    for t, f in lines.items():
        if t in refs:
            continue
        left = unlisted(t, [p for p in f.parts if p.detail not in whole])
        out += [f"{t}: {p.detail}" for p in left if p.status == UNCHECKED]
        if f.status == UNCHECKED and not f.parts:
            out.append(f"{t} was compared in nothing")
        wrong = [p for p in left if p.status == DIFFERENT]
        refused = [p for p in left if p.status == REFUSED]
        if wrong:
            out.append(told(f"{t} is different", t, [p for p in left if p.status != UNCHECKED]))
        elif f.same and f.status != REFUSED:
            good = True
        if t in required and f.status == NOT_RUN:
            out.append(f"{t} is required and did not run")
        elif t in required and refused:
            out.append(f"{t} is required and refused: {refused[0].detail}")
    if not good and not disagree:
        what = "no other target answered" if any(
            SAME in (f.status, f.then) or f.status in (OTHER, REFUSED, DIFFERENT)
            for r in refs for f in comparison.found[r]) else "nothing was answered"
        if unlisted(ALL, [Finding(DIFFERENT, what)]):
            out.append(what)
    return list(dict.fromkeys(out)), used


def read_known(path):
    out = []
    try:
        text = pathlib.Path(path).read_text()
    except OSError as e:
        raise Usage(f"{path}: {e}")
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = tuple(p.strip() for p in line.split(" | ", 3))
        if len(parts) != 4 or not all(parts):
            raise Usage(f"{path}:{i}: write it as `case | target | what is reported | why it is listed`")
        if parts[1] not in [*REFERENCES, *TARGETS, ALL]:
            raise Usage(f"{path}:{i}: there is no target '{parts[1]}'")
        if m := re.search(r"\bobjective \S+ within (\S+)$", parts[2]):
            positive(m[1], f"{path}:{i}: the bound")
        elif "it reports" in parts[2]:
            raise Usage(f"{path}:{i}: end it with `objective X within E`, so that it lists that one only")
        if re.search(r"crashed: \w+$", parts[2]):
            raise Usage(f"{path}:{i}: give the crash's message, and not only its kind")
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
            # Keep integers as integers: dtype=float would round 2^53+1 to 2^53.
            return {k: np.asarray(v) for k, v in json.loads(path.read_text()).items()}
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


def checkout(folder):
    """A compiler's name, its commit, and whether its files are changed since."""
    def git(*a):
        try:
            r = subprocess.run(["git", "--no-optional-locks", "-C", str(folder), *a],
                               capture_output=True, text=True, timeout=60)
            return r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None
    folder = pathlib.Path(folder).resolve()
    top, head = git("rev-parse", "--show-toplevel"), git("rev-parse", "HEAD")
    if not head or not top or pathlib.Path(top).resolve() != folder:
        return f"{folder.name}, commit unknown"
    changed = git("status", "--porcelain")
    return f"{folder.name} {head[:12]}" + (
        "" if changed == "" else " with uncommitted changes" if changed else ", its changes unknown")


class Command:
    def __init__(self, root, known=(), required=(), allow_stale=False):
        root = pathlib.Path(root).resolve()
        apart = Apart(root)
        self.references = [Remote("sel", apart), Sel2Metal(root, "cpu", allow_stale)]
        self.targets = [Remote("sel compile", apart), Sel2Metal(root, "cpu-wasm-f64", allow_stale),
                        *(Sel2Metal(root, b, allow_stale) for b in GPU), Verilog(root)]
        self.tolerances = Tolerances(root)
        self.known, self.required = list(known), set(required)
        for t in self.required - set(TARGETS):
            raise Usage(f"there is no target '{t}': {', '.join(TARGETS)}")

    def read(self, case):
        """The case's statements, from sel's parser: it decides what they are."""
        case.read(next(filter(None, (r.statements(case.source) for r in self.references
                                     if hasattr(r, "statements"))), None) or as_text(case.source))

    def compare(self, case, quick=None):
        self.read(case)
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
                    self.read(case)             # it may have added verilog_answer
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
            return Report(case.id, case.seed, {t: Line(NOT_RUN, "the case could not be asked")
                                               for t in [*REFERENCES, *TARGETS]}, [], {}, [str(e)], set(), False)
        why, used = failures(c, self.known, self.required)
        r = Report(case.id, case.seed, c.lines, c.notes, {t: x.where for t, x in c.runs.items()},
                   why, used, case.expect_refused or c.answered(), c.unread)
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
    answered: bool              # something was, or it was right to refuse it
    unread: list = dataclasses.field(default_factory=list)
    smaller: Case = None

    def print(self, brief):
        """All of it, or only what is not `same`."""
        odd = {t for t, f in self.lines.items() if f.status in (OTHER, UNCHECKED, DIFFERENT)
               or f.unanswered or f.skipped or t in {k[1] for k in self.used}
               or (self.why and t in REFERENCES and f.status != SAME)}
        if brief and not odd and not self.why and not self.notes and not self.used:
            return
        print(self.id if brief else f"{self.id}, seed {self.seed}, on {machine()}")
        for t, f in self.lines.items():
            if not brief or t in odd:
                on = f" [{self.where[t]}]" if not brief and self.where.get(t) else ""
                print(f"  {f.status:<14}{t:<14}{f.detail}{on}")
                for p in [p for p in f.parts if p.detail not in f.detail
                          and p.status != UNCHECKED and (p.status == DIFFERENT or t in REFERENCES)]:
                    print(f"  {'':<14}{'':<14}and {p.detail}")
        if self.unread and not brief:
            print(f"  not a number or an array, so compared only through what uses it: "
                  f"{', '.join(self.unread)}")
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
        limits = sorted({x for f in found for x in f.limits}, key=lambda x: (len(x), x))
        on = {r.where.get(t) for r in reports} - {None, "", t} or {
            f.detail for f in found if f.status == NOT_RUN}
        print(f"  {t:<14}{', '.join(f'{n} {s}' for s, n in counts if n)}"
              + (f"; tolerance {', '.join(limits)}" if limits else "")
              + (f"; {sum(len(f.unanswered) for f in found)} solves without an answer, "
                 f"{sum(len(f.skipped) for f in found)} values not compared"
                 if any(f.unanswered or f.skipped for f in found) else "")
              + (f" [{'; '.join(sorted(on))}]" if on else ""))
    none = [r.id for r in reports if not r.answered]
    if none:
        print(f"  {len(none)} in which no target but the references answered: {', '.join(none)}")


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
                    help="fail if this target does not run, or refuses")
    ap.add_argument("--allow-stale", action="store_true",
                    help="run a sel2metal build that is older than its sources")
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
        home = pathlib.Path(args.compilers)
        print("compilers: " + "; ".join(checkout(home / c) for c in ("sel", "sel2metal", "sel2rtl")))
        old = stale_builds(home) if args.allow_stale else []
        for s in old:
            print(f"--allow-stale: {s.split(': ')[0]}")
        done = []
        for r in reports(cases, (args.compilers, known, args.require, args.allow_stale), args.jobs):
            r.print(brief=len(cases) > 1)
            sys.stdout.flush()
            done.append(r)
        if len(cases) > 1:
            summary(done)
        print(f"note: {SHARE}")
        gone = []
        seen = {r.id for r in done}
        for k in (k for k in known if not any(k in r.used for r in done)):
            if k[0] not in seen:
                print(f"listed, but not checked, as that case was not in this run: {' | '.join(k)}")
                continue
            absent = any(r.id == k[0] and k[1] in r.lines and r.lines[k[1]].status == NOT_RUN
                         for r in done)
            print(f"{'listed, but not checked, as it did not run' if absent else 'FAILS: listed, but it is gone'}"
                  f": {' | '.join(k)}")
            gone += [] if absent else [k]
        ok = bool(done) and not gone and not any(r.why for r in done)
        print("FAIL" if not ok else ("PASS" if any(r.answered for r in done) else
                                     "NO ANSWER, as listed") + (", with --allow-stale" if old else ""))
        return 0 if ok else 1
    except Usage as e:
        print(f"compare.py: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
