"""Every kind of difference compare-targets names is planted in a build, and must
be caught; the same build without the fault must pass.

The first half stands in for the compilers with a small problem solved in numpy,
so each rule is tested alone. The second half plants faults in the real ones. It
needs sel, sel2metal and sel2rtl beside this repository, or in the directory
$COMPILERS names, and is skipped without them unless $COMPILERS is set.
"""
import contextlib
import dataclasses
import io
import json
import os
import pathlib
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))
import compare
from compare import (DIFFERENT, NOT_RUN, OTHER, REFUSED, SAME, Case, Crash, Refusal, Run, Solve,
                     Usage, Value)

# --- one problem, solved here -------------------------------------------------
#
# f has minima near x = -1.04 (the lower) and x = 0.96, and x <= 5; y reads f; v does not.

SOURCE = "v = [1, 2]\nf = @[x: R] (x^2 - 1)^2 + 0.3 x st x <= 5\ny = 2 f\n"
LOW, HIGH, TOP = (float(r.real) for r in sorted(np.roots([4, 0, -4, 0.3]), key=lambda r: (
    r.real > 0.5, r.real > -0.5))[:1] + sorted(np.roots([4, 0, -4, 0.3]), key=lambda r: -r.real)[:2])


def objective(x):
    return (x * x - 1) ** 2 + 0.3 * x


def descend(x):
    for _ in range(200):
        g, h = 4 * x ** 3 - 4 * x + 0.3, 12 * x * x - 4
        x -= g / h if h > 1 else 0.05 * np.sign(g)
    return float(x)


def solved(x, verdict=True, report=None):
    x = float(x)
    return Solve(verdict, {"x": np.array(x)}, objective(x) if report is None else report,
                 max(0.0, x - 5))


class Build:
    """A correct build, and what is planted in it."""
    where = "here"

    def __init__(self, name, at=LOW, **planted):
        self.name, self.at, self.planted = name, at, planted

    def run(self, case):
        if "not_run" in self.planted:
            return Run(not_run=self.planted["not_run"])
        run = self.place(case, {"f": {"x": self.at}})
        run.answers.update(self.planted)
        return Run({n: a for n, a in run.answers.items() if n in case.names}, where=self.where)

    def place(self, case, points):
        x = float(points.get("f", {"x": self.at})["x"])
        return Run({"v": Value(np.array([1.0, 2.0])), "f": solved(x), "y": Value(np.array(2 * x))})

    def resolve(self, case, points, name):
        x = float(points["f"]["x"])
        if abs(12 * x * x - 4) > 1 and abs(4 * x ** 3 - 4 * x + 0.3) < 1e-6:
            return solved(x), (objective(x) - 1e-4 if 12 * x * x < 4 else None)
        return solved(descend(x)), None


class Limits:
    def value(self, target, case, name):
        return 2e-4 if target in compare.SINGLE else 1e-10

    def objective(self, target, case, name):
        return 2e-4 if target in compare.SINGLE else 1e-7


def ask(*targets, source=SOURCE, refs=None, known=(), require=(), **more):
    case = Case("prog.sel", source, **more)
    c = compare.Comparison(case, refs or [Build("sel"), Build("cpu")], list(targets), Limits()).go()
    why, used = compare.failures(c, list(known), set(require))
    c.used = used
    return c.lines, why, c


class Rules(unittest.TestCase):
    def one(self, status, words="", source=SOURCE, name="metal-df64", **planted):
        """The planted build is `status`; a correct one beside it is still `same`."""
        lines, why, _ = ask(Build(name, **planted), Build("cpu-wasm-f64"), source=source)
        self.assertEqual(lines[name].status, status, lines[name].detail)
        self.assertIn(words, lines[name].detail)
        self.assertEqual(lines["cpu-wasm-f64"].status, SAME)
        self.assertEqual(bool(why), status == DIFFERENT, why)
        return lines[name].detail

    def test_a_correct_build_passes(self):
        self.one(SAME, "3 answers")

    def test_a_wrong_value_names_the_element_both_numbers_and_the_tolerance(self):
        d = self.one(DIFFERENT, v=Value(np.array([1.0, 2.0 + 1e-8])))
        self.assertIn("v[1] = 2.00000001, reference 2, tolerance 1e-10", d)

    def test_a_value_inside_the_tolerance_is_the_same(self):
        self.one(SAME, v=Value(np.array([1.0, 2.0 + 1e-11])))
        self.one(SAME, name="metal-f32", v=Value(np.array([1.0, 2.0001])))

    def test_every_element_is_compared(self):
        big = Value(np.array([1.0, np.nan]))
        self.one(DIFFERENT, "v[1] = nan", v=big)
        self.one(DIFFERENT, "v[0] = inf", v=Value(np.array([np.inf, 2.0])))
        self.one(DIFFERENT, "shape", v=Value(np.array([1.0, 2.0, 3.0])))

    def test_an_infinity_the_reference_has_too_is_the_same(self):
        both = lambda n: Build(n, v=Value(np.array([np.inf, np.nan])))
        lines, why, _ = ask(both("metal-df64"), refs=[both("sel"), both("cpu")])
        self.assertEqual((lines["metal-df64"].status, why), (SAME, []))
        lines, _, _ = ask(Build("metal-df64", v=Value(np.array([-np.inf, np.nan]))),
                          refs=[both("sel"), both("cpu")])
        self.assertEqual(lines["metal-df64"].status, DIFFERENT)

    def test_a_verdict_differs_however_close_the_numbers(self):
        self.one(DIFFERENT, "reports no answer", f=solved(LOW, verdict=False))

    def test_a_certificate_the_references_reject(self):
        refs = [Build(n, f=solved(LOW, verdict=False)) for n in ("sel", "cpu")]
        lines, why, _ = ask(Build("metal-df64"), refs=refs)
        self.assertEqual(lines["metal-df64"].status, DIFFERENT)
        self.assertIn("the reference reports no answer", lines["metal-df64"].detail)
        self.assertTrue(why)

    def test_where_none_has_an_answer_only_the_verdicts_are_compared(self):
        none = lambda n, x: Build(n, f=solved(x, verdict=False), y=Value(np.array(2 * x)))
        lines, why, _ = ask(none("metal-df64", 3.0), refs=[none("sel", 1.0), none("cpu", 2.0)])
        self.assertEqual((lines["metal-df64"].status, why), (SAME, []))

    def test_an_objective_that_is_not_the_one_at_its_solution(self):
        self.one(DIFFERENT, "in the reference at its solution",
                 f=solved(LOW, report=objective(LOW) - 1e-3))
        # right number, wrong point
        self.one(DIFFERENT, "in the reference at its solution",
                 f=solved(LOW + 0.1, report=objective(LOW)))

    def test_a_broken_constraint(self):
        class Far(Build):
            def place(self, case, points):
                run = super().place(case, points)
                if "f" in points and float(points["f"]["x"]) != self.at:
                    run.answers["f"].violation = 1e-5
                return run
        lines, why, _ = ask(Build("metal-df64", at=LOW + 1e-9), refs=[Far("sel"), Far("cpu")])
        self.assertEqual(lines["metal-df64"].status, DIFFERENT)
        self.assertIn("constraint is missed by 1e-05", lines["metal-df64"].detail)
        self.assertTrue(why)

    def test_another_minimum_is_listed_and_passes(self):
        lines, why, _ = ask(Build("metal-df64", at=HIGH))
        self.assertEqual((lines["metal-df64"].status, why), (OTHER, []), lines)

    def test_a_value_that_reads_another_minimum_is_checked_there(self):
        self.one(DIFFERENT, "y = 7", at=HIGH, y=Value(np.array(7.0)))

    def test_another_minimum_fails_when_the_program_says_there_is_one(self):
        self.one(DIFFERENT, "says its minimum is unique", at=HIGH,
                 source="-- compare: unique f\n" + SOURCE)

    def test_a_maximum_is_not_another_minimum(self):
        self.one(DIFFERENT, "beside it", at=TOP)

    def test_a_point_that_is_no_minimum_is_different(self):
        self.one(DIFFERENT, "goes from there to", at=HIGH + 0.2)

    def test_a_crash_is_different_and_never_a_refusal(self):
        self.one(DIFFERENT, "crashed", v=Crash("crashed: Segmentation fault"))

    def test_a_build_with_no_verdict_is_not_an_agreement(self):
        lines, why, _ = ask(Build("sel compile", f=Value(np.array(objective(LOW)))))
        self.assertEqual(lines["sel compile"].status, REFUSED)
        self.assertIn("no other target answered", why)
        lines, _, _ = ask(Build("sel compile", f=Value(np.array(9.0))))
        self.assertEqual(lines["sel compile"].status, DIFFERENT)


class Counting(unittest.TestCase):
    """What did not run or was refused is never an agreement."""

    def test_nothing_but_the_references(self):
        no = {"not_run": "no NVIDIA GPU"}
        lines, why, _ = ask(Build("cuda-f64", **no), Build("metal-f32", f=Refusal("no @ here")))
        self.assertEqual(lines["cuda-f64"].status, NOT_RUN)
        self.assertEqual(lines["cuda-f64"].detail, "no NVIDIA GPU")
        self.assertEqual(lines["metal-f32"].status, REFUSED)
        self.assertIn("no @ here", lines["metal-f32"].detail)
        self.assertEqual(why, ["no other target answered"])

    def test_a_required_target_must_run(self):
        no = Build("cuda-f64", not_run="no NVIDIA GPU")
        self.assertEqual(ask(no, Build("metal-df64"))[1], [])
        self.assertEqual(ask(no, Build("metal-df64"), require=["cuda-f64"])[1],
                         ["cuda-f64 is required and did not run"])

    def test_references_that_disagree(self):
        cpu = Build("cpu", v=Value(np.array([1.0, 2.5])))
        lines, why, _ = ask(Build("metal-df64"), refs=[Build("sel"), cpu])
        self.assertIn("v[1] = 2.5, reference 2", lines["cpu"].detail)
        self.assertIn("the references disagree", why)
        self.assertNotIn(SAME, [line.status for line in lines.values()])

    def test_another_minimum_between_the_references_is_no_disagreement(self):
        lines, why, _ = ask(Build("metal-df64"), Build("metal-f32", at=HIGH),
                            refs=[Build("sel"), Build("cpu", at=HIGH)])
        self.assertEqual((lines["cpu"].status, why), (OTHER, []))
        self.assertEqual([lines[t].status for t in ("metal-df64", "metal-f32")], [SAME, SAME])

    def test_each_reference_checks_the_other(self):
        # sel's answer is a maximum that sel itself certifies; only cpu can tell
        class Trusting(Build):
            def resolve(self, case, points, name):
                return solved(points["f"]["x"]), None
        lines, why, _ = ask(Build("metal-df64"), refs=[Trusting("sel", at=TOP), Build("cpu")])
        self.assertIn("the references disagree", why)

    def test_one_reference(self):
        cpu = Build("cpu", **{n: Refusal("no such builtin") for n in "vfy"})
        lines, why, _ = ask(Build("metal-df64"), refs=[Build("sel"), cpu])
        self.assertEqual(lines["metal-df64"].status, SAME)
        self.assertIn("one reference", lines["metal-df64"].detail)
        self.assertTrue(why)
        known = [("prog.sel", "cpu", "no such builtin")]
        self.assertEqual(ask(Build("metal-df64"), refs=[Build("sel"), cpu], known=known)[1], [])
        other = [("prog.sel", "cpu", "another reason")]
        self.assertTrue(ask(Build("metal-df64"), refs=[Build("sel"), cpu], known=other)[1])

    def test_one_definition_that_both_references_refuse(self):
        no = {"v": Refusal("unknown name")}
        refs = [Build("sel", **no), Build("cpu", **no)]
        lines, why, _ = ask(Build("metal-df64", **no), Build("metal-f32"), refs=refs)
        self.assertEqual(lines["metal-df64"].status, REFUSED)
        self.assertIn("the other 2 are the same", lines["metal-df64"].detail)
        self.assertEqual(lines["metal-f32"].status, DIFFERENT)
        self.assertIn("both references refuse", why[0])

    def test_a_reference_that_did_not_run_fails(self):
        lines, why, _ = ask(Build("metal-df64"),
                            refs=[Build("sel"), Build("cpu", not_run="not built")])
        self.assertEqual(lines["cpu"].status, NOT_RUN)
        self.assertIn("the reference cpu did not run", why)

    def test_both_references_refuse(self):
        no = {n: Refusal("unknown name") for n in "vfy"}
        refs = [Build("sel", **no), Build("cpu", **no)]
        self.assertTrue(ask(Build("metal-df64", **no), refs=refs)[1])
        expected = "-- compare: refused because v is spelled wrong\n" + SOURCE
        self.assertEqual(ask(Build("metal-df64", **no), refs=refs, source=expected)[1], [])
        lines, why, _ = ask(Build("metal-df64"), refs=refs, source=expected)
        self.assertEqual(why, ["metal-df64 does not refuse it, and every target should"])

    def test_a_listed_disagreement_passes_until_it_agrees(self):
        known = [("prog.sel", "metal-f32", "v[1]")]
        bad = Build("metal-f32", v=Value(np.array([1.0, 3.0])))
        _, why, c = ask(bad, Build("metal-df64"), known=known)
        self.assertEqual((why, c.used), ([], set(known)))
        _, why, c = ask(Build("metal-f32"), Build("metal-df64"), known=known)
        self.assertEqual(c.used, set())             # so `main` fails it as stale
        _, why, _ = ask(Build("metal-f32", v=Value(np.array([4.0, 2.0]))), known=known)
        self.assertTrue(why)                        # another fault is not the listed one


class Reading(unittest.TestCase):
    def test_a_wider_tolerance_needs_a_reason_and_is_printed(self):
        far = Build("metal-df64", v=Value(np.array([1.0, 2.001])))
        said = "-- compare: tolerance v 1e-3 because v is chaotic\n" + SOURCE
        lines, why, c = ask(far, source=said)
        self.assertEqual((lines["metal-df64"].status, why), (SAME, []))
        self.assertEqual(c.notes, ["the program states tolerance 0.001 for v: v is chaotic"])
        for bad in ("tolerance v 1e-3", "unique nothing", "tolerance v wide because x", "uniqe f"):
            with self.assertRaises(Usage):
                Case("p", f"-- compare: {bad}\n" + SOURCE)

    def test_random_draws_must_be_data(self):
        for text in ("y = E[z ~ N(0, 1)] z", "f = @[x: R] x^2\nf via newton seeds 0..3",
                     "f = @[x: R] x^2\nf via sgd(0.1, 9) batch 4"):
            self.assertIsNotNone(compare.draws(text), text)
        self.assertIsNone(compare.draws("k = rng(0)  -- seeds ~ N\nu = rngunit(k)\nf via newton"))

    def test_missing_hardware_is_not_a_crash(self):
        # what sel2metal prints, with the exit status it gives
        for code, said in ((2, "refused: this build has no CUDA execution backend (build with CUDA=1)"),
                           (2, "refused: this build has no Metal backend (it was made with PORTABLE=1)"),
                           (1, "error: Requested metal-f32, but Metal GPU is unavailable in this "
                               "process sandbox"),
                           (1, "error: CUDA GPU device unavailable (unavailable (no CUDA device))"),
                           (1, "error: WebGPU is unavailable (none: no WebGPU adapter)"),
                           (1, "error: index out of range")):
            with tempfile.TemporaryDirectory() as tmp:
                program = pathlib.Path(tmp) / "sel2metal" / "build" / "sel2metal"
                program.parent.mkdir(parents=True)
                program.write_text(f"#!/bin/sh\necho '{said}' >&2\nexit {code}\n")
                program.chmod(0o755)
                run = compare.Sel2Metal(pathlib.Path(tmp), "metal-f32").run(Case("p", "y = 1\n"))
            if "range" in said:
                self.assertIsInstance(run.answers["y"], Crash)
            else:
                self.assertIn(said.split(": ", 1)[1], run.not_run)

    def test_definitions(self):
        d = compare.definitions("a = 1 -- b = 2\ng(x) = x\n  where c = 3\ns[0] = 1\ns[t: 1..3] = s[t-1]"
                                "\nf = @ ||a - ?w||\nz = w + 1\nf via newton\n")
        self.assertEqual(list(d), ["a", "g", "s", "f", "z"])
        self.assertTrue(d["g"].function)
        case = Case("p", "a = 1\nf = @ ||a - ?w||\nz = w + 1\n")
        self.assertEqual(compare.reaches(case, "z"), {"z", "f", "a"})

    def test_tolerances_come_from_the_compilers_specs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "sel2metal" / "owl").mkdir(parents=True)
            (root / "sel2metal" / "owl" / "constraints.md").write_text(
                "| backend | tolerance |\n|---|---|\n| `metal-df64`, `cuda-df64` | `3e-9`; `1e-8` for x |\n"
                "| `metal-f32` | `2e-4`; `5e-4` for coupled recurrences |\n"
                "| `webgpu-f32` | `2e-5` elementwise, `5e-5` reductions |\n")
            t = compare.Tolerances(root)
            plain, pair = Case("p", "y = sin(1)\n"), Case(
                "p", "y = a\n  where a[t: 0..3] = b[t-1]\n        b[t: 0..3] = a[t-1]\n")
            total = Case("p", "y = +[i] c[i]\n")
            self.assertEqual(t.value("metal-df64", plain, "y"), 3e-9)
            self.assertEqual(t.value("metal-f32", plain, "y"), 2e-4)
            self.assertEqual(t.value("metal-f32", pair, "y"), 5e-4)
            self.assertEqual(t.value("webgpu-f32", plain, "y"), 2e-5)
            self.assertEqual(t.value("webgpu-f32", total, "y"), 5e-5)
            self.assertEqual(t.value("cpu-wasm-f64", plain, "y"), 1e-10)
            self.assertEqual(t.objective("metal-f32", plain, "y"), 2e-4)
            self.assertEqual(t.objective("metal-df64", plain, "y"), 1e-7)
            with self.assertRaises(Usage):
                t.value("cuda-tc", plain, "y")

    def test_a_random_program_is_the_same_each_time_and_shrinks(self):
        for i in range(8):
            self.assertEqual(compare.random_case(3, i).source, compare.random_case(3, i).source)
        case = compare.random_case(3, 0)
        less = compare.shrink(case, lambda c: "d[i]" in c.source)
        self.assertIn("d[i]", less.source)
        self.assertLess(len(less.source), len(case.source) / 2)

    def test_exit_status(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(compare.main([]), 2)
            self.assertEqual(compare.main(["no-such.sel"]), 2)
            self.assertEqual(compare.main(["--random", "0"]), 2)
            self.assertEqual(compare.main(["--random", "1", "--require", "vax"]), 2)


# --- the real compilers -------------------------------------------------------

HOME = pathlib.Path(os.environ.get("COMPILERS", compare.REPO.parent)).resolve()
REAL = compare.Sel2Metal(HOME, "cpu").program
PRESENT = (HOME / "sel" / "src").is_dir() and REAL.exists() and (HOME / "sel2rtl" / "src").is_dir()

PROGRAM = """\
c = [1.123456789012345, 2.5]
v[i: 0..1] = sin(c[i])
h(x) = +[i: 0..1] sin(x[i]) * x[i]
g = '[x] h(x)
    where x = c
r = p[6]
    where p[t: 0..6] = 0.5 * p[t-1] + 0.3 * sin(p[t-1])
          p[0] = 1
f = @[x: [2]] (+[i: 0..1] (x[i] - c[i])^2) + 0.2 * sin(x[0])
y = 2 f
"""

# Stands where the sel2metal command does, and changes the program for one backend or all.
FAULTY = """#!{python}
import os, pathlib, sys
a, on = sys.argv[1:], {on!r}
if a[a.index("--backend") + 1] in on or not on:
    p = pathlib.Path(a[1]); p.write_text(p.read_text().replace("sin(", "tanh("))
os.execv({real!r}, [{real!r}, *a])
"""


@unittest.skipUnless(PRESENT or "COMPILERS" in os.environ, f"no built compilers in {HOME}")
class RealCompilers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.command = compare.Command(HOME)

    def lines(self, command, source=PROGRAM, **more):
        r = command.report(Case("planted.sel", source, **more))
        ran = {t: f for t, f in r.lines.items() if f.status not in (NOT_RUN, REFUSED)}
        return r, ran

    def planted(self, *backends):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = pathlib.Path(tmp.name)
        for d in ("sel", "sel2rtl"):
            (root / d).symlink_to(HOME / d)
        (root / "sel2metal" / "build").mkdir(parents=True)
        (root / "sel2metal" / "owl").symlink_to(HOME / "sel2metal" / "owl")
        fake = root / "sel2metal" / "build" / "sel2metal"
        fake.write_text(FAULTY.format(python=sys.executable, on=backends,
                                      real=str(REAL)))
        fake.chmod(0o755)
        return compare.Command(root)

    def test_correct_builds_agree(self):
        r, ran = self.lines(self.command)
        self.assertEqual({t: f.status for t, f in ran.items()}, {t: SAME for t in ran}, r.lines)
        self.assertLessEqual({"sel", "cpu", "sel compile"}, set(ran))
        self.assertEqual(r.why, [])

    def test_a_fault_in_one_emitter_turns_that_target_alone(self):
        real = compare.SelCompile.emit
        compare.SelCompile.emit = lambda s, c: real(s, c).replace("jnp.sin(", "jnp.tanh(")
        self.addCleanup(setattr, compare.SelCompile, "emit", real)
        r, ran = self.lines(self.command)
        self.assertEqual([t for t, f in ran.items() if f.status == DIFFERENT], ["sel compile"])
        alone = ["no other target answered"] if len(ran) == 3 else []   # a cpu-only build
        self.assertEqual(r.why, ["sel compile is different", *alone])

    def test_a_fault_in_one_backend_turns_that_target_alone(self):
        r, ran = self.lines(self.planted("metal-df64"))
        if "metal-df64" not in ran:
            self.skipTest(r.lines["metal-df64"].detail)
        self.assertEqual([t for t, f in ran.items() if f.status == DIFFERENT], ["metal-df64"])

    def test_a_fault_in_shared_code_makes_the_references_disagree(self):
        r, ran = self.lines(self.planted())
        self.assertIn("the references disagree", r.why)
        self.assertNotIn(SAME, [f.status for f in r.lines.values()])

    def test_each_kind_of_answer_alone_shows_the_fault(self):
        faulty = self.planted()
        for name in ("v", "g", "r", "f"):
            r, _ = self.lines(faulty, only=[name])
            self.assertEqual(r.lines["cpu"].status, DIFFERENT, name)
            self.assertIn(name, r.lines["cpu"].detail)

    def test_a_random_program_that_disagrees_is_cut_down(self):
        faulty = self.planted()
        case = next(c for c in (compare.random_case(1, 4 * i) for i in range(40)) if "sin(" in c.source)
        r = faulty.report(case)
        self.assertEqual(r.lines["cpu"].status, DIFFERENT)
        self.assertLess(len(r.smaller.source), len(case.source))
        self.assertIn("sin(", r.smaller.source)

    def test_a_maximum_put_into_the_real_reference(self):
        # both references, asked to certify the top of a hill between two minima
        source = "f = @[x: R] (x^2 - 1)^2 + 0.3 x\n"
        for at, right in ((HIGH, True), (TOP, False)):
            case, points = Case("p", source), {"f": {"x": np.array(at)}}
            for ref in self.command.references:
                again, lower = ref.resolve(case, points, "f")
                sound = again.verdict and lower is None and abs(again.objective - objective(at)) < 1e-7
                self.assertEqual(sound, right, (ref.name, at, again, lower))

    def verilog(self, edit=None, bound=None):
        first = HOME / "sel2rtl" / "examples" / "first"
        side = json.loads((first / "lowpass.json").read_text())
        if bound:
            side["float_check"]["max_error"] = bound
        data = compare.load_data(first / "lowpass_data.json")
        case = Case("lowpass.sel", (first / "lowpass.sel").read_text(), data, sidecar=side)
        real = compare.Verilog.build

        def build(target, case, folder):
            stop = real(target, case, folder)
            if edit and not stop:
                v = folder / "lowpass.v"
                self.assertIn(edit[0], v.read_text())
                v.write_text(v.read_text().replace(*edit))
            return stop
        compare.Verilog.build = build
        self.addCleanup(setattr, compare.Verilog, "build", real)
        r = self.command.report(case)
        if r.lines["verilog"].status == NOT_RUN:
            self.skipTest(r.lines["verilog"].detail)
        return r

    def test_verilog(self):
        r = self.verilog()
        self.assertEqual((r.lines["verilog"].status, r.why), (SAME, []), r.lines)

    def test_verilog_that_is_not_the_compiled_program(self):
        r = self.verilog(edit=("p_2 + 32'sd2048", "p_2"))       # it no longer rounds
        self.assertEqual(r.why, ["verilog is different"])
        self.assertIn("bit for bit", r.lines["verilog"].detail)

    def test_verilog_outside_its_error_bound(self):
        r = self.verilog(bound=1e-5)
        self.assertEqual(r.why, ["verilog is different"])

    def test_verilog_with_no_sidecar_is_refused(self):
        r, _ = self.lines(self.command, "y = 1 + 1\n")
        self.assertEqual(r.lines["verilog"].status, REFUSED)
        self.assertIn("no sidecar", r.lines["verilog"].detail)


if __name__ == "__main__":
    unittest.main()
