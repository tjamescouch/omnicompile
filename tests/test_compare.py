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
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))
import compare
from compare import (DIFFERENT, NO_ANSWER, NOT_RUN, OTHER, REFUSED, SAME, UNCHECKED, Case, Crash,
                     Refusal, Run, Solve, Usage, Value)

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


class Command(compare.Command):
    """compare.Command over stand-ins."""

    def __init__(self, references, targets):
        self.references, self.targets, self.tolerances = references, targets, Limits()
        self.known, self.required = [], set()

    def knows(self, known):
        self.known = known
        return self


def objects(program):
    """What a compiler leaves beside a program: an object, and what it was made from."""
    source = program.parent.parent / "src" / "lower.cpp"
    source.parent.mkdir(exist_ok=True)
    source.write_text("")
    os.utime(source, (1e9, 1e9))
    (program.parent / "lower.o").write_text("")
    (program.parent / "lower.d").write_text("build/lower.o: src/lower.cpp\n")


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
        self.assertIn("v[1] = 2.0000000099999999, reference 2, tolerance 1e-10", d)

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

    def test_a_wrong_shape_of_the_same_size_is_different(self):
        flat = np.array([1.0, 2.0, 3.0])
        refs = lambda v: [Build("sel", v=Value(v)), Build("cpu", v=Value(v))]
        for got, want in ((flat.reshape(3, 1), flat), (flat.reshape(1, 3), flat),
                          (flat, flat.reshape(3, 1)), (np.ones(1), np.array(1.0))):
            line = ask(Build("metal-df64", v=Value(got)), refs=refs(want))[0]["metal-df64"]
            self.assertEqual(line.status, DIFFERENT, (got.shape, want.shape))
            self.assertIn(f"v has shape {got.shape}, the reference {want.shape}", line.detail)

    def test_a_complex_value_is_compared_in_both_parts(self):
        v = np.array([1.0, 2.0])
        for got, want, status in (
                (v + 1.732j, v, DIFFERENT), (v, v + 1.732j, DIFFERENT),
                (v + [0, 1e-300j], v, DIFFERENT), (v, v + [0, 1e-300j], DIFFERENT),
                (v + 0j, v, SAME), (v, v + 0j, SAME),
                (v + 1j, v + 1j, SAME), (v + (1 + 1e-11) * 1j, v + 1j, SAME),
                (v + 1j, v + 2j, DIFFERENT), (v + 1j, v - 1j, DIFFERENT), (v + 1j, v + 1 + 1j, DIFFERENT),
                (v + complex(0, np.nan), v, DIFFERENT), (v + [0, 1j], v + [1j, 1j], DIFFERENT)):
            refs = [Build(n, v=Value(want)) for n in ("sel", "cpu")]
            lines, why, _ = ask(Build("metal-df64", v=Value(got)), refs=refs)
            self.assertEqual((lines["metal-df64"].status, bool(why)), (status, status != SAME), (got, want))
        self.assertIn("v[1] = 2+1i, reference 2,", self.one(DIFFERENT, v=Value(v + [0, 1j])))
        self.assertIn("v[1] = 2, reference 2+1i,", ask(Build("metal-df64"), refs=[
            Build(n, v=Value(v + [0, 1j])) for n in ("sel", "cpu")])[0]["metal-df64"].detail)
        # and between the references
        lines, why, _ = ask(Build("metal-df64"), refs=[Build("sel", v=Value(v + 1j)), Build("cpu")])
        self.assertIn("the references disagree", why)
        self.assertNotIn(SAME, [line.status for line in lines.values()])

    def test_a_complex_solve_is_not_a_real_one(self):
        low = objective(LOW)
        at = lambda x, o=low: Solve(True, {"x": compare.numeric(x)}, compare.numeric(o).item())
        for x in (LOW + 1j, LOW + 1e-300j):
            self.one(DIFFERENT, "x that is complex, where the reference's is real", f=at(x))
        self.one(DIFFERENT, "in the reference at its solution", f=at(LOW, low + 1j))
        self.one(SAME, f=at(LOW + 0j, low + 0j))
        # references that give a complex solve, and keep only the real part of a point put into them
        class Dropping(Build):
            def place(self, case, points):
                return super().place(case, {n: {k: v.real for k, v in p.items()}
                                            for n, p in points.items()})
        for target in (Build("metal-df64"), Dropping("metal-df64", f=at(LOW + 1e-12j))):
            refs = [Dropping(n, f=at(LOW + 1e-12j)) for n in ("sel", "cpu")]
            lines, why, _ = ask(target, refs=refs)
            self.assertNotIn(SAME, [line.status for line in lines.values()])
            self.assertTrue(why)
        # a reference that kept only the real part of a point judged another point
        for held, given, right in ((LOW, LOW + 1e-12j, False), (LOW + 1j, LOW + 1j, True),
                                   (LOW + 1j, LOW + 2j, False), (LOW, LOW, True)):
            self.assertEqual(compare.moved(at(held), {"x": np.array(given)}), not right, (held, given))

    def test_a_verdict_differs_however_close_the_numbers(self):
        self.one(DIFFERENT, "reports no answer", f=solved(LOW, verdict=False))

    def test_a_certificate_the_references_reject(self):
        refs = [Build(n, f=solved(LOW, verdict=False)) for n in ("sel", "cpu")]
        lines, why, _ = ask(Build("metal-df64"), refs=refs)
        self.assertEqual(lines["metal-df64"].status, DIFFERENT)
        self.assertIn("the reference reports no answer", lines["metal-df64"].detail)
        self.assertTrue(why)

    def test_a_solve_none_could_do_is_named_and_so_is_what_rests_on_it(self):
        none = lambda n, x: Build(n, f=solved(x, verdict=False), y=Value(np.array(2 * x)))
        lines, why, _ = ask(none("metal-df64", 3.0), refs=[none("sel", 1.0), none("cpu", 2.0)])
        for line in lines.values():             # v was compared, and y was not
            self.assertEqual(line.status, UNCHECKED)
            self.assertIn("1 answer the same, tolerance", line.detail)
            self.assertIn("no answer: f", line.detail)
            self.assertIn("not compared: y (rests on f)", line.detail)
        self.assertEqual(why, ["y: not compared: rests on f"])
        known = [("prog.sel", "all", "y: not compared: rests on f", "f has no minimum")]
        self.assertEqual(ask(none("metal-df64", 3.0), refs=[none("sel", 1.0), none("cpu", 2.0)],
                             known=known)[1], [])

    def test_a_solve_none_could_do_is_not_called_the_same(self):
        none = lambda n: Build(n, f=solved(1.0, verdict=False))
        lines, why, _ = ask(none("metal-df64"), refs=[none("sel"), none("cpu")],
                            source=SOURCE.replace("y = 2 f\n", ""))
        self.assertEqual({f.status for f in lines.values()}, {NO_ANSWER})
        self.assertEqual(why, [])               # its verdict was compared, and v

    def test_an_answer_no_rule_looked_at_is_unchecked(self):
        # a comparison that says `same` and marks nothing, whatever the reason
        for what in ("compare_values", "Comparison.solve"):
            holder, name = (compare.Comparison, "solve") if "." in what else (compare, what)
            blind = (lambda *a, **k: compare.Finding(SAME)) if name == "solve" else (lambda *a, **k: None)
            with mock.patch.object(holder, name, blind):
                lines, why, _ = ask(Build("metal-df64"))
            self.assertEqual({f.status for f in lines.values()}, {UNCHECKED}, what)
            self.assertTrue(any("never looked at" in w for w in why), why)
        with mock.patch.object(compare.Comparison, "one", lambda *a: None):
            lines, why, _ = ask(Build("metal-df64"))
        self.assertEqual(lines["metal-df64"].status, UNCHECKED)
        self.assertTrue(why)

    def test_a_definition_nothing_reads_is_told(self):
        for source, why in ((SOURCE + "h(z) = z^9\n", ["h: not compared: it is a function, and "
                                                       "nothing that has an answer uses it"]),
                            (SOURCE + "h(z) = z^9\n" + "y = 2 f + 0 * h(1)\n", [])):
            self.assertEqual(ask(Build("metal-df64"), source=source)[1], why)

    def test_what_only_one_reference_answers_needs_a_target_that_agrees(self):
        cpu = Build("cpu", v=Refusal("no lists"))
        known = [("prog.sel", "cpu", "no lists", "cpu lacks them")]
        lines, why, _ = ask(Build("metal-df64"), refs=[Build("sel"), cpu], known=known)
        self.assertEqual((lines["sel"].status, why), (SAME, []))
        lines, why, _ = ask(Build("metal-df64", v=Refusal("no lists")), refs=[Build("sel"), cpu],
                            known=known)
        self.assertEqual(lines["sel"].status, UNCHECKED)
        self.assertEqual(why, ["v: not compared: only sel answers it", "no other target answered"])

    def test_a_case_in_which_nothing_was_answered_fails(self):
        source = SOURCE.replace("v = [1, 2]\n", "")
        none = lambda n: Build(n, f=solved(1.0, verdict=False))
        some = lambda **k: ask(none("metal-df64"), refs=[none("sel"), none("cpu")], source=source, **k)
        lines, why, c = some()
        self.assertEqual({f.status for f in lines.values()}, {UNCHECKED})
        self.assertEqual(why, ["y: not compared: rests on f", "nothing was answered"])
        self.assertFalse(c.answered())
        known = [("prog.sel", "all", w, "it has no minimum") for w in why]
        _, why, c = some(known=known)
        self.assertEqual((why, c.used), ([], set(known)))

    def test_a_certified_solve_must_give_its_whole_solution(self):
        low = objective(LOW)
        for point in ({}, None, {"zz": np.array(LOW)}, {"x": np.array(np.nan)}, {"x": np.zeros(0)},
                      {"x": np.array([LOW, LOW])}):
            self.one(DIFFERENT, "solution", f=Solve(True, point, low))
        d = self.one(DIFFERENT, "solution", f=Solve(True, {}, low), y=Value(np.array(99.0)))
        self.assertIn("not compared: y (rests on f)", d)

    def test_a_same_line_shows_its_tolerance(self):
        self.assertIn("3 answers, tolerance 1e-10, 1e-07 for f", self.one(SAME))
        lines, _, _ = ask(Build("metal-f32"))
        for name, limit in (("sel", "1e-10"), ("cpu", "1e-10"), ("metal-f32", "0.0002")):
            self.assertEqual(lines[name].status, SAME)
            self.assertIn(f"tolerance {limit}", lines[name].detail)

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

    def test_a_constraint_is_checked_at_the_solution_and_not_beside_it(self):
        # the first reference moves the point back before it looks, and the
        # target says of itself that it meets the constraint
        class Moving(Build):
            def place(self, case, points):
                run = super().place(case, points)
                if "f" in points and float(points["f"]["x"]) != self.at:
                    run.answers["f"].point = {"x": np.array(self.at)}
                return run

        class Far(Build):
            def place(self, case, points):
                run = super().place(case, points)
                if "f" in points and float(points["f"]["x"]) != self.at:
                    run.answers["f"].violation = 1e-5
                return run
        off = Build("metal-df64", at=LOW + 1e-8)
        lines, why, _ = ask(off, refs=[Moving("sel"), Far("cpu")])
        self.assertEqual(lines["metal-df64"].status, DIFFERENT)
        self.assertIn("constraint is missed by 1e-05", lines["metal-df64"].detail)
        lines, why, _ = ask(off, refs=[Moving("sel"), Moving("cpu")])
        self.assertEqual(lines["metal-df64"].status, UNCHECKED)     # none held it still
        self.assertIn("never looked at: constraints at its solution", why[0])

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
        lines, why, _ = ask(Build("cuda-f64", **no), Build("metal-f32", f=Refusal("no @ here"),
                                                           y=Refusal("no @ here")))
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

    def test_a_required_target_must_not_refuse(self):
        no = Build("metal-f32", v=Refusal("no lists here"))
        self.assertEqual(ask(no, Build("metal-df64"))[1], [])
        why = ask(no, Build("metal-df64"), require=["metal-f32"])[1]
        self.assertEqual(why, ["metal-f32 is required and refused: v: no lists here"])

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
        known = [("prog.sel", "cpu", "no such builtin", "cpu lacks it")]
        self.assertEqual(ask(Build("metal-df64"), refs=[Build("sel"), cpu], known=known)[1], [])
        other = [("prog.sel", "cpu", "another reason", "cpu lacks it")]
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
        known = [("prog.sel", "metal-f32", "v[1]", "a planted fault")]
        bad = Build("metal-f32", v=Value(np.array([1.0, 3.0])))
        _, why, c = ask(bad, Build("metal-df64"), known=known)
        self.assertEqual((why, c.used), ([], set(known)))
        _, why, c = ask(Build("metal-f32"), Build("metal-df64"), known=known)
        self.assertEqual(c.used, set())             # so `main` fails it as gone
        _, why, _ = ask(Build("metal-f32", v=Value(np.array([4.0, 2.0]))), known=known)
        self.assertTrue(why)                        # another fault is not the listed one

    def test_a_listed_difference_hides_no_other(self):
        row = lambda reason: ("prog.sel", "metal-f32", reason, "a planted fault")
        bad = Build("metal-f32", v=Value(np.array([1.0, 3.0])), f=solved(LOW, report=9.0),
                    y=Value(np.array(1e6)))
        go = lambda *known: ask(bad, Build("metal-df64"), known=list(known))
        lines, why, _ = go(row("v[1]"))
        self.assertEqual(len(lines["metal-f32"].parts), 3)
        self.assertIn("not listed: f: objective 9", why[0])
        self.assertTrue(go(row("v[1]"), row("f: objective"))[1])
        self.assertEqual(go(row("v[1]"), row("f: objective"), row("y = 1000000"))[1], [])
        self.assertTrue(any("fits 3 differences" in w for w in go(row("tolerance"))[1]))

    def test_a_listed_element_hides_no_other_element(self):
        row = lambda reason: ("prog.sel", "metal-f32", reason, "a planted fault")
        bad = Build("metal-f32", v=Value(np.array([4.0, 3.0])))
        go = lambda reason: ask(bad, Build("metal-df64"), known=[row(reason)])[1]
        self.assertTrue(go("v[0]"))
        self.assertEqual(go("v: 2 of 2 elements differ"), [])

    def test_a_listed_verdict_bounds_its_objective(self):
        row = lambda reason: ("prog.sel", "metal-f32", reason, "float32 stops short")
        rest = row("y: not compared: rests on f")
        def go(objective, reason):
            bad = Build("metal-f32", f=solved(LOW, verdict=False, report=objective))
            return ask(bad, Build("metal-df64"), known=[row(reason), rest])[1]
        near = f"f: it reports no answer, objective {objective(LOW):.4f} within 1e-3"
        self.assertEqual(go(objective(LOW), near), [])
        for wrong in (-1e9, objective(LOW) + 0.1, float("nan")):
            self.assertTrue(go(wrong, near), wrong)
        self.assertTrue(go(-1e9, "f: it reports no answer"))
        self.assertTrue(go(-1e9, "f: it reports no answer, objective -1"))

    def test_a_listed_crash_gives_its_message(self):
        bad = Build("metal-f32", v=Crash("crashed: TypeError: 'dict' object is not callable"))
        go = lambda reason: ask(bad, Build("metal-df64"),
                                known=[("prog.sel", "metal-f32", reason, "a planted fault")])[1]
        self.assertTrue(go("v: crashed: TypeError"))
        self.assertTrue(go("v: crashed: TypeError: 'float' object is not callable"))
        self.assertEqual(go("v: crashed: TypeError: 'dict' object is not callable"), [])

    def test_a_listed_disagreement_of_the_references_judges_nothing(self):
        cpu = Build("cpu", v=Value(np.array([1.0, 2.5])))
        known = [("prog.sel", "cpu", "v[1]", "a planted fault")]
        _, why, _ = ask(Build("metal-df64"), refs=[Build("sel"), cpu], known=known)
        self.assertEqual(why, ["no other target answered"])

    def test_verilog(self):
        class Chip(Build):
            def run(self, case):
                return Run({"v": Value(self.planted["out"])}, where="Icarus",
                           steps=self.planted.get("steps", {"Icarus": [2, 2]}))
        go = lambda out, bound=1e-3: ask(Chip("verilog", out=np.array(out)), sidecar={
            "float_check": {"max_error": bound}})[0]["verilog"]
        self.assertEqual(go([1.0, 2.0005]).status, SAME)
        self.assertIn("tolerance 0.001 absolute", go([1.0, 2.0005]).detail)
        self.assertIn("not compared: f (not in the Verilog)", go([1.0, 2.0005]).detail)
        self.assertEqual(go([1.0, 2.002]).status, DIFFERENT)    # a bound ten times looser takes it
        for out in ([], [1.0], [1.0, 2.0, 3.0]):
            self.assertEqual(go(out).status, DIFFERENT, out)
            self.assertIn("shape", go(out).detail)
        # sel2rtl clocks on for as long as it is fed: those steps, and only those, are left out
        for due, status in ((3, SAME), (2, DIFFERENT)):
            class Longer(Build):
                def run(self, case):
                    return Run({"v": Value(np.array([1.0, 2.0, 3.0]), due=due)}, where="Icarus",
                               steps={"Icarus": [due, due]})
            lines, _, c = ask(Longer("verilog"), sidecar={"float_check": {"max_error": 1e-3}})
            self.assertEqual(lines["verilog"].status, status)
            self.assertEqual(bool(c.notes), status == SAME)
        # no simulator told, or one of them short
        for steps in ({}, {"Icarus": [2, 2], "Verilator": [2, 1]}, {"Icarus": [2, 0]}):
            line = ask(Chip("verilog", out=np.array([1.0, 2.0]), steps=steps),
                       sidecar={"float_check": {"max_error": 1e-3}})[0]["verilog"]
            self.assertEqual(line.status, UNCHECKED, steps)
            self.assertIn("steps in", line.detail)
        for bound in (float("inf"), float("nan"), 0.0, -1.0, "wide", None):
            with self.assertRaises(Usage):
                go([1.0, 2.0], bound)


class Reading(unittest.TestCase):
    def test_a_wider_tolerance_needs_a_reason_and_is_printed(self):
        far = Build("metal-df64", v=Value(np.array([1.0, 2.001])))
        said = "-- compare: tolerance v 1e-3 because v is chaotic\n" + SOURCE
        lines, why, c = ask(far, source=said)
        self.assertEqual((lines["metal-df64"].status, why), (SAME, []))
        self.assertEqual(c.notes, ["the program states tolerance 0.001 for v: v is chaotic"])
        for bad in ("tolerance v 1e-3", "unique nothing", "tolerance v wide because x", "uniqe f",
                    *(f"tolerance v {x} because x" for x in ("inf", "nan", "0", "-1e-3"))):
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
                objects(program)
                run = compare.Sel2Metal(pathlib.Path(tmp), "metal-f32").run(Case("p", "y = 1\n"))
            if "range" in said:
                self.assertIsInstance(run.answers["y"], Crash)
            else:
                self.assertIn(said.split(": ", 1)[1], run.not_run)

    def test_only_the_start_up_check_can_say_the_hardware_is_missing(self):
        # the probe passes; the program then fails with the same words
        for code in (1, 134):
            target = self.fake(f"""case "$(cat $2)" in 'y = 1 + 1') echo 'y = 2'; exit 0;; esac
echo 'error: assertion failed: no Metal device memory left' >&2; exit {code}""")
            run = target.run(Case("p", "y = 1\n"))
            self.assertIsNone(run.not_run)
            self.assertIsInstance(run.answers["y"], Crash)

    def fake(self, script, backend="metal-f32", **more):
        """A sel2metal command that is this shell script."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        program = pathlib.Path(tmp.name) / "sel2metal" / "build" / "sel2metal"
        program.parent.mkdir(parents=True)
        program.write_text("#!/bin/sh\n" + script + "\n")
        program.chmod(0o755)
        objects(program)
        return compare.Sel2Metal(pathlib.Path(tmp.name), backend, **more)

    def alone(self, then):
        """A sel2metal that answers v and y when it is asked for one of them,
        and does `then` when it is asked for both."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        np.savez(pathlib.Path(tmp.name) / "a.npz", v=2.0, y=2.0)
        target = self.fake(f"""[ "$4" = --backend ] && {{ cp "{tmp.name}/a.npz" "$9"
  echo "$3 = 2"; echo "  witness: {{backend: metal-f32, status: evaluated}}"; exit 0; }}
case "$(cat "$2")" in 'y = 1 + 1') exit 0;; esac
{then}""")
        case = Case("p", "v = 2\ny = 2\n")
        self.assertIsInstance(target.ask(case, ["v"]).answers["v"], Value)
        with mock.patch.object(compare, "SECONDS", 2):
            return target.run(case).answers

    def test_a_crash_on_the_whole_program_is_every_names(self):
        for then, words in (("kill -SEGV $$", "crashed"), ("exit 134", "crashed"),
                            ("exec sleep 30", "gave no answer in 2 s")):
            for n, a in self.alone(then).items():
                self.assertIsInstance(a, Crash, (then, n))
                self.assertIn(words, a.reason)

    def test_a_refusal_of_the_whole_program_is_never_forgotten(self):
        for a in self.alone("echo 'refused: too many answers' >&2; exit 2").values():
            self.assertIsInstance(a, Refusal)
            self.assertIn("too many answers", a.reason)

    def test_no_reader_drops_an_imaginary_part(self):
        z, real = np.array([1 + 2j, 3]), np.array([1 + 0j, 3])
        info = {"converged": True, "objective": 1 + 2j}
        made = types.SimpleNamespace(v=z, f_solve=lambda: ({"x": z}, info))
        witness = types.SimpleNamespace(values={"x": z}, converged=True, objective=1 + 2j, violation=3 + 4j)
        out = "v = 1\nf (argmin): x = 1\n  witness: {status: stationary, objective: 1}\n"
        printed = self.fake("exit 0").parse(["v", "f"], out, {"v": z, "f.x": z}).answers
        for value in (compare.Sel.number(z), compare.SelCompile.answer(made, "v"), printed["v"]):
            np.testing.assert_array_equal(value.value, z)
        for solve in (compare.Sel.solved(witness), compare.SelCompile.answer(made, "f"), printed["f"]):
            np.testing.assert_array_equal(solve.point["x"], z)
        self.assertEqual(compare.Sel.solved(witness).objective, 1 + 2j)
        self.assertEqual(compare.SelCompile.answer(made, "f").objective, 1 + 2j)
        self.assertEqual(compare.Sel.solved(witness).violation, 5)      # never less than either part
        self.assertEqual(compare.Sel.number(real).value.dtype, float)   # exactly zero, so it is real
        kept = compare.Sel.number(np.array(9007199254740993, dtype=np.int64))
        self.assertEqual(kept.value.dtype.kind, "i")
        self.assertEqual(int(kept.value), 9007199254740993)
        with self.assertRaises(ValueError):
            compare.ordered(z)

    def test_an_integer_past_2_53_is_not_the_rounded_float(self):
        exact, rounded = 9007199254740993, 9007199254740992.0
        self.assertIsNotNone(compare.compare_values("y", np.array(rounded), np.array(exact), 1e-10))
        self.assertIsNone(compare.compare_values("y", np.array(exact), np.array(exact), 1e-10))
        self.assertFalse(compare.close(rounded, exact, 1e-10))
        self.assertIn("9007199254740993", compare.show(exact))
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "in.json"
            path.write_text('{"n": 9007199254740993}')
            self.assertEqual(int(compare.load_data(path)["n"]), 9007199254740993)

    def test_a_complex_objective_is_read_and_a_garbled_one_is_a_crash(self):
        printed = self.fake("exit 0").parse(
            ["f"], "f (argmin): x = 1\n  witness: {status: stationary, objective: 1+2i}\n",
            {"f.x": np.array(1.0)}).answers
        self.assertEqual(printed["f"].objective, 1 + 2j)
        garbled = self.fake("exit 0").parse(
            ["f"], "f (argmin): x = 1\n  witness: {status: stationary, objective: wide}\n",
            {"f.x": np.array(1.0)}).answers
        self.assertIsInstance(garbled["f"], Crash)

    def test_no_chip_output_drops_an_imaginary_part(self):
        # a register of two elements, one of them complex, is put together from two arrays
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        chip = compare.Verilog(pathlib.Path(tmp.name))
        chip.root.mkdir()
        chip.folder, chip.stop, chip.solved = pathlib.Path(tmp.name), None, None
        meta = {"steps": 2, "aligned_with_sel": True, "includes_initial": False}
        np.savez(chip.folder / "c_traces.npz", r__0=np.array([1.0, 2.0]), r__1=np.array([3.0, 4 + 5j]),
                 _meta=json.dumps(meta))
        case = Case("p", "y = 1\n", sidecar={"name": "c", "float_check": {"max_error": 1, "register": "r"}})
        with mock.patch.object(chip, "simulate", lambda *a: ({"Icarus": [2, 2]}, [], None)):
            got = chip.run(case).answers["verilog_answer"].value
        np.testing.assert_array_equal(got, [[1, 3], [2, 4 + 5j]])

    def judged(self, target, source=SOURCE):
        return ask(target, Build("cpu-wasm-f64"), source=source)[0][target.name]

    def test_exit_0_with_no_answer_is_a_crash(self):
        for script in ("exit 0", "echo 'f (argmin):'"):
            line = self.judged(self.fake(script))
            self.assertEqual(line.status, DIFFERENT)
            self.assertIn("printed no ", line.detail)

    def test_a_run_that_does_not_end_is_different(self):
        self.addCleanup(setattr, compare, "SECONDS", compare.SECONDS)
        compare.SECONDS = 0.5
        line = self.judged(self.fake("exec sleep 30"))
        self.assertEqual(line.status, DIFFERENT)
        self.assertIn("gave no answer in 0.5 s", line.detail)

    def test_the_backend_that_ran_is_the_one_asked_for(self):
        says = lambda what: "printf 'y = 2\\n  witness: {%s status: evaluated}\\n'" % what
        program = Case("p", "y = 1 + 1\n")
        for backend, said, right in (
                ("metal-f32", "metal-f32 (Apple M3)", True), ("metal-f32", "cpu-accelerate-f64", False),
                ("metal-f32", "metal-df64 (Apple M3)", False), ("cpu", "cpu-openblas-f64", True),
                ("cpu", "cpu-wasm-f64", False), ("cpu", "metal-f32", False)):
            run = self.fake(says(f"backend: {said},"), backend).parse(
                ["y"], f"y = 2\n  witness: {{backend: {said}, status: evaluated}}\n",
                {"y": np.array(2.0)})
            self.assertEqual(run.where, said)
            self.assertIsInstance(run.answers["y"], Value if right else Crash, (backend, said))
            if not right:
                self.assertIn(f"asked for {backend}", run.answers["y"].reason)
        run = self.fake("exit 0").parse(["y"], "y = 2\n", {"y": np.array(2.0)})
        self.assertIsInstance(run.answers["y"], Value)
        self.assertIn("assumed", run.where)

    def test_a_build_older_than_its_sources_does_not_run(self):
        for allow in (False, True):
            target = self.fake("exit 0")
            folder = target.program.parent.parent
            for name, age in (("lower.cpp", 10), ("unused.cpp", 10), ("lower.hpp", -10)):
                (folder / "src" / name).write_text("")
                at = target.program.stat().st_mtime - age
                os.utime(folder / "src" / name, (at, at))
            root, d = folder.parent, target.program.parent / "lower.d"
            d.with_suffix(".o").write_text("")
            d.write_text("build/lower.o: /usr/include/x.h \\\n src/lower.cpp\n")
            self.assertEqual(compare.stale_builds(root), [])        # lower.hpp is not part of it
            d.write_text("build/lower.o: src/lower.cpp src/lower.hpp\nsrc/lower.hpp:\n")
            self.assertIn("older than src/lower.hpp", compare.stale_builds(root)[0])
            target = compare.Sel2Metal(root, "cpu", allow_stale=allow)
            lines, why, _ = ask(Build("metal-df64"), refs=[Build("sel"), target])
            if allow:
                self.assertEqual(lines["cpu"].status, DIFFERENT)    # it ran, and printed nothing
                self.assertIn("a stale build", target.run(Case("p", "y = 1\n")).where)
            else:
                self.assertEqual(lines["cpu"].status, NOT_RUN)
                self.assertTrue(any("older than src/lower.hpp" in w and "--allow-stale" in w
                                    for w in why), why)
            d.unlink()                                  # with no record, every source counts
            self.assertIn("older than", compare.stale_builds(root)[0])

    def test_a_build_without_its_objects_is_of_unknown_age(self):
        for gone in (["o"], ["o", "d"]):
            target = self.fake("exit 0")
            root = target.program.parent.parent.parent
            self.assertEqual(compare.stale_builds(root), [])
            for end in gone:
                target.program.with_name(f"lower.{end}").unlink()
            self.assertIn("unknown", compare.stale_builds(root)[0])
            target = compare.Sel2Metal(root, "metal-f32")
            lines, why, _ = ask(target, Build("metal-df64"))
            self.assertEqual(lines["metal-f32"].status, NOT_RUN)
            self.assertTrue(any("unknown" in w for w in why), why)

    def test_a_stale_target_fails_and_cannot_be_listed(self):
        t = Build("metal-f32", not_run="build/sel2metal is older than src/a.cpp")
        t.stale = "build/sel2metal is older than src/a.cpp"
        known = [("prog.sel", "metal-f32", "older", "x")]
        self.assertEqual(ask(t, Build("metal-df64"), known=known)[1], [t.stale])

    def test_each_checkout_is_named_with_its_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp) / "sel"
            repo.mkdir()
            git = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c",
                                             "user.email=t@example.com", *a], check=True,
                                            capture_output=True, text=True).stdout.strip()
            git("init", "-q")
            (repo / "a").write_text("1")
            git("add", "a")
            git("commit", "-q", "-m", "one")
            head = git("rev-parse", "HEAD")
            self.assertEqual(compare.checkout(repo), f"sel {head[:12]}")
            (repo / "a").write_text("2")
            self.assertEqual(compare.checkout(repo), f"sel {head[:12]} with uncommitted changes")
            (repo / "sel2metal").mkdir()        # inside another repository, not one itself
            self.assertEqual(compare.checkout(repo / "sel2metal"), "sel2metal, commit unknown")

    def test_the_known_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = pathlib.Path(tmp) / "known"
            f.write_text("# c\n\na/b | all | nothing was answered | no root\n")
            self.assertEqual(compare.read_known(f), [("a/b", "all", "nothing was answered", "no root")])
            for bad in ("a | cpu | b", "a | vax | b | c", "a | cpu |  | c",
                        "a | cpu | f: it reports no answer | c",
                        "a | cpu | f: it reports no answer, objective 1 | c",
                        "a | cpu | f: it reports no answer, objective 1 within inf | c",
                        "a | cpu | f: crashed: TypeError | c"):
                f.write_text(bad + "\n")
                with self.assertRaises(Usage):
                    compare.read_known(f)
        self.assertTrue(compare.read_known(compare.REPO / "tools" / "known-conformance.txt"))

    def test_the_whole_report(self):
        # main, over stand-ins: what it prints last, and its exit status
        none = lambda n: Build(n, f=solved(1.0, verdict=False))
        listed = ("p.sel | all | nothing was answered | it has no minimum\n"
                  "p.sel | all | y: not compared: rests on f | it has no minimum\n")
        gone = "p.sel | metal-df64 | v[1] | a planted fault\n"
        off = "p.sel | cuda-f64 | v[1] | a planted fault\n"
        wide = "-- compare: tolerance v 1e-3 because v is chaotic\n"
        alone = SOURCE.replace("v = [1, 2]\n", "")
        for builds, source, known, code, last in (
                (Build, SOURCE, "", 0, "PASS"), (none, alone, "", 1, "FAIL"),
                (none, alone, listed, 0, "NO ANSWER, as listed"), (Build, SOURCE, gone, 1, "FAIL"),
                (Build, SOURCE, off, 0, "PASS"), (Build, wide + SOURCE, "", 0, "PASS")):
            made = Command([builds("sel"), builds("cpu")],
                           [builds("metal-df64"), Build("cuda-f64", not_run="no GPU")]
                           + [Build(t, not_run="not here") for t in compare.TARGETS
                              if t not in ("metal-df64", "cuda-f64")])
            with tempfile.TemporaryDirectory() as tmp:
                tmp = pathlib.Path(tmp)
                (tmp / "p.sel").write_text(source)
                (tmp / "known").write_text(known)
                (tmp / "suite.json").write_text(json.dumps({"cases": [
                    {"id": "p.sel", "source": source, "checks": []}] * 2}))
                for what in ([str(tmp / "p.sel")], ["--suite", str(tmp / "suite.json")]):
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out), mock.patch.object(
                            compare, "Command", lambda home, known, *_: made.knows(known)):
                        got = compare.main([*what, "--known", str(tmp / "known"),
                                            "--compilers", str(tmp)])
                    text = out.getvalue()
                    self.assertEqual((got, text.splitlines()[-1]), (code, last), text)
                    self.assertIn("commit unknown", text)
                    self.assertIn("share of max(1, |reference|), so a value much smaller", text)
                    if source.startswith("--"):
                        self.assertIn("states tolerance 0.001 for v: v is chaotic", text)
                    if known == off:
                        self.assertIn("listed, but not checked", text)
        # a line for a case that was not in this run is not "gone"
        made = Command([Build("sel"), Build("cpu")],
                       [Build("metal-df64")]
                       + [Build(t, not_run="not here") for t in compare.TARGETS
                          if t != "metal-df64"])
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            (tmp / "p.sel").write_text(SOURCE)
            (tmp / "known").write_text("other.sel | cpu | v[1] | another case\n")
            out = io.StringIO()
            with contextlib.redirect_stdout(out), mock.patch.object(
                    compare, "Command", lambda home, known, *_: made.knows(known)):
                got = compare.main([str(tmp / "p.sel"), "--known", str(tmp / "known"),
                                    "--compilers", str(tmp)])
            self.assertEqual(got, 0, out.getvalue())
            self.assertIn("listed, but not checked, as that case was not in this run", out.getvalue())
            self.assertNotIn("listed, but it is gone", out.getvalue())

    def test_a_listed_refusal_is_shown_among_many(self):
        k = ("p", "cpu", "no sort", "cpu has no sort")
        r = compare.Report("p", 0, {"cpu": compare.Line(REFUSED, "a: no sort")}, [], {}, [], {k}, True)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            r.print(brief=True)
        self.assertIn("a: no sort", out.getvalue())
        self.assertIn("listed: cpu | no sort | cpu has no sort", out.getvalue())

    def test_the_statements_of_a_program_read_as_text(self):
        case = Case("p", "a = 1 -- b = 2\ng(x) = x\n  where c = 3\ns[0] = 1\ns[t: 1..3] = s[t-1]"
                         "\nf = @ ||a - ?w||\nz = w + 1\nf via newton\n")
        self.assertEqual((list(case.defs), case.names), (["a", "g", "s", "f", "z"], ["a", "s", "f", "z"]))
        self.assertEqual(compare.reaches(case, "z"), {"z", "f", "a"})
        self.assertEqual(case.loose, [])
        # what it cannot read it says, whether or not that is an answer
        for lost in ("$theta = 1e60", "z[\n  i: 0..2] = 1e60 * i", "@[x: R] (x-3)^2"):
            _, why, _ = ask(Build("metal-df64"), source=SOURCE + lost + "\n")
            self.assertEqual(len(why), 1, lost)
            self.assertIn("not compared", why[0])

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
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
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
        objects(fake)
        return compare.Command(root)

    def test_every_statement_is_accounted_for(self):
        for source, name in (("$theta = 1.5\n", "theta"), ("z[\n  i: 0..2] = 1.5 * i\n", "z"),
                             ("Γ = 1.5\n", "Gamma"), ("Δx = 1.5\n", "Deltax")):
            r, _ = self.lines(self.command, source + "y = 2 + 1\n")
            self.assertEqual(r.why, [])
            for t in ("sel", "cpu", "sel compile"):
                self.assertIn("2 answers", r.lines[t].detail, source)
            case = Case("p", source + "y = 2 + 1\n")
            self.command.read(case)
            self.assertEqual(case.names, [name, "y"])
        r, _ = self.lines(self.command, "y = 2 + 1\n@[x: R] (x-3)^2\n")
        self.assertEqual(r.why, ["`@[x: R] (x - 3)^2`: not compared: it has no name to ask for"])

    def test_a_complex_answer_is_not_a_real_one(self):
        # sel gives 1+1.732i, and sel2metal, which has no complex numbers, 1
        for source in ("y = max(1, (-8)^(1/3))\n", "m = max(1, (-8)^(1/3)) + 0\n"):
            r, _ = self.lines(self.command, source)
            self.assertIn("the references disagree", r.why)
            self.assertIn("= 1, reference 1.0000000000000002+1.7320508075688772i", r.lines["cpu"].detail)
            self.assertNotIn(SAME, [f.status for f in r.lines.values()])

    def test_a_local_name_is_not_the_programs(self):
        source = "f = @[x: R] x^3 + x\nq(z) = f * z\n  where f = 3 * 4\ny = q(2)\nw = 2 f\n"
        case = Case("p", source)
        self.command.read(case)
        self.assertEqual(compare.reaches(case, "y"), {"y", "q"})
        self.assertEqual(compare.reaches(case, "w"), {"w", "f"})
        r, _ = self.lines(self.command, source)
        self.assertIn("1 answer the same", r.lines["cpu"].detail)
        self.assertEqual(r.why, ["w: not compared: rests on f"])

    def test_a_solve_inside_an_expression_is_said_to_be_compared_by_value(self):
        source = "h(p) = @[x: R] (x - p)^2\ny = h(2) + 1\nz = 1 + _[x: R] (x^2 + 1)\nf = @[x: R] x^2\n" \
                 "a = [3, 1]\nb = 1 + min[i] a[i]\n"
        r, _ = self.lines(self.command, source)
        self.assertEqual(r.why, [])
        self.assertEqual([n for n in r.notes if "by value only" in n and n.endswith("in h, z")], r.notes)
        self.assertEqual(len(r.notes), 1)

    def test_a_crash_on_the_joint_run(self):
        # sel2metal, but for a crash whenever it is asked for more than one name
        joint = """#!{python}
import os, signal, sys
a = sys.argv[1:]
if a[a.index("--backend") + 1] == "cpu" and a.index("--backend") > 3:
    os.kill(os.getpid(), signal.SIGSEGV)
os.execv({real!r}, [{real!r}, *a])
"""
        with mock.patch(f"{__name__}.FAULTY", joint):
            command = self.planted()
        r, _ = self.lines(command, "a = 1 + 1\nb = 2 + 1\n")
        self.assertEqual(r.lines["cpu"].status, DIFFERENT)
        self.assertIn("crashed", r.lines["cpu"].detail)
        self.assertIn("the references disagree", r.why)

    def test_a_reference_whose_solution_misses_a_constraint(self):
        # sel gives a point half a unit off the line, and says that it is on it;
        # sel2metal puts a start back on the line before it looks
        shifted = self.changed_sel("program.py", """
_run = Program.run
def _off(self, name, via=None, start=None):
    w = _run(self, name, via=via, start=start)
    if via is None:
        w.values = {k: v + 0.5 for k, v in w.values.items()}
    return w
Program.run = _off
""")
        source = "f = @[x: [2]] ((x[0] - 1)^2 + (x[1] - 2)^2) st x[0] + x[1] = 1\ny = 2 f\n"
        r, _ = self.lines(shifted, source)
        self.assertTrue(r.why)
        self.assertIn("a constraint is missed by 1 at its solution", r.lines["cpu"].detail)
        self.assertEqual(self.lines(self.command, source)[0].why, [])

    def changed_sel(self, file, more):
        """Every compiler as it is, but for these lines at the end of one of sel's files."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = pathlib.Path(tmp.name)
        for d in ("sel2metal", "sel2rtl"):
            (root / d).symlink_to(HOME / d)
        shutil.copytree(HOME / "sel" / "src", root / "sel" / "src",
                        ignore=shutil.ignore_patterns("__pycache__"))
        (root / "sel" / "owl").symlink_to(HOME / "sel" / "owl")
        with open(root / "sel" / "src" / "sel" / file, "a") as f:
            f.write(more)
        return compare.Command(root)

    def test_sel_and_its_modules_have_a_time_limit(self):
        # each stops in a loop that no Python signal handler could interrupt either
        hang = "while True: pass"
        self.addCleanup(setattr, compare, "SECONDS", compare.SECONDS)
        for file, at, name in (("compiler.py", "def compile_source(*a, **k):", "sel compile"),
                               ("program.py", "def _hang(*a, **k):", "sel")):
            more = f"\n{at}\n    {hang}\n" + ("Program.eval = _hang\n" if name == "sel" else "")
            command = self.changed_sel(file, more)
            command.references[0].apart.start()
            compare.SECONDS = 5
            r, _ = self.lines(command, "y = 1 + 1\n")
            compare.SECONDS = 300
            self.assertEqual(r.lines[name].status, DIFFERENT, name)
            self.assertIn("gave no answer in 5 s", r.lines[name].detail)
            self.assertTrue(r.why)

    def test_a_solve_no_target_can_do(self):
        r, _ = self.lines(self.command, "f = @[x: R] x\ny = 2 f\nr = exp(f)\n")
        self.assertEqual(r.why, ["y: not compared: rests on f", "r: not compared: rests on f",
                                 "nothing was answered"])
        for name in ("sel", "cpu", "sel compile"):
            self.assertEqual(r.lines[name].status, UNCHECKED)
            self.assertIn("no answer: f", r.lines[name].detail)
            self.assertIn("y (rests on f), r (rests on f)", r.lines[name].detail)

    def test_correct_builds_agree(self):
        r, ran = self.lines(self.command)
        self.assertEqual({t: f.status for t, f in ran.items()}, {t: SAME for t in ran}, r.lines)
        self.assertLessEqual({"sel", "cpu", "sel compile"}, set(ran))
        self.assertEqual(r.why, [])

    def test_a_fault_in_one_emitter_turns_that_target_alone(self):
        r, ran = self.lines(self.changed_sel("compiler.py", """
_real = compile_source
def compile_source(*a, **k):
    return _real(*a, **k).replace("jnp.sin(", "jnp.tanh(")
"""))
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

    def verilog(self, edit=None, bound=None, bench=None):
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
            if bench and not stop:
                v = folder / "lowpass_tb.v"
                self.assertRegex(v.read_text(), bench[0])
                v.write_text(re.sub(*bench, v.read_text()))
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

    def test_a_testbench_that_stops_short(self):
        r = self.verilog(bench=(r"if \(t == \d+\)", "if (t == 3)"))
        self.assertEqual(r.why, ["verilog is different"])
        self.assertRegex(r.lines["verilog"].detail, r"checked 3 of the \d{2,} steps")

    def test_a_simulator_that_fails_after_its_verdict(self):
        r = self.verilog(bench=(r"\$finish;", "$fatal(1);"))
        self.assertEqual(r.why, ["verilog is different"])
        self.assertRegex(r.lines["verilog"].detail, r"exit \d+ after RTL OK")

    def test_an_eval_sidecar_is_refused_with_its_reason(self):
        side = {"name": "ev", "eval": {"expr": "q(x)", "output": "y"},
                "streams": [{"name": "x", "size": 2}], "format": {"width": 18, "fraction": 12},
                "float_check": {"call": "q(x)", "max_error": 0.01}}
        for drop in ((), ("eval",)):
            r = self.command.report(Case("ev.sel", "k = 0.5\nq(x) = k * x[0] + x[1]\ny = q([1, 2])\n",
                                         {"x": np.eye(4, 2)},
                                         sidecar={k: v for k, v in side.items() if k not in drop}))
            self.assertEqual((r.lines["verilog"].status, r.why), (REFUSED, []))
            self.assertIn("its sidecar gives", r.lines["verilog"].detail)

    def test_verilog_outside_its_error_bound(self):
        r = self.verilog(bound=1e-5)            # so it is not built, and nothing calls lowpass
        self.assertEqual(r.why, ["lowpass: not compared: it is a function, and nothing that has an "
                                 "answer uses it", "verilog is different"])

    def test_verilog_that_stops_early(self):
        real = compare.np.load

        def short(path, *a, **k):
            z = real(path, *a, **k)
            if not str(path).endswith("_traces.npz"):
                return z
            return contextlib.nullcontext(type("Z", (dict,), {"files": property(list)})(
                {k: v if k == "_meta" else v[:-1] for k, v in z.items()}))
        with mock.patch.object(compare.np, "load", short):
            r = self.verilog()
        self.assertEqual(r.why, ["verilog is different"])
        self.assertIn("steps", r.lines["verilog"].detail)

    def test_verilog_with_an_imaginary_part(self):
        real = compare.np.load

        def turned(path, *a, **k):
            z = real(path, *a, **k)
            if not str(path).endswith("_traces.npz"):
                return z
            return contextlib.nullcontext(type("Z", (dict,), {"files": property(list)})(
                {k: v if k == "_meta" else v + 1j for k, v in z.items()}))
        with mock.patch.object(compare.np, "load", turned):
            r = self.verilog()
        self.assertEqual(r.why, ["verilog is different"])
        self.assertRegex(r.lines["verilog"].detail, r"\+1i, reference")

    def test_verilog_with_no_sidecar_is_refused(self):
        r, _ = self.lines(self.command, "y = 1 + 1\n")
        self.assertEqual(r.lines["verilog"].status, REFUSED)
        self.assertIn("no sidecar", r.lines["verilog"].detail)


if __name__ == "__main__":
    unittest.main()
