# compare-targets

compiles one `.sel` program for every target, runs each build on the same inputs, and checks that the answers are the same.

`tools/compare.py` is the command. it uses compilers that are already built, and builds none itself. it must never say `same` of an answer it did not check.

so `same` is not what is left when nothing objected. before a target runs, everything it owes is written down, and each item is marked only by the comparison that was made of it. a target is `same` only if every item is marked. otherwise it is `unchecked`, the report names what is missing, and the command fails.

| what the references give | what a target owes for it |
|---|---|
| a value or gradient | its shape, and every element |
| a solve with an answer | the verdict, the whole solution, the objective and the constraints at that solution, and that it is a minimum |
| a solve without an answer | the verdict |
| a Verilog answer | its shape and every element, and every step of its testbench in each simulator that is installed |

[partial: the CUDA and WebGPU targets have only ever been reported `not run`: no machine that ran this check has an NVIDIA GPU or a WebGPU build of `sel2metal`]

## flow

1. a person or CI names a `.sel` program with its data, its seed and, for Verilog, a sidecar whose error bound a person set; or asks for a number of random programs from a seed.
2. the program is built for each target: the `sel` interpreter; `sel compile`; `sel2metal` on cpu, WebAssembly, `metal-f32`, `metal-df64`, `cuda-f64`, `cuda-df64`, `cuda-f32`, `cuda-tc` and `webgpu-f32`; and `sel2rtl` Verilog.
3. every build runs on the same inputs, except that Verilog takes them rounded to its fixed-point format. `rng`, `rngstep` and `rngunit` give the same bits everywhere; any other random draw, and any random starting point, is supplied as data. [partial: starting points are supplied. a program that draws its own numbers, or weights for a module, is turned away with a request to supply them, not converted]
   - the report names each compiler's commit and says whether its checkout has uncommitted changes. a `sel2metal` build older than its sources does not run and is a failure that cannot be listed; `--allow-stale` runs it, and the output says so.
     a build with no object files beside it has an unknown age, and counts as older.
   - each target is held to the backend its own output names: another one than was asked for is `different`. where the output names none, the report says `assumed`.
   - a build or run that does not end within `300` seconds, or that ends without an answer, is `different`. only the start-up check may say that the hardware is missing.
   - the statements are those that `sel`'s own parser reads. each definition has an answer to compare, or is a function, module or data set that such a one reads. a bare expression has no name to ask for, so it fails, and so does a function that nothing with an answer reads. where `sel`'s parser refuses the program it is read as text, and any statement that cannot be read that way fails.
   - `sel2metal` is asked for every name at once. only if it refuses that is it asked for each name alone, to see which it refuses. a crash or a timeout of the whole program is every name's.
4. the two references, the `sel` interpreter and `sel2metal` on cpu, are compared first. their parsers, derivatives and solvers were written separately. their certification rules were not, so agreeing on a verdict is weaker evidence than agreeing on a value. for a solve, each checks the other's solution by the rule in step 5, and an `other minimum` between them is not a disagreement.
5. each other answer is compared with the references:
   - **computed values and gradients**: every element, within the target's tolerance
   - **solved answers**: the verdict, then that a certified solution is there, whole and finite, and then the target's own solution put into the reference, which must find the objective the target reported and every constraint met. the constraints are evaluated by a reference that holds the solution where the target gave it: `sel2metal` moves a point onto linear equalities before it looks, so there `sel` does it, and the target's own word is never used. if the objective differs from the reference's own, a reference solves again starting from the target's solution. if it certifies that point and finds nothing lower nearby, the answer is an `other minimum`: it is listed, and fails only if the program says its minimum is unique. otherwise it is `different`. where both report no answer, only the verdicts are compared, and the solve counts as `no answer`, not as `same`. a value that rests on a solve without an answer to compare is `unchecked`. what a value rests on is told by scope: a local name hides the program's
   - **solves inside an expression**, or made by a function that is called: they have no name to ask a verdict by, so they are compared by value only, and a note names where they are
   - **an answer only one reference gives** is compared once some target agrees with it, and is `unchecked` until then
   - **Verilog**: as many steps as its input makes and at least as many as the reference, each within the error bound in its sidecar, and bit for bit the same in every simulator that runs it. a simulator passes only if it ends without an error and its testbench checked as many steps as the input has. steps past the end of the reference's answer, from input it does not use, are counted in a note. [partial: an `eval` sidecar, or one with no `float_check.register`, is `refused` with that reason: only a register over all the steps of one call is compared]
6. a random program whose answers disagree is cut down to a smaller one that still disagrees, and is printed with its seed.
7. the report gives one line per target: `same`, `other minimum`, `no answer`, `unchecked`, `different`, `refused` or `not run`. `same` gives the tolerance; `no answer` means that every item was compared, and for the solves it names both agreed there is none; `unchecked` names what was not compared; `different` gives, for each name that disagrees, the first element, both numbers, the tolerance and how many elements differ; `refused` and `not run` give the reason.
8. apart from the listed and expected cases below, the command exits `0` only if both references answered and agree, at least one other target answered, and none is `different` or `unchecked`. a case in which nothing was answered fails.
   - a disagreement already listed by case, target and what is reported, with why it is listed, does not fail. each line lists one difference, so it cannot hide another in the same target, and a listed one that is gone fails, so that the list stays true. a verdict is listed with its objective and a bound on it, and a crash with its message. any other line fits whatever numbers it does not give. one whose target did not run is reported as not checked. one whose case was not in this run is reported as not checked, and does not fail.
   - the whole case is listed as target `all`, for a case in which no target but the references answered, and for what no build could compare. a run in which nothing was answered never prints `PASS`, listed or not.
   - `tools/known-conformance.txt` is the list for the shared conformance cases.
   - a case that is expected to be refused passes when every target that ran refuses it.

## what counts as equal

- a complex answer keeps both of its parts, in a value, an objective and a solution. it is the same as a real one only if its imaginary part is exactly zero. two complex answers are compared in the real part and in the imaginary part, each by the tolerance. a solution that is complex where the reference's is real is `different`, and is not put into the reference.
- an integer answer stays an integer. it is the same as another number only when that number is exactly the same whole number, including past `2^53`, where float64 cannot tell neighbouring integers apart.
- by design, `NaN` equals `NaN`: a build that gives `NaN` where the reference does agrees with it. an infinity equals only an infinity of the same sign.
- by design, `-0` equals `0`, also where the tolerance is bit for bit.
- by design, a value below 1 in size is judged by an absolute allowance, which is the target's tolerance itself: `1e-10` between the references and on WebAssembly, and what its compiler's spec states for another target. so `1e-200` against `0` is the same there. each run prints a note that says so. bit for bit has no allowance, and Verilog's error bound is absolute at every size.
- by design, an output that was not asked for, such as another name in `sel2metal`'s file, is ignored, and no note says so.

## failure modes

- the two references disagree: the command fails, naming both answers, and calls no target `same`.
- one reference refuses the program: the targets are compared with the other and marked `one reference`, and the command fails unless that refusal is already listed by case and reason. if both refuse, nothing is compared, and it fails unless the case is expected to be refused.
- a target cannot express the program, or Verilog has no sidecar: it is `refused`, naming what is missing. a refusal is never counted as agreement.
- the hardware or tool is missing, such as an NVIDIA GPU: the target is `not run`. a caller can require a target, and then `not run` fails, and so does `refused` unless the case is expected to be refused or the refusal is listed.
- one target certifies an answer that the references reject, or the other way round: `different`, however close the numbers are.
- a value overflows or is not a number on one target only: `different`.
- every target agrees on a wrong answer: this check cannot see it, so it never replaces the outside referees, such as `ngspice` and `QuantLib`, or a proof.

## tolerances

- the compilers' own specs state them, and this check reads them: `sel2metal`'s constraints for its GPU targets, `sel compile`'s component, and `float_check.max_error` in each Verilog sidecar.
- a tolerance or error bound must be a finite number above 0. any other is turned away.
- the report says that a tolerance is a share of `max(1, |reference|)`, because a value much smaller than the tolerance is barely tested.
- where no spec states one, a value agrees within a share of `max(1, |reference|)`: `1e-10` for values and gradients between the two references and on WebAssembly, and `1e-7` for float64 and double-float objectives. a float32 objective uses the tolerance of its values. a constraint is met within `1e-6`, as `sel2metal` tests it. these are proposed figures.
- a program that magnifies small differences, such as a chaotic one, may state a wider tolerance with its reason, never to hide a disagreement. the report prints it. [partial: where a compiler's spec gives one named program or method a wider tolerance than its target's, the program must state it; the check does not find it by itself. `cuda-tc`'s tolerance is stated as a share of the largest entry, and is used here as a share of `max(1, |reference|)`, which is stricter for a small entry of a large matrix and looser when every entry is below 1]

## proving the check works

- a bug planted in one target's own emitter or runtime turns only that target `different`. one planted in code that targets share turns every target that uses it `different`, or makes the references disagree.
- CI runs all shared conformance cases and at least `200` random programs from a printed seed, covering values, gradients, recurrences and solves, on every change to `sel`, `sel2metal` or `sel2rtl`. CUDA is `not run` there. `200` is a proposed figure, the size of today's `certfuzz` run, which covers solves only. [not-implemented: the command runs both, but no CI in those three repositories calls it. this repository's CI tests the command against fixed commits of them, on cpu, `sel compile` and Verilog only]
