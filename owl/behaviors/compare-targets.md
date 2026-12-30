# compare-targets

compiles one `.sel` program for every target, runs each build on the same inputs, and checks that the answers are the same.

`tools/compare.py` is the command. it uses compilers that are already built, and builds none itself.

[partial: the CUDA and WebGPU targets have only ever been reported `not run`: no machine that ran this check has an NVIDIA GPU or a WebGPU build of `sel2metal`]

## flow

1. a person or CI names a `.sel` program with its data, its seed and, for Verilog, a sidecar whose error bound a person set; or asks for a number of random programs from a seed.
2. the program is built for each target: the `sel` interpreter; `sel compile`; `sel2metal` on cpu, WebAssembly, `metal-f32`, `metal-df64`, `cuda-f64`, `cuda-df64`, `cuda-f32`, `cuda-tc` and `webgpu-f32`; and `sel2rtl` Verilog.
3. every build runs on the same inputs, except that Verilog takes them rounded to its fixed-point format. `rng`, `rngstep` and `rngunit` give the same bits everywhere; any other random draw, and any random starting point, is supplied as data. [partial: starting points are supplied. a program that draws its own numbers, or weights for a module, is turned away with a request to supply them, not converted]
4. the two references, the `sel` interpreter and `sel2metal` on cpu, are compared first. their parsers, derivatives and solvers were written separately. their certification rules were not, so agreeing on a verdict is weaker evidence than agreeing on a value. for a solve, each checks the other's solution by the rule in step 5, and an `other minimum` between them is not a disagreement.
5. each other answer is compared with the references:
   - **computed values and gradients**: every element, within the target's tolerance
   - **solved answers**: the verdict, and then the target's own solution put into the reference, which must find the objective the target reported and every constraint met. if the objective differs from the reference's own, a reference solves again starting from the target's solution. if it certifies that point and finds nothing lower nearby, the answer is an `other minimum`: it is listed, and fails only if the program says its minimum is unique. otherwise it is `different`. where both report no answer, only the verdicts are compared
   - **Verilog**: within the error bound in its sidecar, and bit for bit the same in every simulator that runs it
6. a random program whose answers disagree is cut down to a smaller one that still disagrees, and is printed with its seed.
7. the report gives one line per target: `same`, `other minimum`, `different`, `refused` or `not run`. `different` names the first value that disagrees, both numbers and the tolerance; `refused` and `not run` give the reason.
8. apart from the listed and expected cases below, the command exits `0` only if both references answered and agree, at least one other target answered, and none is `different`. a disagreement already listed by case, target and reason does not fail; a listed one that now agrees does, so that the list stays true. a case that is expected to be refused passes when every target that ran refuses it.

## failure modes

- the two references disagree: the command fails, naming both answers, and calls no target `same`.
- one reference refuses the program: the targets are compared with the other and marked `one reference`, and the command fails unless that refusal is already listed by case and reason. if both refuse, nothing is compared, and it fails unless the case is expected to be refused.
- a target cannot express the program, or Verilog has no sidecar: it is `refused`, naming what is missing. a refusal is never counted as agreement.
- the hardware or tool is missing, such as an NVIDIA GPU: the target is `not run`. a caller can require a target, and then `not run` fails.
- one target certifies an answer that the references reject, or the other way round: `different`, however close the numbers are.
- a value overflows or is not a number on one target only: `different`.
- every target agrees on a wrong answer: this check cannot see it, so it never replaces the outside referees, such as `ngspice` and `QuantLib`, or a proof.

## tolerances

- the compilers' own specs state them, and this check reads them: `sel2metal`'s constraints for its GPU targets, `sel compile`'s component, and `float_check.max_error` in each Verilog sidecar.
- where no spec states one, a value agrees within a share of `max(1, |reference|)`: `1e-10` for values and gradients between the two references and on WebAssembly, and `1e-7` for float64 and double-float objectives. a float32 objective uses the tolerance of its values. a constraint is met within `1e-6`, as `sel2metal` tests it. these are proposed figures.
- a program that magnifies small differences, such as a chaotic one, may state a wider tolerance with its reason, never to hide a disagreement. the report prints it. [partial: where a compiler's spec gives one named program or method a wider tolerance than its target's, the program must state it; the check does not find it by itself. `cuda-tc`'s tolerance is stated as a share of the largest entry, and is used here as a share of `max(1, |reference|)`, which is stricter for a small entry of a large matrix and looser when every entry is below 1]

## proving the check works

- a bug planted in one target's own emitter or runtime turns only that target `different`. one planted in code that targets share turns every target that uses it `different`, or makes the references disagree.
- CI runs all shared conformance cases and at least `200` random programs from a printed seed, covering values, gradients, recurrences and solves, on every change to `sel`, `sel2metal` or `sel2rtl`. CUDA is `not run` there. `200` is a proposed figure, the size of today's `certfuzz` run, which covers solves only. [not-implemented: the command runs both, but no CI in those three repositories calls it. this repository's CI tests the command against fixed commits of them, on cpu, `sel compile` and Verilog only]
