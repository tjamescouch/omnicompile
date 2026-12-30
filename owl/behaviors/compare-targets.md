# compare-targets

compiles one `.sel` program for every target, runs each build on the same inputs, and checks that the answers are the same.

[not-implemented: no command does this. `sel2metal` and `sel2rtl` each compare some of their own builds with a float64 reference, but nothing takes one program through every target and compares the answers]

## flow

1. a person or CI names a `.sel` program with its data and seed, or asks for a number of random programs from a seed.
2. the program is built for each target: the `sel` interpreter, `sel compile`, `sel2metal` on cpu, WebAssembly, Metal (`f32`, `df64`), CUDA and WebGPU, and `sel2rtl` Verilog.
3. every build runs on the same inputs and the same random numbers; Verilog takes them rounded to its fixed-point format.
4. two float64 answers from separate code, the `sel` interpreter and `sel2metal` on cpu, are compared first. they are the reference only if they agree with each other.
5. each other answer is compared with the reference:
   - **computed values and gradients**: every element, within the target's tolerance
   - **solved answers**: the verdict, the objective and every constraint; the solution itself only where it is known to be the only one, since two right answers may differ
   - **Verilog**: within the error bound its sidecar states, and bit for bit the same in every simulator that runs it
6. a random program whose answers disagree is cut down to a smaller one that still disagrees, and is printed with its seed.
7. the report gives one line per target: `same`, `different`, `refused` or `not run`. `different` names the first value that disagrees, both numbers and the tolerance; `refused` and `not run` give the reason.
8. the command exits `0` only if at least two targets answered and none is `different`.

## failure modes

- the two reference answers disagree: the report says so and names both, and no target is called `same`.
- a target cannot express the program: it is `refused`, naming the construct. a refusal is never counted as agreement.
- the hardware or tool is missing, such as an NVIDIA GPU: the target is `not run`. a caller can require a target, and then `not run` fails.
- one target certifies an answer that the reference rejects, or the other way round: `different`, however close the numbers are.
- a value overflows or is not a number on one target only: `different`.
- every target agrees on a wrong answer: this check cannot see it, so it never replaces the outside referees, such as `ngspice` and `QuantLib`, or a proof.

## tolerances

- each compiler's own `owl/` states its tolerances: `sel2metal` in its constraints, and `sel2rtl` in each program's sidecar. this check reads them and sets none of its own.
- a program that magnifies small differences, such as a chaotic one, may state a wider tolerance with its reason. the report prints it.
- a tolerance is never widened to turn a `different` into a `same`.

## proving the check works

- a bug planted in any one target turns that target, and no other, to `different`.
- CI runs it on every change to `sel`, `sel2metal` or `sel2rtl`: all shared conformance cases, and at least `200` random programs from a printed seed. `200` is a proposed figure, the size of today's `certfuzz` run.
