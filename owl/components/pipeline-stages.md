# pipeline-stages

defines the five ordered stages and the differential-fuzzing and formal-verification gates of an omnicompiled project.

## state

- stage ledger: specification status (`owl/`), mathematical source (`sel/*.sel`), CPU float64 & differential fuzzing suite (`tests/`), native GPU kernels (`Metal` / `CUDA`), hardware synthesis & formal proof artifacts (`.v` RTL + `yosys`/`z3` proofs), and zero-backend browser workbench (`viewer/index.html`)

## capabilities

- **stage 1 — spec first (`owl/`)**: state components, cross-cutting behaviors, and checkable invariants in `owl/product.md` before implementation begins
- **stage 2 — test & differentially fuzz on cpu**: evaluate `.sel` programs and symbolically derived derivatives in IEEE float64 on Mac CPU (`Accelerate`) and Linux CPU (`PORTABLE=1` C++20 / Python), hammering randomized ASTs, parameter seeds, and external corpora against central finite differences (`< 1e-7`), external domain oracles (`RDKit`, `ngspice`, `MuJoCo`, `QuantLib`, `iverilog`), and planted-bug mutant falsifiers
- **stage 3 — simulate on gpu**: compile the same `.sel` AST to Apple Silicon Metal (`f32` & hardware-FMA `df64`) first and NVIDIA CUDA second, holding GPU kernels differentially against the float64 CPU referee across conformance and adversarial suites
- **stage 4 — silicon speed & formal proof (`sel2rtl`)**: lower fixed-point control, filtering, annealing, and on-chip learning kernels directly from `.sel` to synthesizable IEEE 1364-2005 Verilog, and—wherever decidable—prove **exhaustive emitter equivalence** (`yosys` -> SMT2 -> `z3` over all register states and inputs) and **infinite-horizon inductive no-overflow invariants** (`z3` 1- and 2-tick induction over bounded input streams)
- **stage 5 — show in browser**: ship every project as an instant-loading, zero-backend static web application (`WebGPU WGSL` default + `WebGL2` / `Web Worker` CPU fallback + `WebXR` where spatial) with 60 FPS visual telemetry, semantic ARIA DOM inspection, and a scannable visual hero `README.md` (never a wall of text)

## invariants

- mathematics and constitutive laws are authored once in `.sel`; partial derivatives are never hand-coded in target languages
- differential fuzzing is mandatory wherever an analytical, cross-backend, or third-party oracle exists; formal SMT/inductive proof is applied wherever state spaces and arithmetic contracts are decidable
- a stage never claims completion until its automated referee and planted-bug falsifier pass in CI
