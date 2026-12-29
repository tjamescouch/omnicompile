# pipeline-stages

defines the five mandatory stages and entry/exit gates of an omnicompiled project.

## state

- stage ledger: specification status (`owl/`), mathematical source (`sel/*.sel`), CPU float64 oracle suite (`tests/`), native GPU kernels (`Metal` / `CUDA`), hardware synthesis artifacts (`.v` RTL + formal proofs where real-time/silicon applies), and zero-backend browser workbench (`viewer/index.html`)

## capabilities

- **stage 1 — spec first (`owl/`)**: state components, cross-cutting behaviors, and checkable invariants in `owl/product.md` before implementation begins
- **stage 2 — test on cpu**: evaluate `.sel` programs and symbolically derived derivatives in IEEE float64 on Mac CPU (`Accelerate`) and Linux CPU (`PORTABLE=1` C++20 / Python) against central finite differences and external domain oracles (`RDKit`, `ngspice`, `MuJoCo`, `QuantLib`, `iverilog`)
- **stage 3 — simulate on gpu**: compile the same `.sel` AST to Apple Silicon Metal (`f32` & hardware-FMA `df64`) first and NVIDIA CUDA second for massive parallel batch, conformer, Monte-Carlo, and training workloads with zero Python in the execution loop
- **stage 4 — silicon speed (`sel2rtl`)**: lower fixed-point control, filtering, annealing, and on-chip learning kernels directly from `.sel` to synthesizable IEEE 1364-2005 Verilog proved overflow-free and bit-exact via `yosys`, `z3`, and `iverilog`
- **stage 5 — show in browser**: ship every project as an instant-loading, zero-backend static web application (`WebGPU WGSL` default + `WebGL2` / `Web Worker` CPU fallback + `WebXR` where spatial) with 60 FPS visual telemetry and semantic ARIA DOM inspection

## invariants

- mathematics and constitutive laws are authored once in `.sel`; partial derivatives are never hand-coded in target languages
- a stage never claims completion until its differential oracle passes in automated CI
- browser instruments never require a backend server to load, simulate, or inspect core presets
