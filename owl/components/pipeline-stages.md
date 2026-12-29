# pipeline-stages

defines the five ordered stages, differential-fuzzing and formal-verification gates, and cross-tier parity checks of an omnicompiled project.

## state

- stage ledger per project: declarative specification (`owl/`), single-source mathematics (`*.sel`), float64 CPU and differential fuzzing suite (`tests/`), native GPU shaders (`Metal` / `CUDA`), fixed-point hardware and formal proofs (`.v` + `yosys`/`z3` reports), and zero-backend browser instrument (`index.html` + `WGSL`)

## capabilities

- **stage 1 — specify first (`owl/`)**: state components, behaviors, and falsifiable invariants in `owl/product.md` before writing implementation code
- **stage 2 — test & differentially fuzz on cpu**: evaluate `.sel` programs and symbolic derivatives in IEEE `float64` on Mac (`Accelerate`) and Linux (`PORTABLE=1`), comparing randomized syntax trees, parameter seeds, and external corpora against central finite differences (`< 1e-7`), domain oracles (`RDKit`, `ngspice`, `MuJoCo`, `QuantLib`, `iverilog`), and planted-bug mutants
- **stage 3 — simulate on gpu**: compile the same `.sel` AST to Apple Metal (`f32` and `df64`) and NVIDIA CUDA (`f64`, `df64`, `f32`, `cuda-tc`), checking witnesses and tensors differentially against the `float64` CPU referee across `conformance/suite.json` and `adversarial/suite.json`
- **stage 4 — prove in silicon (`sel2rtl`)**: lower fixed-point control, filtering, annealing, and on-chip learning programs from `.sel` + sidecars to synthesizable Verilog-2005, proving exhaustive `yosys + z3` emitter equivalence over all register states and `z3` inductive infinite-horizon no-overflow invariants over bounded input streams wherever decidable, and capturing bit-exact hardware traces on physical FPGA silicon
- **stage 5 — show in browser**: ship a zero-backend static web instrument (`WebGPU WGSL` primary + `WebGL2` / `Web Worker` WASM fallback + `WebXR` where spatial) reaching 60 FPS telemetry with semantic ARIA DOM inspection and a visual hero `README.md`
- publish a live cross-tier parity matrix executing shared canonical `.sel` benchmarks across all four target tiers and flagging any numerical, stationarity, or bit-exact drift [not-implemented: automated cross-tier parity dashboard verifying Tier 1 CPU/Metal, Tier 2 CUDA, Tier 3 sel2rtl Verilog, and Tier 4 WebGPU WGSL on shared canonical .sel benchmarks]

## invariants

- mathematical models and constitutive laws are authored once in `.sel`; partial derivatives are never hand-written in C++, Metal, CUDA, WGSL, JS, or Verilog
- differential fuzzing is required wherever an analytical, cross-backend, or external oracle exists; formal SMT or inductive proof is required wherever state transitions and word bounds are decidable
- no stage is complete until both its automated referee and its planted-bug falsifier run green in CI
