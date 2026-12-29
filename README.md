# omnicompile

> **Compile once, govern everywhere.**
> *(State the math once; compile to every silicon.)*

**Omnicompilation** *(n., coined Dec 29, 2026)* — Specifying a system declaratively first in [`owl`](https://github.com/tjamescouch/owl), expressing its mathematics once in [Selection Calculus (`.sel`)](https://github.com/tjamescouch/sel), and lowering its syntax tree and symbolically derived derivatives directly across **float64 CPU oracles**, **native Metal & CUDA GPUs**, **synthesizable Verilog RTL silicon**, and **zero-backend WebGPU browser instruments**—with zero virtual machine, zero runtime graph-tracing framework, and zero hand-written derivative kernels.

---

## The Five-Stage Omnicompilation Pipeline

```mermaid
flowchart LR
    S1["1. SPEC IT FIRST<br/>owl/product.md<br/>Declarative contracts & invariants"]
    S2["2. TEST ON CPU<br/>sel + float64 Referees<br/>Mac Accelerate & Linux C++/Python<br/>ngspice · RDKit · MuJoCo · iverilog"]
    S3["3. SIMULATE ON GPU<br/>sel2metal + hf2sel<br/>Apple Metal (f32 / df64) & NVIDIA CUDA<br/>Parallel ensembles & symbolic VJP"]
    S4["4. SILICON SPEED<br/>sel2rtl<br/>Q-Format Fixed-Point Verilog RTL<br/>yosys + z3 formal proof · FPGA / ASIC"]
    S5["5. SHOW IN BROWSER<br/>WebGPU WGSL · WebGL2 · WebXR<br/>Zero-backend 60 FPS instruments<br/>ARIA DOM + phosphor telemetry"]

    S1 -->|"author math once<br/>in .sel"| S2
    S2 -->|"AST-to-AST<br/>symbolic AD"| S3
    S3 -->|"fixed-point<br/>datapath & learner"| S4
    S3 -->|"WGSL / ESM<br/>zero backend"| S5
    S4 -.->|"bit-exact .vcd<br/>owaveform & ologic"| S5
```

| Stage | Mandate | Core Toolchain | What Must Be True |
|-------|---------|----------------|-------------------|
| **1. Spec First** | Write what must be true before writing code | [`owl`](https://github.com/tjamescouch/owl) (`owl/product.md`) | Plain, checkable invariants; zero orphan specs; honest `[partial]` / `[not-implemented]` tags |
| **2. Test on CPU** | Prove the math in IEEE float64 against independent referees | [`sel`](https://github.com/tjamescouch/sel), Mac `Accelerate`, Linux `PORTABLE=1` C++20 | Central finite differences (`< 1e-7`), conservation laws, and external oracle parity (`RDKit`, `ngspice`, `MuJoCo`, `QuantLib`, `iverilog`) |
| **3. Simulate on GPU** | Scale across thousands of parallel worlds & parameters | [`sel2metal`](https://github.com/tjamescouch/sel2metal), [`hf2sel`](https://github.com/tjamescouch/hf2sel) (Mac Metal `f32`/`df64` + CUDA) | Zero Python/PyTorch in the hot loop; hardware-FMA `df64` for second-order solves and `simdgroup`/CUDA GEMM for first-order throughput |
| **4. Silicon Speed** | Collapse latency to single clock cycles in hardware | [`sel2rtl`](https://github.com/tjamescouch/sel2rtl) -> Verilog-2005 (`yosys`, `z3`) | Cycle-accurate fixed-point datapaths and on-chip derived learners proved overflow-free by `z3` induction and bit-exact against RTL simulation |
| **5. Show in Browser** | Make every instrument tactile, visual, and zero-install | **WebGPU WGSL**, WebGL2, Web Workers, WebXR | Opens in `< 1 s` on static GitHub Pages with zero backend server, 60 FPS phosphor scopes, and keyboard/screen-reader ARIA inspection |

---

## Why Omnicompilation Replaces *"Write Once, Run Anywhere"*

Java's 1995 *"Write once, run anywhere"* achieved portability by shipping a heavyweight virtual machine to every device and paying a permanent runtime tax.

Omnicompilation inverts that bargain: **there is no runtime to ship.** An equation in `.sel` is Differentiable Math AST. Closed compilers differentiate and lower that single AST straight to the native instruction set of each substrate—from `simdgroup_matrix` on an M3 Ultra and CUDA warps on Linux, down to `MULT18X18D` DSP slices on an ECP5 FPGA and `u32` / `f32` WebGPU storage buffers inside Chrome or a Meta Quest headset.

---

## The Omnicompiled Ecosystem

### Compiler & Specification Spine
- **[`owl`](https://github.com/tjamescouch/owl)** — One-page declarative specification standard (`owl/product.md`).
- **[`sel`](https://github.com/tjamescouch/sel)** — Selection Calculus language, `105`-program conformance suite, and `34`-program adversarial suite.
- **[`sel2metal`](https://github.com/tjamescouch/sel2metal)** — Native C++20/Obj-C++ compiler from `.sel` to Apple Metal (`f32` & `df64`), portable Linux C++, and Ranked Tensor SSA IR.
- **[`sel2rtl`](https://github.com/tjamescouch/sel2rtl)** — Closed compiler from `.sel` to `z3`-proved Q-format fixed-point Verilog RTL.
- **[`hf2sel`](https://github.com/tjamescouch/hf2sel)** — AST-to-AST ingester lowering Hugging Face `safetensors` LLMs & VLMs into `.sel` + `.npz`.
- **[`sellab`](https://github.com/tjamescouch/sellab)** — Interactive REPL and plotting laboratory for `.sel`.

### Domain Workbenches (`o`-Series & Embodied Worlds)
- **[`omolecule`](https://github.com/tjamescouch/omolecule)** — Differentiable molecular mechanics, 4,096-trial WebGPU Boltzmann conformers, and receptor-pocket strain attribution (`RDKit`-verified).
- **[`ospice`](https://github.com/tjamescouch/ospice)** — Differentiable circuit simulator with symbolic MNA Jacobians and 2,048-circuit WebGPU Monte Carlo (`ngspice`-verified).
- **[`owavefront`](https://github.com/tjamescouch/owavefront)** — 3D temporal wavefront & PDE solver on WebGPU.
- **[`owaveform`](https://github.com/tjamescouch/owaveform)** & **[`ologic`](https://github.com/tjamescouch/ologic)** — Browser-native Verilog logic analyzer and 65,536-lane bit-parallel WebGPU WGSL GPGPU logic simulator (`iverilog`-verified).
- **[`orobotics`](https://github.com/tjamescouch/orobotics)** — Differentiable articulated dynamics, pure-pixel VLA, Itô `2σ` belief-tube MPPI control, WebXR hand-plane teleop, and `sel2rtl` motor reflexes.
- **[`ofinance`](https://github.com/tjamescouch/ofinance)** — Symbolic Itô SDE & Fokker–Planck PDE stochastic calculus workbench (`QuantLib`-verified).
- **[`hair-trigger`](https://github.com/tjamescouch/hair-trigger)** & **[`strataweave`](https://github.com/tjamescouch/strataweave)** — Pure-`.sel` 3D wind/cloud-tensor ballistics, pure-pixel WebGPU `SmolVLM` arena, and analytical differential fabrics.
- **[`babytalk`](https://github.com/tjamescouch/babytalk)**, **[`bigbabytalk`](https://github.com/tjamescouch/bigbabytalk)**, **[`pattern-persistence`](https://github.com/tjamescouch/pattern-persistence)** & **[`abnn`](https://github.com/tjamescouch/abnn)** — Pure-`.sel` `@` (`argmin`) transformers, WebGPU *LLMRI* causal activation steering, and Million-Synapse STDP spiking sheets.

## Specification (`owl/`)

Even the standard itself is specified in `owl/`: see [`owl/product.md`](owl/product.md) and [`owl/constraints.md`](owl/constraints.md).

## License

[MIT](LICENSE).
