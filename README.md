# omnicompile

> **Compile once, govern everywhere.**
> *(State the math once; compile to every silicon; fuzz differentially; prove formally.)*

![Omnicompilation Pipeline](assets/hero.svg)

**Omnicompilation** *(n., coined Dec 29, 2026)* — The engineering doctrine built on **three inseparable pillars**:

1. **Omnicompilation** — Specify a system declaratively first in [`owl`](https://github.com/tjamescouch/owl), write its mathematics once in [Selection Calculus (`.sel`)](https://github.com/tjamescouch/sel), and lower its syntax tree and symbolically derived derivatives directly across **Mac CPU/Metal**, **Linux CPU/CUDA**, **synthesizable Verilog RTL**, and **zero-backend WebGPU browser instruments** with zero virtual machine and zero hand-written derivative kernels.
2. **Differential Fuzzing** *(wherever possible)* — Never trust a single implementation of math. Generate thousands of randomized syntax trees, parameter decks, netlists, and molecular topologies (`10,000` random parse/print ASTs, `250+` random `RDKit` molecules, external SPICE netlist corpora against `ngspice`, seeded Itô/Fokker–Planck paths, multi-backend `f64` vs `df64` vs `WGSL` sweeps, and planted 1-LSB mutant falsification) to force independent engines to agree to machine precision.
3. **Formal Verification** *(whenever decidable)* — Where finite-state or inductive contracts exist, replace sampling with mathematical proof: lower emitted Verilog RTL through `yosys` to SMT2 and prove **exhaustive clock-by-clock equivalence** and **infinite-horizon no-overflow invariants** across *every* possible input stream in `z3`.

---

## The Five-Stage Pipeline & Verification Ladder

```mermaid
flowchart LR
    S1["1. SPEC IT FIRST<br/>owl/product.md<br/>Checkable invariants"]
    S2["2. TEST & FUZZ ON CPU<br/>sel + float64 Referees<br/>10k AST fuzz · FD < 1e-7<br/>ngspice · RDKit · QuantLib · iverilog"]
    S3["3. SIMULATE ON GPU<br/>sel2metal + hf2sel<br/>Mac Metal (f32 / df64) & CUDA<br/>Cross-backend differential parity"]
    S4["4. PROVE IN SILICON<br/>sel2rtl -> Verilog-2005<br/>yosys + z3 SMT equivalence<br/>& infinite-horizon no-overflow"]
    S5["5. SHOW IN BROWSER<br/>WebGPU WGSL · WebGL2 · WebXR<br/>Zero-backend 60 FPS instruments<br/>ARIA DOM + phosphor telemetry"]

    S1 -->|"author math once<br/>in .sel"| S2
    S2 -->|"AST-to-AST<br/>symbolic AD"| S3
    S3 -->|"Q-format<br/>fixed-point"| S4
    S3 -->|"WGSL / ESM<br/>zero backend"| S5
    S4 -.->|"bit-exact .vcd<br/>owaveform & ologic"| S5
```

| Pillar / Stage | Mandate | Referees & Proof Tools |
|----------------|---------|------------------------|
| **1. Declarative Spec (`owl/`)** | Write what must be true before writing code | Zero broken links, zero orphans, honest `[partial]` / `[not-implemented]` tags |
| **2. CPU & Differential Fuzzing** | Hammer randomized inputs against independent ground-truth engines | `10,000`-tree AST round-trip fuzzer, central finite differences (`< 1e-7`), `RDKit`, `ngspice`, `QuantLib`, `iverilog`, planted-bug falsifiers |
| **3. Native GPU (`Metal` -> `CUDA`)** | Scale across thousands of parallel worlds with zero Python in the hot loop | Mac Metal (`f32` `simdgroup` + hardware-FMA `df64`) first, NVIDIA CUDA & Linux C++20 second; held to `suite.json` (`108` conformance + `34` adversarial cases) |
| **4. Silicon & Formal Proof (`RTL`)** | Collapse latency to single clock cycles and prove safety for *all* inputs | [`sel2rtl`](https://github.com/tjamescouch/sel2rtl) -> Verilog-2005 + `yosys` SMT2 + **`z3` emitter equivalence & inductive infinite-horizon no-overflow proofs** |
| **5. Web-Native Instruments** | Zero-backend 60 FPS visual proof in `< 1 s` on any device | **WebGPU WGSL**, WebGL2, Web Workers, Meta Quest WebXR, semantic ARIA DOM trees |

---

## Why Omnicompilation Replaces *"Write Once, Run Anywhere"*

Java's 1995 *"Write once, run anywhere"* achieved portability by shipping a heavyweight virtual machine everywhere and paying a permanent abstraction tax.

Omnicompilation ships **zero runtime**: the `.sel` equation is Differentiable Math AST, lowered straight to `simdgroup_matrix` on an M3 Ultra, CUDA warps on Linux, `z3`-proved `MULT18X18D` DSP slices on an FPGA, and WebGPU storage buffers in Chrome.

---

## Ecosystem Map

| Layer | Repositories |
|-------|--------------|
| **Specification & Doctrine** | [`owl`](https://github.com/tjamescouch/owl) · [`omnicompile`](https://github.com/tjamescouch/omnicompile) |
| **Compilers & Ingesters** | [`sel`](https://github.com/tjamescouch/sel) · [`sel2metal`](https://github.com/tjamescouch/sel2metal) · [`sel2rtl`](https://github.com/tjamescouch/sel2rtl) · [`hf2sel`](https://github.com/tjamescouch/hf2sel) · [`sellab`](https://github.com/tjamescouch/sellab) |
| **Zero-Backend `o`-Series Instruments** | [`omolecule`](https://github.com/tjamescouch/omolecule) · [`ospice`](https://github.com/tjamescouch/ospice) · [`owavefront`](https://github.com/tjamescouch/owavefront) · [`owaveform`](https://github.com/tjamescouch/owaveform) (predates the repository rules) · [`ologic`](https://github.com/tjamescouch/ologic) · [`orobotics`](https://github.com/tjamescouch/orobotics) · [`ofinance`](https://github.com/tjamescouch/ofinance) |
| **Embodied Worlds & Neural Arenas** | [`hair-trigger`](https://github.com/tjamescouch/hair-trigger) · [`strataweave`](https://github.com/tjamescouch/strataweave) · [`pitchdark`](https://github.com/tjamescouch/pitchdark) · [`thoughtscape`](https://github.com/tjamescouch/thoughtscape) · [`babytalk`](https://github.com/tjamescouch/babytalk) · [`bigbabytalk`](https://github.com/tjamescouch/bigbabytalk) · [`pattern-persistence`](https://github.com/tjamescouch/pattern-persistence) · [`abnn`](https://github.com/tjamescouch/abnn) · [`exactus`](https://github.com/tjamescouch/exactus) |

## Specification (`owl/`)

- [`owl/product.md`](owl/product.md) — system overview
- [`owl/components/pipeline-stages.md`](owl/components/pipeline-stages.md) — 5-stage omnicompilation, differential fuzzing, and formal verification gates
- [`owl/components/standing-defect-patrol.md`](owl/components/standing-defect-patrol.md) — adaptive Carbon / Hydrogen / Neon defect-triage standing order
- [`owl/behaviors/two-phase-execution.md`](owl/behaviors/two-phase-execution.md) — synchronous lead-agent `owl/` specification updates followed by asynchronous sub-agent implementation convergence
- [`owl/behaviors/compare-targets.md`](owl/behaviors/compare-targets.md) — compile one program for every target and check that the answers match (specified, not built yet)
- [`owl/constraints.md`](owl/constraints.md) — target priority, MIT licensing, branch protection, and visual README rules

## Audit

```sh
python3 tools/audit.py              # every covered repository, about two minutes
python3 tools/audit.py sel sel2rtl  # only these
```

Prints a dated report of each repository's missing `owl/product.md`, broken relative links, orphan `.md` files, failing CI and open `owl/` gaps. It needs Python 3 and `git`, reads public data without a token, and changes nothing. GitHub allows 60 anonymous API reads an hour and a full run uses about 50, more in busy repositories. Past the limit, CI is listed as unread: name fewer repositories, or wait.

## License

[MIT](LICENSE).
