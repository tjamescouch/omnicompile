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
- [`owl/behaviors/compare-targets.md`](owl/behaviors/compare-targets.md) — compile one program for every target and check that the answers match
- [`owl/constraints.md`](owl/constraints.md) — target priority, MIT licensing, branch protection, and visual README rules

## Compare targets

`tools/compare.py` runs one program on every target and checks that the answers are the same. Take this program, `fit.sel`:

```math
\begin{aligned}
c &= (1.123456789012345,\ 2.5) \\
h(x) &= \sum_{i=0}^{1} (x_i - c_i)^2 + 0.2 \sin x_0 \\
g &= \nabla_x h(x)\,\big|_{x = c} \\
f &= \arg\min_{x \in \mathbb{R}^2} h(x) \\
y &= 2 f
\end{aligned}
```

```
c = [1.123456789012345, 2.5]
h(x) = (+[i: 0..1] (x[i] - c[i])^2) + 0.2 * sin(x[0])
g = '[x] h(x)
    where x = c
f = @[x: [2]] h(x)
y = 2 f
```

```sh
python3 tools/compare.py fit.sel
```

```
compilers: sel cd84f629bc45; sel2metal 15d8b4455138; sel2rtl d4f2ad9adb88
fit.sel, seed 0, on Apple M3 Ultra, Darwin
  same          sel           4 answers, tolerance 1e-10, 1e-07 for f [sel, jax 0.10.2 on cpu]
  same          cpu           4 answers, tolerance 1e-10, 1e-07 for f [cpu-accelerate-f64]
  same          sel compile   4 answers, tolerance bit for bit, 1e-07 for f, 1e-12 for y [its module, jax 0.10.2 on cpu]
  same          cpu-wasm-f64  4 answers, tolerance 1e-10, 1e-07 for f [cpu-wasm-f64]
  same          metal-f32     4 answers, tolerance 0.0002 [metal-f32 (Apple M3 Ultra)]
  same          metal-df64    4 answers, tolerance 1e-10, 1e-07 for f [metal-df64 (Apple M3 Ultra)]
  not run       cuda-f64      this build has no CUDA execution backend (build with CUDA=1 on Linux); use --backend cpu
  not run       cuda-df64     this build has no CUDA execution backend (build with CUDA=1 on Linux); use --backend cpu
  not run       cuda-f32      this build has no CUDA execution backend (build with CUDA=1 on Linux); use --backend cpu
  not run       cuda-tc       this build has no CUDA execution backend (build with CUDA=1 on Linux); use --backend cpu
  not run       webgpu-f32    this build has no WebGPU execution backend (build with WEBGPU=1); use --backend cpu
  refused       verilog       no sidecar, which sets the word format and the error bound
note: a tolerance is a share of max(1, |reference|), so a value much smaller than it is barely tested; Verilog's is absolute
PASS
```

Everything a target owes is written down before it runs: each definition, element, solution, constraint and simulated step. It is `same` only if all of it was compared. If not, it is `unchecked`, the report names what is missing, and the command fails.

Only `same` and `other minimum` count as an answer. A target that is `refused` or `not run` never counts as agreeing, and `--require metal-f32` makes either a failure for that target. A solve that every target agrees has no answer is `no answer`, and the values that rest on it are `unchecked`. A program in which nothing was answered fails. A solve inside an expression has no name to ask a verdict by: it is compared by value only, and a note says where.

```sh
python3 tools/compare.py fit.sel --data in.npz --sidecar chip.json  # with inputs, and Verilog
python3 tools/compare.py --random 200 --seed 1 --jobs 4             # random programs
python3 tools/compare.py --suite ../sel/conformance/suite.json \
    --known tools/known-conformance.txt                             # every shared case
```

`--known` takes a list of differences that do not fail. Each line gives the case, the target, what is reported and why it is listed. A line covers one difference only, and fails once that difference is gone. A line whose case was not in this run is reported as not checked, and does not fail. A verdict is listed with a bound on its objective, such as `f: it reports no answer, objective 0 within 1e-6`, and a crash with its message. The target `all` lists what no build could compare. [`tools/known-conformance.txt`](tools/known-conformance.txt) is the list for the shared cases.

It needs Python 3 with `numpy`, `jax`, `scipy` and `z3-solver`, and checkouts of [`sel`](https://github.com/tjamescouch/sel), [`sel2metal`](https://github.com/tjamescouch/sel2metal) and [`sel2rtl`](https://github.com/tjamescouch/sel2rtl) beside this one, or in `--compilers DIR`. Build `sel2metal` first: `make` for the cpu and Metal targets, and `make WASM=1 EIGEN=DIR build-wasm/sel2metal.js` for WebAssembly, where `DIR` holds `Eigen/Dense`. A build older than its sources, or without its object files beside it to tell, is a failure; `--allow-stale` runs it anyway, and the output says so. Verilog needs Icarus or Verilator, and a sidecar that names a `float_check.register`.

## Audit

```sh
python3 tools/audit.py              # every covered repository, about two minutes
python3 tools/audit.py sel sel2rtl  # only these
```

Prints a dated report of each repository's missing `owl/product.md`, broken relative links, orphan `.md` files, failing CI and open `owl/` gaps. It needs Python 3 and `git`, reads public data without a token, and changes nothing. GitHub allows 60 anonymous API reads an hour and a full run uses about 50, more in busy repositories. Past the limit, CI is listed as unread: name fewer repositories, or wait.

## License

[MIT](LICENSE).
