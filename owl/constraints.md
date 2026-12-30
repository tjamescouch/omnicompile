# constraints

target priority order, repository hygiene, and branch protection rules across omnicompiled repositories.

## target priority order

1. **Tier 1 — Mac First**: Apple Silicon CPU (`Accelerate` `float64`) and Apple Silicon GPU (Metal `f32` and hardware-FMA `df64`).
2. **Tier 2 — CUDA & Linux CPU**: NVIDIA CUDA GPU kernels (`f64`, `df64`, `f32`, `cuda-tc`) and portable Linux x86_64/ARM64 C++20 and Python runners.
3. **Tier 3 — Synthesizable RTL**: IEEE 1364-2005 fixed-point Verilog via `sel2rtl`, bit-exact in `iverilog`, `owaveform`, and `ologic` and proved via `yosys + z3`.
4. **Tier 4 — Every Web-Native Platform**: zero-backend static `https://` apps running WebGPU WGSL, WebGL2 GLSL, WebAssembly, Web Workers, and WebXR.

## repository and branch discipline

the tags below cover the `22` public repositories created since `sel` (2026-12-14), and `owaveform`. [unclear: do these rules reach the older public repositories too? `15` of those `41` have no `owl/product.md` and `19` have no branch rules]

- place a root `owl/product.md` specification in every public repository with zero broken relative links and zero orphan `.md` files under `owl/` [partial: `kindera` and `emergent-inference` have no spec, and only `orobotics` checks its links in CI]
- protect every public repository's default branch (`main`) against deletion and force-pushes, by a ruleset on the default branch
- license every public repository under MIT (`LICENSE`) and lead every `README.md` with visual proof rather than prose walls [partial: `pitchdark` and `emergent-inference` show no picture, and `hf2sel` leads with a diagram, not a result]
