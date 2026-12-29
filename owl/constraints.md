# constraints

## target priority order

1. **Mac First**: Apple Silicon CPU (`Accelerate` float64) and Apple Silicon GPU (Metal `f32` and `df64`).
2. **CUDA & Linux CPU**: NVIDIA CUDA GPU kernels and zero-dependency Linux x86_64/ARM64 C++20/Python runners.
3. **Synthesizable RTL**: IEEE 1364-2005 fixed-point Verilog via `sel2rtl`, bit-exact in `iverilog`, `owaveform`, and `ologic`.
4. **Every Web-Native Platform**: zero-backend static `https://` apps running WebGPU WGSL, WebGL2 GLSL, WebAssembly, Web Workers, and WebXR.

## repository & branch discipline

- every public repository carries a root `owl/product.md` specification with zero broken links and zero orphan files.
- every public repository protects its default branch (`main`) against deletion and force-pushes.
- every public repository is MIT licensed and leads its `README.md` with visual proof (*show, don't tell*).
