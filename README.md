# Hi, I'm coder12145

**GPU Kernel & LLM Systems Engineer** — OpenAI Triton, PyTorch/CUDA optimization, roofline profiling, and cloud inference cost reduction.

I focus on turning memory-bound AI bottlenecks into measurable speedups, lower peak VRAM, and cheaper `$/1M-token` serving bills on real hardware (NVIDIA L4 / T4 / A100).

---

### Featured Projects

#### 1. [`triton-l4-benchmarks`](https://github.com/coder12145/triton-l4-benchmarks)
**7 fused OpenAI Triton LLM kernels** (fwd + bwd) with automated parity checks, cold-L2 roofline profiling, CUDA-Graph L2-cache cliff sweeps, and an end-to-end Llama-3-8B decoder layer benchmark on **NVIDIA L4 (FP16, 48 MB L2)**:
- **`20 / 20` numerical parity & backward gradchecks PASSED** (`Linear+CE` loss err `9.54e-07`, bit-exact `0.000e+00` on 2D-tiled GQA RoPE)
- **`11.44×` faster RMSNorm** (`91.0%` DRAM roofline) & **`1.17×` faster than `torch.compile`** on Row Softmax (`92.0%` roofline)
- **`2,311.7 GB/s` (`2.31 TB/s`) peak L2-cache bandwidth** via CUDA-Graph SwiGLU (**`5.47×`** at the 48 MB L2 cliff)
- **`80.5%` flat `O(1)` VRAM saved** on Llama-3 128K-vocab chunked `Linear + Cross-Entropy` (`5.87 GB → 1.15 GB`, **`1.02×` faster**)
- **`6.87×` lower non-GEMM overhead** on an end-to-end Llama-3-8B layer (`20.70 ms → 18.16 ms`)

#### 2. [`l4-llm-serving-cost-bench`](https://github.com/coder12145/l4-llm-serving-cost-bench)
Real-world **`Qwen2.5-7B-Instruct`** serving cost & throughput suite on **NVIDIA L4 (`$0.70/hr`)** — comparing naive HF Eager FP16 vs SDPA FlashAttention, dynamic batching, and 4-bit NF4 quantization:
- **`33.16×` throughput** (`16.4 → 544.2 tok/s`) & **`97.0%` lower serving cost** (**`$11.85 → $0.36` / 1M output tokens**, `$1,185/mo → $36/mo` at 100M tok/mo)
- **Pareto sweet spot (`NF4, B=16`):** **`235.0 tok/s` (`$0.83/1M`)**, **`5.98 GB` VRAM**, and **`17.6 tok/s/user`** (faster than FP16 `B=1`!)

#### 3. [`MicroPack VN`](https://micro-pack-vn.netlify.app/) *(Live Web App)*
Public 2D sheet-cutting and nesting optimization web tool designed to minimize material waste for industrial board cutting (`2440×1220 mm`).

---

### Core Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Triton](https://img.shields.io/badge/OpenAI%20Triton-58a6ff?style=flat-square)
![CUDA](https://img.shields.io/badge/CUDA%20%2F%20NVIDIA%20L4-76B900?style=flat-square&logo=nvidia&logoColor=white)

---

### Available For
- **PyTorch / Triton GPU Speedup & VRAM Audits** — eliminating bottlenecks, reducing OOM risk, and lowering cloud GPU spend (`L4` / `A10G` / `4090` / `A100`).
- Open to technical discussions, benchmarks, and freelance optimization work.
