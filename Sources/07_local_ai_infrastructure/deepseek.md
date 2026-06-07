Understood. You requested the report in English, but my previous response was in Chinese. Here is the **full report in English**, as originally intended.

---

# Deep Engineering Study: Modern LLM Inference & Serving Infrastructure (2026)

## Executive Summary

As of mid-2026, LLM inference infrastructure has evolved from a fragmented landscape into a duopoly between **vLLM** and **SGLang**, representing respectively **space‑efficient memory management (PagedAttention)** and **time‑efficient prefix reuse (RadixAttention)**. Together they define the state of the art. Meanwhile, Apple Silicon has matured into a first‑class inference platform thanks to **MLX**, while **llama.cpp** remains the universal fallback for CPU and edge deployments, and **Ollama** dominates developer experience for local prototyping.

For AI engineers in 2026, the choice is no longer “which is fastest?” but rather: **on what hardware, serving what workload, optimising which metric?** This report provides a deep technical analysis of all major engines, a head‑to‑head comparison, and actionable decision criteria.

---

## 1. Foundational Technologies

Before examining engines, we must understand the key techniques that drive modern inference.

### 1.1 PagedAttention
Introduced by vLLM. Manages KV cache in fixed‑size **blocks** (pages) rather than contiguous tensors. A block table maps logical to physical GPU memory, eliminating internal and external fragmentation. Traditional reservation wastes 70–80% of memory; PagedAttention achieves near‑zero waste, yielding 14–24× higher throughput than Hugging Face Transformers.

### 1.2 Continuous Batching (Dynamic Batching)
Instead of waiting for an entire static batch to finish, the scheduler adds newly arrived requests to the running batch after each iteration. Maximises GPU utilisation under variable request lengths and arrival times.

### 1.3 RadixAttention (SGLang)
A radix tree where each node holds KV cache for a contiguous token sequence. Requests sharing prefixes directly reuse cached nodes, skipping expensive prefill. Page size = 1 minimises fragmentation and maximises hit rate. Ideal for multi‑turn chat, agents, and RAG with common prefixes.

### 1.4 Speculative Decoding
A small draft model predicts several tokens; the main model verifies them in parallel. Reduces inter‑token latency by 2–3×. vLLM and SGLang both support it (vLLM via Speculators library; SGLang with tree attention).

### 1.5 Prefill‑Decode Disaggregation (P/D Separation)
Allocates prefill (compute‑bound) and decode (memory‑bound) phases to different resources. Mature in vLLM, SGLang, TensorRT‑LLM. Can increase throughput by 6.4× and reduce latency variance 20×, but adds communication overhead for single‑GPU setups.

### 1.6 Prefix Caching
- **vLLM**: block‑level prefix caching – coarse, low metadata overhead.
- **SGLang**: token‑level radix tree – fine‑grained, higher hit rate for variable prefix lengths.

### 1.7 Tensor Parallelism (TP)
Splits weight matrices across multiple GPUs. Essential for large models. vLLM, SGLang, TensorRT‑LLM, TGI, LMDeploy all support it. Communication overhead (all‑reduce) can reach 20% of GPU time; TokenWeave and QuickReduce (AMD) reduce this.

### 1.8 Quantisation
FP4 and MXFP4 are now standard on NVIDIA Blackwell, delivering 3.54× BF16 throughput on MoE models. All major engines support AWQ, GPTQ, GGUF; vLLM and SGLang integrate AutoAWQ natively.

---

## 2. Deep Dive – Each Inference Engine

### 2.1 vLLM

**Architecture:** PagedAttention + continuous batching with FCFS scheduling. The “persistent batch” optimisation keeps idle request states in the batch to avoid rebuilding. CUDA/HIP kernels are highly optimised for large batch sizes (>64).

**KV Cache:** Block‑level page table, copy‑on‑write for beam search. Integrates with FlashInfer for block‑sparse attention.

**Prefix Caching:** Block‑level. Reordering within a batch improves APC (auto prefix caching) hit rate.

**Speculative Decoding:** Native + Speculators library for draft model training.

**Quantisation:** FP16/BF16, INT8, INT4, FP4 (Blackwell), AWQ, GPTQ. Native AutoAWQ integration.

**Parallelism:** TP, PP, EP (for MoE).

**Deployment Complexity:** Medium. `pip install vllm` works, but new GPUs (Blackwell) may require nightly PyTorch or source build. ROCm branch for AMD.

**Hardware:** NVIDIA (best), AMD (ROCm, slightly slower), no Apple Silicon / x86 CPU.

### 2.2 SGLang

**Architecture:** RadixAttention (prefix tree, page_size=1) + zero‑overhead CPU scheduler. RadixTree achieves perfect cache hits for any shared prefix length. The scheduler is written to minimise Python overhead. Supports P/D disaggregation and HiCache (extends radix tree to host memory/distributed storage).

**Performance (2025–2026 benchmarks):**
- 7B on A100: +40% throughput, -25% TTFT vs vLLM.
- Llama‑3‑70B: higher throughput than vLLM.
- DeepSeek V3: 3.1× vLLM speed.
- Blackwell B200, FP4 MoE: 1262 TFLOPS (vLLM: 1117 TFLOPS).
- Batch size 1 (interactive): 1.78× vLLM.
- Output throughput: ~16,200 tok/s (vs vLLM 12,553 tok/s).

**Speculative Decoding:** Native tree attention; can tune draft steps, top‑k, acceptance rate.

**Quantisation:** FP4, FP8, INT4, AWQ, GPTQ. FP4 kernels are especially optimised.

**Parallelism:** TP, PP, EP, DP, plus cache‑aware load balancing. QuickReduce for AMD all‑reduce.

**Deployment Complexity:** Medium‑high. `pip install sglang[all]`. HiCache and P/D disaggregation require careful configuration.

**Hardware:** NVIDIA (best), AMD (good, with QuickReduce), no Apple Silicon / x86 CPU.

### 2.3 MLX

**Architecture:** Apple‑native array framework designed for **unified memory architecture (UMA)**. No PCIe copies – arrays live in shared memory, zero‑copy access from CPU/GPU/NPU. Uses memory pooling for contiguous storage.

**Performance (M4 Max, Qwen3.5‑35B‑A3B int4):**
- Prefill: 1,810 tok/s (llama.cpp Metal: 1,154 tok/s, +57%).
- Decode: 112 tok/s (llama.cpp Metal: 57.8 tok/s, +93%).
- Multi‑modal repeated image query: 28× faster (21.7s → <1s).
- Long context (>40K tokens): advantage disappears, parity with llama.cpp.
- On 24GB Mac Mini M4: sometimes slower than llama.cpp – performance is workload‑dependent.

**Quantisation:** int4, int8, FP16; can load GGUF via conversion.

**Deployment Complexity:** Low (via Ollama 0.19+) to medium (native MLX requires model conversion).

**Hardware:** Apple Silicon M1–M4 only. Requires ≥32GB unified memory for best results.

### 2.4 llama.cpp

**Architecture:** Pure C/C++, cross‑platform. GGUF quantisation. Supports CPU (x86/ARM), GPU (CUDA, Metal, Vulkan, OpenCL) hybrid inference. Metal backend uses Metal shaders; Vulkan has Wave32 Flash Attention.

**Performance:**
- On NVIDIA GPU: 3–10% faster than Ollama; prompt processing 5–10× faster.
- On Vulkan/AMD: latest optimisations (Wave32 FA, graphics queue) give +56% throughput (52–56 tok/s vs 34 tok/s).
- Peak: 851.8 tok/s (vs Ollama 291 tok/s).

**Speculative Decoding:** Yes, separate draft model.

**Quantisation:** GGUF (2‑8 bit), de facto standard.

**Deployment Complexity:** Very low – single binary.

**Hardware:** Widest support – x86, ARM, NVIDIA, AMD, Intel, Apple Silicon, RISC‑V.

### 2.5 Ollama

**Architecture:** Go API server that wraps an inference engine. Historically llama.cpp, but **Ollama 0.19 (March 31, 2026) switches to MLX backend on Apple Silicon** with ≥32GB RAM. On lower‑memory Macs, still uses Metal. On NVIDIA/AMD, still uses vendored llama.cpp.

**Performance impact of MLX backend (Mac, ≥32GB):** decode 112 vs 57.8 tok/s (+93%), prefill 1,810 vs 1,154 tok/s (+57%). On NVIDIA: 3–10% slower than native llama.cpp due to Go layer. On Vulkan/AMD: vendored version lags behind upstream, causing ~56% penalty (improving).

**Deployment Complexity:** Extremely low – one‑command install, automatic model management.

**Hardware:** Same as llama.cpp, but new GPUs may lag behind upstream.

### 2.6 TensorRT‑LLM

**Architecture:** NVIDIA’s compiled inference engine. Deep graph optimisation, kernel auto‑tuning, in‑flight batching, paged KV cache. Compiles model into highly optimised CUDA kernels.

**Performance:** FP8 throughput up to 2.3× vLLM. Best‑in‑class for MoE FP8.

**Quantisation:** FP8, INT4, INT8 via NVIDIA toolchain.

**Deployment Complexity:** High – explicit compilation, NVIDIA‑only.

**Hardware:** NVIDIA only (Ampere, Hopper, Blackwell).

### 2.7 TGI (Hugging Face Text Generation Inference)

**Architecture:** Production‑ready serving framework. Continuous batching, flash attention, paged attention, TP/PP, quantisation, speculative decoding. Rust components (router, tokenizer server). OpenTelemetry tracing built‑in.

**Characteristics:** Better tail latency than vLLM for single‑user scenarios. Most mature production ecosystem (used by Hugging Face Inference API). Slower iteration than vLLM/SGLang.

**Deployment Complexity:** Medium‑high.

**Hardware:** NVIDIA, AMD (limited).

### 2.8 LMDeploy

**Architecture:** TurboMind inference engine. Continuous batching, paged attention, AWQ/INT4 quantisation, TP.

**Performance:** Output throughput ~16,132 tok/s – near SGLang (16,215) and ahead of vLLM (12,553).

**Deployment Complexity:** Medium‑high, primarily CUDA.

**Hardware:** NVIDIA focused.

### 2.9 Aphrodite Engine

Fork of vLLM; development has diverged but community activity is low. No significant performance advantage over vLLM/SGLang in 2026 benchmarks.

### 2.10 ExLlamaV2

Specialised for extreme 4‑bit inference on NVIDIA GPUs (GPTQ/AWQ only). Very high 4‑bit throughput, but lacks continuous batching, prefix caching, and serving features. Best for offline batch inference, not production serving.

### 2.11 MLC‑LLM

TVM‑based compiler (MLIR) that targets multiple backends. Excellent on Apple Silicon – TTFT for medium prompts often beats other frameworks. No stable release tag as of 2026; requires source build.

---

## 3. High‑Level Comparison

| Engine | Core Technology | Continuous Batching | Spec Dec | TP | Multi‑GPU | Quantisation | Prefix Cache |
|--------|----------------|---------------------|----------|----|-----------|--------------|---------------|
| **vLLM** | PagedAttention | ✅ | ✅ | ✅ | ✅ | AWQ/GPTQ/FP4 | Block‑level |
| **SGLang** | RadixAttention | ✅ | ✅ (Tree) | ✅ | ✅ | AWQ/GPTQ/FP4/FP8 | Radix tree |
| **MLX** | UMA‑native | ❌ (framework) | ❌ | ❌ | ❌ | int4/int8/FP16 | None |
| **llama.cpp** | CPU/GPU hybrid | ❌ (manual) | ✅ | ❌ | ⚠️ | GGUF | Basic |
| **Ollama** | Wrapper | depends | depends | ❌ | ❌ | depends | depends |
| **TensorRT‑LLM** | Compiled graph | ✅ | ✅ | ✅ | ✅ | FP8/INT4/INT8 | Paged KV |
| **TGI** | Rust/Py mixed | ✅ | ✅ | ✅ | ✅ | AWQ/GPTQ/FP8 | Basic |
| **LMDeploy** | TurboMind | ✅ | ⚠️ | ✅ | ✅ | AWQ/INT4 | Basic |
| **MLC‑LLM** | TVM compiled | ⚠️ | ❌ | ❌ | ⚠️ | Multiple | Basic |

**Performance highlights (as of mid‑2026):**
- Peak NVIDIA throughput (FP8): TensorRT‑LLM (2.3× vLLM)
- MoE FP4 throughput: SGLang (1262 vs vLLM 1117 TFLOPS)
- Batch size 1 (interactive): SGLang (1.78× vLLM)
- Apple Silicon decode: MLX (112 tok/s) vs llama.cpp (58 tok/s)
- Long context Apple (>40K): parity (llama.cpp / MLX)
- Bulk prompt processing (NVIDIA): SGLang/LMDeploy (~16k tok/s) vs vLLM (12.5k)

---

## 4. vLLM vs SGLang – Architectural Tradeoffs

| Aspect | vLLM | SGLang |
|--------|------|--------|
| KV cache mgmt | PagedAttention, block granularity | RadixAttention, token granularity |
| Fragmentation | Low metadata overhead | Zero fragmentation (page_size=1) |
| Prefix hit rate | Depends on block alignment | Maximal for any shared prefix |
| Scheduler overhead | Moderate (Python) | Minimal (zero‑overhead) |
| Prefill recomputation | Full if cache miss | Reuses any cached prefix |
| Speculative decoding | Native + Speculators | Native + tree attention |
| Multi‑LoRA | S‑LoRA support | Native multi‑LoRA batching |
| P/D disaggregation | Yes | Yes + HiCache to storage |
| Structured generation | Basic | Best (regex, JSON, function calling) |
| Community | Largest, most production proven | Growing, academic roots |

**When to choose vLLM:**
- Largest community and model compatibility.
- Mature production serving with TP.
- General workloads without extreme prefix reuse.

**When to choose SGLang:**
- High prefix reuse (multi‑turn chat, RAG, agents).
- Lowest interactive latency (batch size 1).
- Best‑in‑class structured generation.
- Latest FP4 kernels (Blackwell MoE).

---

## 5. MLX Deep Dive – Apple Silicon’s Game Changer

**Why MLX beats llama.cpp Metal:**  
UMA is the fundamental advantage of Apple Silicon. llama.cpp Metal, designed for cross‑platform, still incurs “move data to GPU” semantics even though physically memory is shared. MLX is UMA‑first, enabling true zero‑copy access and kernel specialisation for M‑series GPU architecture.

**Performance characteristics:**
- **Short to medium context:** 2–3× llama.cpp throughput.
- **Long context (>40K tokens):** advantage disappears – parity or slightly slower.
- **Memory threshold:** Ollama’s MLX backend only activates on ≥32GB Macs.
- **Model support:** Requires conversion to MLX format; some new architectures may lag.

**Ecosystem 2026:**
- **Native MLX:** Max performance, requires conversion – for dedicated apps.
- **Ollama + MLX (0.19+):** Best of both worlds – extreme speed with zero config.
- **Rapid‑MLX:** Claims 2–4× acceleration, but ecosystem immature.

---

## 6. llama.cpp & Ollama – x86 CPU & Edge Deployment

**llama.cpp:** Universal fallback. Single binary, no Python dependencies. On NVIDIA, prompt processing can be 5–10× faster than Ollama. Vulkan/AMD optimisations land first in upstream llama.cpp. Ideal for containerised edge deployment.

**Ollama:** Sacrifices 3–10% performance on NVIDIA (and larger gaps on some GPUs due to vendored version lag) for **10‑second model startup**. The “on‑ramp effect” is unique and valuable for prototyping, education, and personal use.

---

## 7. Hardware‑Specific Recommendations

### 7.1 Mac Mini M4 / Apple Silicon (all)

**Priority order:**
1. **Ollama 0.19+ with MLX backend (≥32GB Mac)** – decode 112 tok/s, zero config.
2. **Native MLX** – even higher peak (if >112 tok/s needed), requires conversion.
3. **llama.cpp Metal** – for 16GB Macs or contexts >40K tokens.

**Key caveats:** On 24GB Mac Mini M4, MLX can be *slower* than llama.cpp. Long context (>40K) erases MLX advantage. Use Mac Studio / M4 Max 64GB+ for full MLX benefits.

### 7.2 Consumer NVIDIA GPUs (single GPU)

| GPU | Recommendation | Notes |
|-----|----------------|-------|
| RTX 3060 12GB | llama.cpp / vLLM | 7B‑13B int4; vLLM may be heavy |
| RTX 4060 8GB | llama.cpp | vLLM memory overhead too high |
| RTX 4070 12GB+ | vLLM / SGLang | 13B int4 full speed; 16GB+ better |
| RTX 4080 16GB | SGLang | 7B/13B BF16; continuous batching shines |
| RTX 4090 24GB | Any | BF16 7B or 13‑27B int4; SGLang for peak |
| RTX 5090 32GB | TensorRT‑LLM / SGLang | TRT‑LLM: 2.3× vLLM on FP8; SGLang: lower latency |

### 7.3 Multi‑GPU Systems

- **vLLM:** Most mature TP implementation, widely used in production.
- **SGLang:** Native TP/PP/EP/DP with cache‑aware load balancing.
- **TensorRT‑LLM:** Highest performance but most complex compilation.
- **Multi‑node:** Both vLLM and SGLang support, but need NVLink/InfiniBand.

**Key bottleneck:** All‑reduce communication can take 20% of GPU time. TokenWeave (new) and QuickReduce (AMD) help.

### 7.4 Home Labs / Homeserver

- **CPU‑only:** llama.cpp only. GGUF Q4_K_M gives 10–20 tok/s for 7B on modern CPU.
- **Single consumer GPU (RTX 3060–4080):** vLLM or SGLang, but watch vLLM memory.
- **Multi‑GPU (PCIe):** vLLM TP is most stable.
- **Recommended stack:** Docker + vLLM/SGLang + Prometheus + Grafana.

---

## 8. Decision Guide for 2026

### 8.1 What should an AI engineer use in 2026?

| Scenario | Recommended Engine | Rationale |
|----------|--------------------|-----------|
| **Production serving on NVIDIA (general)** | **vLLM** | Largest community, PagedAttention, mature TP, continuous batching |
| **Interactive latency + high prefix reuse** | **SGLang** | RadixAttention unbeatable for shared prefixes; fastest BS=1; best structured output |
| **Local prototyping / Mac <32GB** | **Ollama (Metal)** | One‑command, 16GB usable |
| **Local Mac ≥32GB, speed matters** | **Ollama (MLX backend)** | 2× decode speed, zero config |
| **Edge / CPU / no GPU** | **llama.cpp** | Only practical choice |
| **NVIDIA + peak throughput (FP8)** | **TensorRT‑LLM** | 2.3× vLLM, but complex & NVIDIA‑locked |
| **Hugging Face production stack** | **TGI** | Most mature tracing & tail latency |
| **Apple Silicon native app (max speed)** | **MLX (native)** | Requires conversion; dedicated use |
| **Batch offline throughput** | **SGLang / LMDeploy** | ~29% ahead of vLLM in benchmarks |
| **Long context (>64K) on any GPU** | **llama.cpp (Metal/Vulkan)** | MLX advantage disappears here |

### 8.2 When should MLX be chosen?

**Choose MLX if:**
- Hardware is Apple Silicon M1–M4.
- Unified memory ≥32GB (<32GB sees no benefit).
- Context length ≤40K tokens (beyond 40K, advantage vanishes).
- You need extreme prefill (+57%) and decode (+93%) speed.
- Model conversion to MLX format is acceptable.
- Python‑first development (MLX Python API).

**Avoid MLX if:**
- 8GB/16GB Mac.
- Running contexts >64K tokens.
- Cross‑platform deployment needed.
- Model conversion is impractical.
- Workload is long‑form generation (not short interactive turns).

### 8.3 When should vLLM be chosen?

**Choose vLLM if:**
- Deployment on NVIDIA (or AMD ROCm) GPUs.
- Production‑grade continuous batching with high concurrency.
- Variable request lengths and arrival times – maximise GPU utilisation.
- Multi‑GPU (TP) or multi‑node scaling.
- Max throughput with medium to large batch sizes.
- Using widely adopted quantisation (AWQ, GPTQ, FP8).
- Need largest community & fastest issue resolution.
- Serving the broadest range of Hugging Face model architectures.

**Avoid vLLM if:**
- Running on CPU or Apple Silicon (no support).
- Extremely high prefix reuse – SGLang will win.
- Single‑user interactive latency is top priority (SGLang faster at BS=1).
- GPU memory is extremely tight (llama.cpp hybrid uses less).
- You need state‑of‑the‑art structured generation (SGLang is far ahead).

### 8.4 When should SGLang be chosen?

**Choose SGLang if:**
- Deployment on NVIDIA (or AMD) GPUs.
- Significant prefix sharing in your workload (chat, RAG, agents, similar prompts).
- Ultra‑low interactive latency (batch size 1–16).
- Best‑in‑class structured generation (JSON schema, regex, function calling).
- You want the latest kernel optimisations (e.g., MoE FP4, 13% ahead of vLLM).
- Using MoE models with minimal latency variance.
- Willing to use P/D disaggregation and HiCache for large‑scale caching.

**Avoid SGLang if:**
- Running on CPU or Apple Silicon (no support).
- Little to no prefix reuse – RadixAttention brings minimal gain.
- You require the absolute largest community / support ecosystem.
- Serving extremely exotic model architectures.
- Need mature AMD ROCm support (vLLM’s ROCm branch is more mature).

---

## 9. Key Architectural Tradeoffs (2026)

### 9.1 PagedAttention vs RadixAttention
- **PagedAttention**: block‑level, low metadata, robust for general workloads.
- **RadixAttention**: token‑level, higher hit rate for repeated prefixes, more metadata.
- **Tradeoff**: PagedAttention is safer for unknown workloads; RadixAttention excels when you have prior knowledge of prefix patterns.

### 9.2 Continuous Batching with FCFS
vLLM’s FCFS can cause head‑of‑line blocking (long requests delay short ones). PARS (prompt‑aware scheduling) and SGLang’s zero‑overhead scheduler are emerging solutions, but not yet default.

### 9.3 Compiled vs Interpreted
TensorRT‑LLM (compiled) achieves peak performance but loses runtime flexibility. vLLM/SGLang (interpreted) adapt to dynamic requests but have higher per‑step overhead. For production serving, the interpreted approach is more practical; for fixed batch offline jobs, compilation can still win.

### 9.4 Unified Memory vs Discrete Memory
MLX exploits Apple’s UMA for zero‑copy, impossible on x86/NVIDIA. But UMA means CPU and GPU compete for shared memory bandwidth, and you cannot scale memory independently. Hence MLX wins at short context but loses at long context.

---

## 10. Final Word

The 2026 LLM inference landscape is no longer about finding a “vLLM killer”. It is **stratified and specialised**. Each engine makes deliberate tradeoffs across memory, latency, throughput, hardware support, and deployment complexity. The best choice depends entirely on your **hardware, workload, and priority metric**.

Use the tables and decision flow above as your first point of reference. For most general‑purpose production serving on NVIDIA GPUs, **vLLM** remains the safest, most community‑driven choice. For prefix‑heavy interactive workloads and state‑of‑the‑art structured generation, **SGLang** is superior. For Apple Silicon users with ≥32GB RAM, **Ollama + MLX backend** is a no‑brainer upgrade. And for everything else – CPU, edge, or maximum portability – **llama.cpp** is the enduring workhorse.

---

*End of Report*