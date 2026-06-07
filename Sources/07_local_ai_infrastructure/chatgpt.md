# 07 Local Ai Infrastructure - Chatgpt Research

> [!NOTE]
> This file is dedicated to research from Chatgpt regarding 07 Local Ai Infrastructure.

## Research Focus & Requirements
Research:
- MLX
- vLLM
- SGLang
- Ollama
- llama.cpp
- TensorRT-LLM
- TGI

Compare:
- serving architecture
- batching
- KV cache management
- throughput
- latency
- hardware compatibility

Focus on:
- Mac Mini M4
- Consumer GPUs
- Home lab deployments

## Research Content
<!-- Insert generated research content here -->
# Local AI Inference Frameworks Comparison

**Executive Summary:** Among local LLM-serving frameworks, each has distinct strengths. **MLX** (Apple’s Metal/Neural Engine backend) excels on Mac hardware (M1–M4) with high memory efficiency. It offers a built‑in HTTP server (mlx-lm) and community variants (Rapid-MLX, vLLM-MLX) that add batching. However, MLX’s full-input prefill means short prompts incur overhead. **vLLM** is a GPU‑only (CUDA/HIP) Python server designed for ultra-high throughput via *continuous batching* and prefix caching. It easily saturates modern GPUs (e.g. thousands of tokens/sec on an 8B model) but has no Apple MPS or CPU fallback. **SGLang** is a similarly high-throughput engine (Python backend) with advanced scheduling. It supports NVIDIA and AMD GPUs, multi‑GPU/distributed inference, and even emerging Apple Metal support (via MLX). Benchmarks show SGLang matching or exceeding TensorRT-LLM speeds and often doubling vLLM on large models. **Ollama** is a Go-based CLI/HTTP wrapper for llama.cpp (or MLX) that prioritises ease of use. It runs on Linux/Windows/macOS (including Apple Silicon and AMD), supports quantized GGUF models, and requires minimal setup. Its throughput is modest (on an M4 Pro it managed ~43 tok/s on a 30B model vs 130 tok/s for MLX). **llama.cpp** is a baseline C++ engine (with many backends) that can run on CPU, Metal, CUDA, etc.. It provides a light-weight CLI and an OpenAI-compatible HTTP server (`llama-server`, up to 4 concurrent requests). Being general-purpose, its per‑token speed is slower (especially on CPU), but it runs virtually anywhere and serves as a reliable fallback. **TensorRT-LLM** is NVIDIA’s TensorRT-based library for LLM inference (typically via Triton). It yields the highest throughput on Nvidia GPUs (often matching SGLang) and has excellent latency in online settings. It supports Triton’s dynamic batching, multi-instance GPUs (MIG), and a KV-cache for prefixes, but works *only* on NVIDIA hardware. **HuggingFace TGI** (Text-Generation-Inference) is a Rust+Python server that splits into a Rust “router” (HTTP/gRPC frontend) and Python “model server” (inference backend). It does continuous dynamic batching, supports multiple backends (NV, AMD, AWS Trainium, etc.), and in v3 has highly efficient caching and chunking. TGI v3 benchmarks show *order-of-magnitude* speedups vs vLLM (13× with prefix caching, up to 30× without), and it can ingest huge contexts (e.g. 30k tokens on a single 24GB GPU vs ~10k for vLLM). Its complexity (two processes, many config flags) is higher, but it auto-tunes well and suits multi-GPU clusters.

Below we analyse each system in detail.

## MLX (Apple Silicon)

- **Architecture:** MLX is Apple’s native LLM inference framework, optimized for Mac CPU/GPU/Neural Engine with *unified memory*. The official tool **mlx-lm** is a Python wrapper that can run as an OpenAI-compatible HTTP server. The ecosystem includes community variants: **Rapid-MLX** (Ollama-like CLI) and **vLLM-MLX**, which add continuous batching. MLX offloads tensor ops directly to Metal, eliminating host-GPU copies. Model files are loaded directly (weights in unified RAM). 

- **Batching:** MLX’s core execution (mlx-lm) does *not* do dynamic batching – each request is handled individually (full context prefill). However, third-party tools use MLX with batching: vLLM-MLX adds **continuous batching** (e.g. 3.4× throughput with 5 concurrent requests), and LMStudio’s mlx-engine supports batching. On its own, MLX uses *full-prefill* (no sliding-window), so short prompts pay a decoding overhead. There is no built-in “max batch size” setting in mlx-lm.

- **KV-Cache:** MLX does a full prefill, so it does not cache token prefixes between requests. That is, it recomputes attention on all past tokens each time. Some community projects have added persistence: “oMLX” (a coding-agent variant) writes the KV cache to SSD for repeated contexts, reducing first-response times from 30–90 s to ~1–3 s on long prompts. By default, MLX’s KV cache resides in unified RAM along with weights. MLX’s unified-memory design reduces the overall memory footprint: for example, a 30B model’s working set on MLX is ~13% smaller than a GGUF run (34.7 GB vs 40 GB).

- **Throughput:** On Apple hardware, MLX dramatically outperforms older engines. In one benchmark on a Mac mini M4 Pro (64GB RAM) with a 30B Llama‐type model, MLX achieved **~130 tokens/sec** during generation (decode only), versus only ~43 tokens/sec using Ollama/llama.cpp (about 3× faster). Even on larger 35B models, MLX held ~130 tok/s on an M4 Max (128GB). In practice this means MLX is currently the fastest option on Mac for long-output tasks. (By contrast, on NVIDIA A100 or H100 GPUs, other engines deliver several times higher throughput than MLX on an M5 Mac.)

- **Latency:** Cold-start latency (time to first token) can be high for short prompts, since MLX must prefill the entire input (no sliding cache). Once warmed up, per-token latency is low thanks to hardware acceleration. Caching repeated prefixes (via oMLX’s SSD cache) can cut response times drastically. (For example, in long dialogue scenarios TGI’s benchmarking showed MLX-based strategies answering in ~2 s vs ~27 s for vLLM, though that was using MLX with caching.) Tail latency is generally stable if requests come one at a time; adding concurrency without batching simply runs MLX multiple times in parallel.

- **Hardware:** MLX runs **only on Apple Silicon** (M1/M2/M3/M4) under macOS. It exploits Metal 4 and new Neural Engine (4th-gen NPU) acceleration. There is no native Linux/Windows version for production (a CUDA backend exists but is research-grade only). MLX benefits from the unified memory of Apple chips; on Mac Mini (M4), large models can be loaded if DRAM is sufficient (e.g. 64–128GB for ~30–35B models). Consumer GPUs (NVIDIA/AMD) and Windows PCs are not supported by MLX. 

- **Deployment & Tuning:** MLX-lm is installed via `pip`. It provides limited runtime flags (mostly model and inference args). Complex setups (multi-device parallelism, persistent KV) require using third‑party wrappers. Memory requirements are high: nearly the full model (e.g. 30–40 GB per 30B) plus KV cache. Performance tuning is minimal – users rely on the Apple runtime. In practice, **MLX is recommended on Macs for long-form generation**: it unlocks Apple GPU/NPU acceleration. For short-turn chat on Mac, llama.cpp (via Ollama) may still be more stable since MLX prefill overhead can dominate. 

## vLLM

- **Architecture:** vLLM is a Python-based inference server focused on high throughput. It exposes an **OpenAI-compatible HTTP/gRPC API** (with clients in Python/Go/etc.), and can run as a standalone daemon. Internally, a vLLM server is single-process: one thread usually fills the model (prefill) while others do decode; it uses asynchronous scheduling to maximize GPU utilization. It supports multi-node distributed inference (tensor/pipeline parallelism across GPUs). There is no separate “router” – everything runs in one service.

- **Batching:** Its standout feature is **continuous (dynamic) batching**. Incoming requests are queued and merged into batches whenever possible. vLLM also uses *chunked prefill* (splitting long requests) and *prefix caching* (PagedAttention) to boost reuse. Batch sizes adapt to demand and GPU memory. There is no fixed “max batch size” – the system aims to fill the GPU but respects RAM limits. vLLM can serve streaming outputs or finish entire batches first. In practice, it achieves near-constant high utilization under concurrency.

- **KV-cache:** vLLM implements **PagedAttention**: it carefully shards/stores the attention key/value tensors to keep memory usage manageable. It caches keys/values for each prefix chunk so that overlapping prefixes (e.g. system prompt) are reused across requests. No external persistence is used – KV stays on GPU until the model instance is shut down. There is no eviction of KV (other than contextual truncation to fit GPU memory). vLLM’s cache mechanism requires GPU availability (there’s no host fallback of KV cache).

- **Throughput:** Very high on supported GPUs. In benchmarks, vLLM sustains **thousands of tokens/sec** on moderate models: e.g. on a single A100 it can reach ~5,000 tok/s on an 8B model. In multi-GPU settings it scales well; however, in one comparison SGLang reported it was outperformed by up to 3.1× on a 70B model (implying ~3–4k tok/s for vLLM vs >10k for SGLang). vLLM’s efficient kernels (including FP8 support) and continuous batching maximize throughput, making it a leader for GPU-centric inference. 

- **Latency:** Under steady load, vLLM delivers low per-request latency. Its scheduler pipelines tokens across requests. However, at high request rates its tail latency rises (requests queue up); in one test latencies increased significantly beyond ~10 RPS. Cold-start latency includes loading the model into GPU memory (seconds to minutes depending on model size). Once loaded, new prompt tokens incur minimal overhead aside from batch scheduling. Without prefix caching on first-run, initial queries on long context can be slow; with caching enabled, later responses are much faster.

- **Hardware:** vLLM **requires a GPU**. It supports NVIDIA CUDA and (recently) AMD GPUs. It does *not* support Apple MPS/Metal or CPU-only inference. In practice, users run it on Linux servers with one or more GPUs. On a home lab Mac Mini M4, vLLM has no GPU to use, so it effectively can’t run the optimized code – only perhaps CPU (which vLLM does not currently support). Standard desktops with RTX 30/40 series or high-end cards are ideal. It runs on x86 or ARM Linux (with appropriate PyTorch). 

- **Deployment & Tuning:** vLLM is installed via `pip` or Docker. It offers many command-line options (e.g. number of threads, prefix-caching on/off, tensor parallel size). For multiple GPUs, vLLM can launch tensor/pipeline-parallel shards automatically. Resource needs are high: each GPU must hold its share of model weights plus KV, so e.g. a 70B model on 8 GPUs needs ~8–10 GB each (with FP8). Tuning tips: enable prefix caching and chunking for long contexts; set `--tensor-parallel N` for multi-GPU; monitor GPU utilization to adjust concurrency. It exposes metrics and logs for throughput. Overall, vLLM suits single-GPU enthusiasts who want maximum speed and have CUDA hardware (and can tolerate the complexity of GPU setup).

## SGLang

- **Architecture:** SGLang (by LMSYS) is a Python engine with a sophisticated scheduler. You start it with `python -m sglang.launch_server …` (or via Docker/Kubernetes). It also provides OpenAI- and Ollama-compatible REST/gRPC endpoints. In one node it runs a single scheduler process that manages *model shards* on one or more GPUs (or CPU). For multi-GPU, SGLang handles tensor/pipeline/expert parallelism transparently (communication via NCCL or MPI). It can also run distributed on clusters (with Kubernetes OME operator). Internally it uses custom CUDA/JIT kernels and scheduling loops to overlap work.

- **Batching:** SGLang uses a **zero-overhead continuous scheduler**. Incoming requests are immediately tokenized and possibly split (chunked prefill) then enqueued. The scheduler forms decode batches on the fly to maximize GPU utilization. There’s no fixed max batch: it continuously adds/removes requests from batches. It supports diverse patterns (chat, static prompts, multi-turn). It also implements speculative decoding (Medusa) and can reorder/flush batches for low latency. Users can control max batch tokens with launch flags if needed. 

- **KV-cache:** SGLang implements advanced caching. It uses **RadixAttention** for efficient prefix reuse (keeping a compressed prefix tree). It also supports quantized KV caches: FP8 (E5M2/E4M3) and FP4 modes to save memory. Quantized cache lets it store more tokens of context at a slight precision cost (and fused kernels avoid slow dequantization). There is no eviction until context limit; it supports “hierarchical caching” for extremely long contexts. In multi-GPU mode, each shard holds its KV for that partition, but SGLang can distribute context across GPUs as needed (DP, EPD strategies in docs). There’s no on-disk persistence by default (cache is volatile memory) unless using external layers.

- **Throughput:** Exceptional. In benchmarks SGLang matched or beat all others. For an 8B Llama model on 1×A100 (FP16), SGLang achieved ~5000 tok/s (similar to TensorRT) across various inputs. For a 70B model on 8×H100 (FP8), SGLang scaled to highest throughput with large batches. It consistently outperformed vLLM (up to 3.1× on 70B) and kept pace with TensorRT-LLM. In practice, SGLang saturates modern GPUs: throughput often reaches tens of thousands of tokens/sec on multi-GPU rigs. It leverages FP8/cuBLAS kernels effectively and scales linearly with added GPUs (data/pipe parallelism). 

- **Latency:** SGLang maintains low latency under load. In “online” benchmarks (requests/sec), it sustained >10 RPS with stable median latency. Its scheduler minimizes the “time-to-first-token” by overlapping streams. Cold-start latency (first-run) includes model load and cache warm-up, but subsequent tokens stream out quickly. Tail latency is controlled via its block allocator and scheduling policy. SGLang supports speculative decoding (n-gram, layered Medusa) to reduce final token latency at the cost of some extra compute.

- **Hardware:** Very broad. Officially supports **NVIDIA GPUs** (Ampere/Hopper – A100/H100, GB200/B300, RTX 5090, Jetson Orin) and **AMD GPUs** (MI250X, MI300X). Also works on Intel x86-64 CPUs (with slower kernels), Google TPUs, Ascend NPUs, and has experimental **Apple Metal** support via MLX. It can run on Mac Mini M4 using MLX (via a source build). Multi-GPU (tensor/pipeline parallel) and multi-node are well supported. For small home labs: SGLang runs on a single consumer NV GPU (e.g. RTX 30/40) or AMD GPU; it can auto-detect and optimize for fewer GPUs. It requires sufficient system RAM and NVMe (for caching and data). 

- **Deployment & Tuning:** Installation is via `pip install sglang` or Docker (images on Docker Hub). It has many launch flags (batch sizes, parallelism, quantization, etc.) but sensible defaults cover common cases. Tuning tips: use FP16 or FP8 to save memory (set `--dtype fp16/fp8`), enable prefix caching (`--use-caching`), and set `--num_gpus` or `--tensor_parallel N` for multi-GPU. Observe `bench_serving` and Prometheus metrics for bottlenecks. SGLang is complex and memory-hungry (each H100 holds ~23B tokens context), so initial setup is heavier than vLLM, but it pays off in throughput. It’s production-hardened (trillions of tokens served daily). Because it’s open-source (Apache 2.0) and extensible, it’s a strong choice for large-scale or research deployments.

<div align="center">
```mermaid
graph LR
  U[User/API] --> R[TGI Router<br/>(Rust)]
  R -->|batch gRPC| S1[TGI Model Server 1<br/>(PyTorch)]
  R -->|batch gRPC| S2[TGI Model Server 2<br/>(PyTorch)]
  S1 & S2 -->|NCCL sync| S1 & S2
  S1 & S2 -->|reply| R
  R --> U
```
**Figure:** *Text-Generation-Inference (TGI) architecture: a Rust “router” receives HTTP/OpenAI API calls and builds dynamic batches, then dispatches them via gRPC to one or more Python “model servers” (inference workers).*
</div>

## Ollama

- **Architecture:** Ollama is a standalone Golang application. When you `ollama run` or `ollama serve`, it starts an HTTP server listening on `localhost:11434`. Internally, Ollama orchestrates models as follows: each Ollama model is defined by a **Modelfile** and a GGUF checkpoint. When a model is launched, Ollama spins up a separate **llama.cpp** subprocess (the inference engine) and hands it the model path. The Go server then routes incoming requests to that llama.cpp server. (On Apple Silicon, for safetensors-format models Ollama uses MLX instead of llama.cpp.) Ollama itself does not perform inference – it is a manager that connects the REST API to the llama.cpp backend. 

- **Batching:** Ollama does *not* batch multiple prompts together. Each API call is sent as-is to the inference engine. Concurrency is limited by the inference process: llama.cpp (or MLX) can be invoked with `-np N` to allow N parallel streams, but this must be set manually. In practice, Ollama handles one request per user at a time; additional simultaneous requests queue or spawn new engine processes (costly). There is no global batching scheduler.

- **KV-cache:** The KV cache is managed by the inference engine. In a typical chat session, llama.cpp retains the past tokens’ KV cache across turns. Ollama itself does not share KV across sessions or persist it to disk. (Its context is essentially the conversation log; if the model is reloaded, the cache resets.) There is no Ollama-level prefix reuse beyond what the engine does.

- **Throughput:** Ollama emphasizes ease-of-use over raw speed. On comparable hardware, its throughput matches that of the underlying engine. For example, on a Mac M4 Pro with a 30B model, Ollama (using llama.cpp/Metal) achieved about **43 tokens/sec**, whereas MLX achieved ~130 tok/s. On NVIDIA GPUs, Ollama’s speed is that of llama.cpp/CUDA on that card. For small models or short prompts on a fast GPU, it can reach a few hundred to a thousand tokens/sec. For large models or slower hardware, throughput is in the low tens of tok/s. 

- **Latency:** Per-request latency is moderate. Cold start (model loading) can take seconds, but after that inference per token is continuous. Since there is no batching, each request is answered as soon as the engine computes it. In a chat application (one request at a time), latency is limited mostly by the model size and hardware. With multiple users, if each has its own engine process, latencies remain isolated. Tail latency only spikes if too many requests come in faster than engine throughput.

- **Hardware:** Ollama is **cross-platform**. It runs on macOS (Intel/Apple Silicon), Windows, and Linux. It supports **NVIDIA GPUs (CUDA)**, **Apple Silicon (Metal/MLX)**, and **AMD GPUs (ROCm)**. On Apple Macs, Ollama uses MLX for safetensors models and llama.cpp (Metal) for GGUF. It also runs on CPU-only machines (though slowly). Ollama is single-GPU only (it won’t shard a model across GPUs). On a Mac Mini M4, Ollama works out-of-the-box using the unified memory and GPU available. For consumer GPUs (RTX 30/40 or AMD RX/6700/7900), it will use them via CUDA or ROCm. Limited RAM is a concern: running a 13B–30B model needs ~10–20 GB of VRAM/host-RAM. Ollama’s curated “remote models” are often quantized (GGUF) to fit in smaller memory. It does not support multi-node or multi-GPU serving.

- **Deployment & Tuning:** Ollama is extremely easy to deploy: download the installer or binary (it bundles everything). There is no Docker required (though one exists). After installation, models from the Ollama Hub can be `pull`ed and `run`. It provides simple CLI commands (`ollama run`, `ollama serve`) and even GUI integration on macOS/Windows. For Python or JS apps, Ollama offers libraries or you can just hit the HTTP endpoints. Tuning is minimal: users may adjust sampling parameters via model Prompts or settings in the Modelfile. Quantization and memory usage are controlled by the model file (users can choose q4/q5 models for lower VRAM). Ollama handles caching and warmup internally. In short, **Ollama is recommended for quick prototyping and local development**, especially on platforms where other tools might be harder to install. It trades off some latency and throughput for maximum convenience.

<div align="center">
```mermaid
graph LR
  User -->|HTTP| Ollama[Ollama Server (Go)]
  Ollama -->|spawn| LlamaServer[llama.cpp Server]
  LlamaServer -->|decode| LlamaServer
  Ollama -->|stream| User
```
**Figure:** *Ollama’s high-level workflow: the Ollama server (Go) accepts API requests and starts a separate llama.cpp process per model. Prompts are forwarded to `llama.cpp`, which performs generation and returns tokens back through Ollama to the user.*
</div>

## llama.cpp

- **Architecture:** llama.cpp is a C++ toolkit for running LLaMA-style models with minimal dependencies. It provides two main executables: `llama-cli` (console interface) and `llama-server` (HTTP server). The server is **OpenAI-compatible**, listening on port 8080 by default and offering `/v1/chat/completions`, `/v1/embeddings`, etc.. It is a single-process, multithreaded server. No separate router is used. Internally, llama.cpp uses ggml tensor libraries and can leverage various backends (Metal, BLAS, OpenCL, CUDA, etc.). 

- **Batching:** By default, llama.cpp processes one request at a time. It does not merge multiple prompts into one batch. However, `llama-server` supports parallel decoding through multiple threads (`-t N`) and **parallel streams** (`-np N`). For example, `-np 4` spawns 4 concurrent decode pipelines, each handling its own request. This is *static concurrency*, not dynamic batching. Users can also specify a local batch size for a single request (via the `-b` flag, controlling how many tokens to decode in parallel). In practice, llama.cpp is not optimized for many simultaneous small requests – it’s more for interactive or moderate-load use. 

- **KV-cache:** llama.cpp caches the key/value pairs of past tokens in memory for each session. It uses a *sliding window* approach: as new tokens are added, the oldest ones are dropped once context length is exceeded. This is a simple FIFO cache. There is no cross-request prefix sharing beyond what is already in the prompt. The KV cache resides in host RAM (and optionally GPU memory if using CUDA). It is fully in-memory and ephemeral; if you restart or reload the model, the cache is lost. There is no on-disk persistence or eviction beyond context cutoff.

- **Throughput:** Performance varies widely by hardware and model size. On CPU-only, llama.cpp is quite slow (e.g. only a few dozen tokens/sec for 7B on a fast CPU). GPU backends accelerate it: on a Mac M4 (Metal), a 30B model achieved ~89 tok/s. On a modern NVIDIA GPU, smaller models (3B–7B) can reach hundreds of tokens/sec; mid-range models (13B–30B) often hit low hundreds; large models (70B) may only manage tens on consumer GPUs. Quantized models (Q4_0/Q4_K) can double throughput. In general, llama.cpp is slower than the specialized engines (vLLM/SGLang/TGI) but it is broadly usable. A rough ballpark: 20–200 tok/s on typical consumer hardware depending on model.

- **Latency:** For a single user, llama.cpp has consistent latency: each token decode is synchronous. There’s no network overhead in console mode; in server mode, HTTP adds minimal latency. Cold-start latency (loading a model) can be substantial (tens of seconds for large models). Once loaded, each token is produced at ~10–50 ms (larger with CPU). With `-np N`, up to N tokens can be decoded in parallel (one per “stream”), so effectively N users can get tokens simultaneously. Tail latency remains bounded by the slowest stream when many concurrent users.

- **Hardware:** Extremely portable. Supported backends include **Apple Metal** (M1/M2/M3/M4), **BLAS/BLIS** (CPU), **SYCL** (Intel GPUs), **OpenCL/HIP** (AMD GPUs), **CUDA** (NVIDIA), and even less common ones (Ascend NPU, Adreno GPU, etc.). It also works on all OSes (Linux, macOS, Windows). On a Mac Mini M4, one can run llama.cpp either via its Metal backend or by using a prebuilt macOS binary. On an NVIDIA RTX 30/40, one can use the CUDA build. On AMD, the HIP or OpenCL build works. Memory constraints apply: e.g. a 7B model with MPS may need ~8 GB RAM, a 30B model ~30+ GB. Multi-GPU *model parallelism* isn’t built in (though experimental patches exist), so each llama.cpp process uses a single device. 

- **Deployment & Tuning:** Being just C++, deployment is light: download a binary or build from source. There are no deep dependencies. It’s often used as a backend for other tools (e.g. Ollama). Key CLI options include `-m model.gguf` (model path), `-c N` (context size), `-t threads`, `-b batch_size`, `-np streams`, temperature/penalties, etc. For throughput, use multiple threads (`-t`) and consider building with AVX2/FMA support on CPU or CUDA for GPU. Quantized GGUF models dramatically reduce memory (and speed up). llama.cpp is the go-to fallback: it can run even when nothing else does (e.g. on an M1 without Apple MLX, or on a cheap laptop CPU). Its trade-off is simpler but slower inference. 

## TensorRT-LLM (NVIDIA)

- **Architecture:** TensorRT-LLM is an NVIDIA toolkit that converts LLMs into **TensorRT inference engines**. Typically, one first builds a TensorRT engine (using a Python API, specifying precision, max batch, etc.). Those engines are then served via the **Triton Inference Server** with a special TRT-LLM backend. Thus the serving architecture is **Triton** (C++ server supporting HTTP/gRPC and a batching scheduler) hosting the compiled models. (There is also a Triton TRT-LLM Backend repo and NGC containers for deployment.) One can run multiple model instances or use MIG on a GPU. Unlike the others above, TRT-LLM itself is not a standalone HTTP server – it piggybacks on Triton.

- **Batching:** Triton handles batching: it can collect requests into batches up to a configured max size, then execute the TensorRT engine. Users set `max_batch_size` in the model config. Triton also allows dynamic batch (with timings) and multiple concurrent instances. TensorRT-LLM supports multi-instance GPU (MIG) for hardware partitioning, allowing one GPU to serve multiple smaller models or batched requests. In practice, one can run 1 model per GPU for maximum throughput or multiple parallel instances for concurrency. The optimal batch size is tuned to GPU memory (often large batches for max throughput).

- **KV-cache:** TensorRT-LLM and Triton support an **explicit KV cache** feature. During generation, the system can store key/value tensors in GPU memory for reuse on future requests (server-side state). This is configured as “sequence/kvcache” settings in Triton. This enables efficient prefix caching: if many calls share a prefix, those key/values can be preserved across calls. The KV-cache is off by default (to conserve memory) but can be enabled to speed up repeated queries. There is no built-in eviction aside from manually flushing. Cache data resides on GPU.

- **Throughput:** Extremely high on NVIDIA hardware. TensorRT-LLM uses highly optimized kernels (cuBLAS/CUTLASS) and can leverage full GPU parallelism. In benchmarks on A100 GPUs, TensorRT-LLM achieved **~5000 tok/s** on an 8B Llama model (on par with SGLang). On multi-GPU (e.g. 8×A100, FP16), it scales nearly linearly and sustains massive throughputs. It often *matches or slightly exceeds* SGLang on long prompts. In online tests, TensorRT-LLM exhibited “excellent latency performance” thanks to its efficiency. For single-GPU setups, it can easily outperform general PyTorch engines (vLLM, TGI) on the same card.

- **Latency:** With Triton’s server and TensorRT’s kernels, per-token latency is very low once a batch is ready. TensorRT-LLM is designed for both high throughput and low latency. Cold start (loading engine) is done offline; runtime decoding is fully optimized. Its pipelining and CUDA streams minimize waiting. In an 8-GPU H100 test with a 70B model, TRT-LLM answered 20 long prompts in ~27.5 s, versus TGI’s 2 s (TGI had extreme caching), but for comparable batch sizes TRT-LLM would be much lower latency. In low-latency mode, one can reduce batch sizes or enable early exiting.

- **Hardware:** **NVIDIA GPUs only**. Supported devices include data-center GPUs (T4, V100, A100, H100) and even Jetson (with appropriate TensorRT versions). TensorRT-LLM does *not* run on AMD or Apple hardware. It can utilize GPU-specific features (Tensor Cores, MIG partitions). Multi-GPU setups (e.g. NVLink clusters) and MIG are supported. Home labs with a single RTX 3090/4090 can use TensorRT-LLM, but they must meet TensorRT’s system requirements (Linux, proper CUDA/CUDNN versions). It has no support for CPU-only or MPS. 

- **Deployment & Tuning:** Deployment is heavy. One typically uses the NVIDIA NGC Triton container with the TRT-LLM backend. The model must be converted to a TensorRT engine in advance (specifying max context length, precision (e.g. FP16/INT8/FP8), etc.). Tuning involves setting Triton scheduling policies (e.g. priority, batch queue length) and optimizing engine parameters (using NV’s tools). A “GenAI-Perf” tool can benchmark models on Triton. Essentially, TensorRT-LLM is a high-effort, high-reward solution: it delivers top performance on NVIDIA hardware, but requires significant engineering. It’s best for dedicated inference servers where throughput is paramount.

## Text-Generation-Inference (TGI)

- **Architecture:** TGI (by Hugging Face) is a two-part system. The **router** is a Rust web server that exposes the HTTP/OpenAI API. It queues requests, forms batches, and forwards them via gRPC. The **model servers** are Python processes (one or more per model) that load the Hugging Face Transformer and produce tokens. A **launcher** tool (`text-generation-launcher`) starts the model servers (sharded if multi-GPU) and the router together. Batches go over gRPC from router to the model servers, which run on GPU/CPU. This separation allows the router and inference to be scaled independently and even placed on different machines. (For Triton or other backends, alternative architectures exist, but the standard TGI deployment is router+launcher+servers.)

- **Batching:** TGI’s router does **dynamic continuous batching**. Incoming prompts are enqueued, and the router builds batches up to configurable limits (by total tokens or request count). Batches are then dispatched as single inference calls to the model server. The router also handles timeouts to avoid holding short queries too long. The v3 launcher auto-tunes the max batch size based on model/hardware, so no manual flags are usually needed. Streaming of tokens uses Server-Sent Events (SSE) over HTTP. TGI also supports nested batching (e.g. multi-question) and can apply speculative decoding (Medusa) for large batches to reduce latency.

- **KV-cache:** TGI v3 has **an efficient prefix cache**. When previous tokens are seen again, they are looked up instead of recomputed. Internally, TGI builds a large data structure to store past generation tokens. This dramatically speeds up long, conversational contexts: in testing, retrieving a cached conversation of 200k tokens took only ~5 µs. The router can preserve state between calls for chat sessions. There's also support for chunking long prompts so that very long inputs can be split across inference calls. The KV cache is kept in GPU (or CPU) memory of the model server and persists for the server’s lifetime unless reset.

- **Throughput:** In v3, TGI achieves enormous throughput on clusters. In Hugging Face’s benchmarks: 
  - On a **single L4 GPU (24GB)** with Llama-3.1-8B, TGI v3 could handle a total of **30,000 input tokens** (spanning many messages) per second – roughly 3× what vLLM could do under similar conditions. 
  - On a **4×L4** setup (96GB) serving 8B model, TGI handled ~62.5k tok/s on a “long” 20-query (200k-token) scenario (about 3.2 s for 200k tok, versus 12.5 s for vLLM).
  - On **8×H100** serving Llama-3.1-70B, it processed **100k tokens/s** in a 20×10k-token scenario (2 s vs 27.5 s for vLLM). 
  In summary, TGI v3 reports **13× speedup** over vLLM with prefix caching, and up to **30× without caching**. These numbers indicate TGI can fully utilize large GPU clusters and process hundreds of thousands of tokens per second.

- **Latency:** Despite high throughput, TGI maintains low latency. The router adds only microseconds of overhead per request. With prefix caching, much of the work for repeated contexts is already done, so “first token” latency for subsequent queries is near instant. For example, a 70B model conversation that took 27.5 s on vLLM was answered in just 2 s by TGI thanks to caching. Even in small-batch settings, latency is modest: on 4×L4, answering 200 prompts (8k tokens total) took ~4.8 s (≃24 ms per prompt). Users can also enable speculative decoding and stream tokens progressively to hide latency.

- **Hardware:** Highly flexible. TGI supports multiple backends: NVIDIA GPUs (CUDA), AMD GPUs (ROCm), AWS Trainium/Inferentia (via Neuron backend), Google TPUs, and Intel hardware (Gaudi2, XPU). On a Mac Mini M4, one could run the `llamacpp` backend of TGI (which uses llama.cpp/MLX); there is even an “Apple Metal” tutorial. It handles multi-GPU via its `--num-shard` option and multi-node through MPI/launcher. For **consumer GPUs**, any RTX 30/40 or 6600/7900 is supported (with ROCm for AMD). Home labs with <2 GPUs can still run small models well; single 24GB GPU can handle 8B–13B comfortably, though v3’s full speedups shine on ≥4 GPUs. Key constraints are total GPU RAM (models + cache) and network (in distributed cases, GPUs communicate via NCCL or MPI). 

- **Deployment & Tuning:** Install via `pip install text-generation-inference` or Docker. Launch models with `text-generation-launcher --model-id <HF-ID> --num-shard N`. TGI auto-selects many parameters (tokenizer, batch size) based on model. It also provides fine-grained CLI flags (batching tokens, prefix caching on/off, speculative methods) for tuning niche cases. Monitoring via Prometheus/Grafana is built-in. In practice, little manual tuning is needed: TGI v3’s “zero-config” claims mean just giving it model and hardware yields near-optimal performance. However, users should ensure sufficient memory (multiple GPUs for large models) and can disable unused backends. Metrics (`exported_metrics`) report throughput and latencies for analysis. In short, TGI is the most complex of these systems but also the most feature-rich; it is suited for large-scale, multi-tenant services (e.g. HuggingChat, inference API) and for users who want best-of-breed speed on clusters.

```mermaid
graph LR
    A[User/API] --> R[Router (TGI)]
    R --> S[Model Server<br/>(PyTorch Transformer)]
    R --> S
    S -->|Inference| S
    S -->|Tokens| R
    R --> A
```
**Figure:** *Simplified TGI serving flow: a user sends an HTTP request to the TGI router, which dynamically batches inputs and forwards them via gRPC to one or more Python model servers. The servers run the model (optionally on GPUs) and return output tokens back through the router.*

## Comparison Matrix

| Feature / System        | MLX (Apple)          | vLLM                 | SGLang             | Ollama               | llama.cpp            | TensorRT-LLM          | TGI (HF Text-Gen)   |
|-------------------------|----------------------|----------------------|--------------------|----------------------|----------------------|-----------------------|---------------------|
| **Architecture**        | Native Metal/Py; unified-memory, built-in HTTP server mode | Python server (FastAPI), OpenAI-compatible | Python server, OpenAI/Ollama APIs | Go binary with embedded HTTP server | C++ CLI/HTTP app | Python/Triton (C++ server) via Triton Backend | Rust (router) + Python (model server) split |
| **Deployment Model**    | Single-process per model (Metal); multiplex via wrappers | Single-process, multithreaded, multi-GPU via torch DP/TP | Single-process scheduler managing multi-GPU (DP/TP) | One llama.cpp process per model instance | Single-process (multithreaded); optional multi-process/streams | Triton server (multi-instance/multi-GPU) | Separate router + multiple Python shards |
| **Interfaces**         | HTTP API (OpenAI-compatible) | HTTP & gRPC (OpenAI/Anthropic APIs) | HTTP (OpenAI/Ollama-style) | HTTP REST (similar OpenAI schema) | HTTP (llama-server) or CLI | HTTP/gRPC (via Triton) | HTTP (OpenAI API); gRPC internal |
| **Batching**            | – (per-request); wrappers add continuous batching | Continuous dynamic batching | Continuous dynamic batching | No batching; handles one request at a time | No cross-request batching; parallel streams with `-np` | Triton batching (static/dynamic via config) | Dynamic continuous batching in router |
| **Max Batch Size**      | None (unless via wrapper) | Auto (GPU-limited) | Auto (GPU-limited) | N/A (per-query) | Fixed by `-b` (if set) or 1 | Configurable in Triton | Auto (determined by launcher) |
| **KV-Cache**            | Full prefill each time; no built-in cache (oMLX adds SSD cache) | Prefix caching (PagedAttention) | Prefix caching (RadixAttention); quantized KV | Session-scoped cache (llama.cpp’s sliding window) | Sliding-window context cache | Yes – persistent prefix KV on GPU | Yes – persistent prefix cache (5μs lookup) |
| **Concurrency**         | Single request (threaded); wrappers simulate >1 | Multi-threaded (requests merged) | Multi-threaded (requests merged) | Limited (depends on llama.cpp; default 1) | Multi-threaded (`-t`); multi-stream (`-np`) up to ~4 | Multi-instance GPU / multi-model | Multi-threaded, async in router |
| **Throughput (8B)**     | ~130 tok/s on M4 Pro (30B model) | ~5k tok/s (on A100, short input) | ~5k tok/s (on A100, short input); scales to >10k on many GPUs | (llama.cpp-level) ~100–500 tok/s on GPU (tens on CPU) | ~90 tok/s (30B on Mac M4); few-hundred on desktop GPU | ~5k tok/s (A100, 8B); scales with GPUs | Multi-GPU: up to ~100k tok/s (8×H100, 70B); Single GPU: tens of k tok/s (24GB L4, 8B) |
| **Latency (cold)**      | High (full prefill) | Moderate (prefix cache off); low with caching | Low (optimized scheduling) | Moderate (model load + generation) | Moderate (model load on startup) | Low (engine preloaded) | Low (cached contexts) |
| **Latency (steady)**    | Low (fast decode)    | Low (asynchronous)  | Low (continual decode) | Moderate           | Moderate             | Very low             | Very low            |
| **HW Platforms**        | Apple Mac (M1–M4) only | NVIDIA/AMD GPUs (Linux); requires CUDA/HIP | NVIDIA/AMD GPUs, x86/ARM CPUs, (Apple via MLX) | Multi-OS; NVidia CUDA, AMD ROCm, Apple MPS | Virtually any (CPU, Metal, CUDA, HIP, etc.) | NVIDIA GPUs only (T4/V100/A100/H100) | Multi-backend (NVIDIA, AMD, TPU, Trainium, Apple via llama.cpp, etc.) |
| **Model Support**       | Llama-family, Qwen (Metal backends) | HuggingFace GPT/LLAMA (any PyTorch) | Llama, Qwen, Gemma, GPT-OSS, etc. (HF models) | Any GGUF model (via llama.cpp); Llama-3.x compatible | Any GGUF/ggml LLaMA-style model | Custom (TensorRT-LLM requires conversion) | HF models (Llama, Falcon, etc.); extensive tuning |
| **Ease of Use**         | Moderate (install MLX and CLI) | Moderate (Python env, GPU setup) | Complex (many options)      | Easy (installer, CLI) | Easy (download binary/compile) | Difficult (Triton setup) | Moderate (HF ecosystem, Docker images) |
| **Tuning**              | Minimal (few flags)  | Batch size, caching toggles | Many tunables (batch, FP precision) | Few (sampler params) | Thread count, batch size, LoRA weights | Precision, batch config, GPU partitioning | Flags auto-set; optional batch/caching flags |

## Recommendations by Hardware

| Hardware Class                | Top Choices               | Notes/Trade-offs |
|-------------------------------|---------------------------|------------------|
| **Mac Mini (Apple M4) / M1–M4** | **MLX-based engine** (mlx-lm or Rapid-MLX); **llama.cpp** (Metal) via Ollama or standalone | Use MLX for maximum throughput on large models (e.g. Llama-3.1). For short/chat prompts or broad model support, llama.cpp is safer. Ollama is easy if you want GUI/CLI. |
| **Single Consumer GPU (NVIDIA RTX 30/40)** | **TensorRT-LLM via Triton** (highest perf) or **TGI** (good all-around) | TensorRT-LLM yields maximum tokens/sec on NV (with complexity). TGI is simpler and still very fast (auto-batched). vLLM or SGLang are also strong choices. Ollama/llama.cpp are easiest but slower. |
| **Single GPU (AMD)**         | **SGLang** or **vLLM (ROCm)** | SGLang fully supports AMD (MI250/300) and often outperforms vLLM. vLLM-ROCm works on mainstream AMD GPUs. Ollama also runs on ROCm (with limits). TensorRT-LLM/TGI not available. |
| **Multi-GPU (NVIDIA)**       | **SGLang** or **TGI** or **TensorRT-LLM** | For clusters, SGLang and TGI scale well (built-in DP/TP). TensorRT-LLM (Triton) excels too if set up. Choose SGLang/TGI if you need multi-tenant or varied model support. |
| **Multi-GPU (AMD)**          | **SGLang**                 | SGLang runs on AMD multi-GPU (supports NVLink-like AMD interconnect). vLLM also works but SGLang’s optimizations give edge. |
| **CPU-only / Small Home Lab** | **Ollama (llama.cpp)** or **llama.cpp standalone** | On no-GPU hardware or minimal setups, llama.cpp (possibly through Ollama) is simplest. Ollama offers easy CLI/API on CPU. Use smallest quantized models. SGLang/vLLM won’t run efficiently. |

- **Mac M4/Mini:** Use MLX (or Ollama’s MLX runner) for best Apple performance. If you need broad model coverage or deterministic results, use llama.cpp (via Ollama or natively).
- **Single NVIDIA GPU:** For max speed, build with TensorRT-LLM+Triton. For ease or if Triton is too heavy, use TGI or vLLM on CUDA, or SGLang. Ollama runs too (with good speed on modern GPU).
- **Single AMD GPU:** SGLang or vLLM (ROCm) are ideal. (Ollama will work via ROCm, but performance may lag due to less optimization.)
- **Home Lab (limited RAM/SSD):** Ollama is often the easiest (supports quantized models), or llama.cpp standalone. You may need to use 4-bit models (GGUF) and enable swap. 

Each system has tuning notes: e.g. on GPUs, experiment with quantization and batch sizes; on Apple, ensure you’re using Metal+MLX backend. Consider service complexity versus performance needs: e.g. TGI and SGLang require more setup but pay off at scale, whereas llama.cpp/Ollama are plug-and-play for modest use.

**Sources:** All information above is drawn from official docs, GitHub repositories, and published benchmarks or blog posts on these systems. Where data is unavailable, the behavior is described as specified.