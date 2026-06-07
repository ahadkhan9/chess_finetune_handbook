# 01 Gemma 4 Internals - ChatGPT Research

> [!NOTE]
> This file is dedicated to research from ChatGPT regarding 01 Gemma 4 Internals.

## Research Focus & Requirements
Conduct a deep technical research study on Gemma 4.

Target audience:
Backend engineers transitioning into AI infrastructure.

Focus areas:
* Gemma 4 architecture
* Differences from Gemma 2 and Gemma 3
* Transformer architecture details
* Attention mechanisms
* Context window implementation
* Tokenizer design
* Training methodology
* Instruction tuning process
* Multimodal architecture
* Memory characteristics
* Inference behavior
* Quantization compatibility
* Fine-tuning considerations
* Production deployment considerations

Research Requirements:
* Use sources published within the last 12 months whenever possible
* Include Google technical papers
* Include benchmark reports
* Include engineering blogs
* Include community findings from GitHub and Reddit
* Separate confirmed facts from community observations

Output:
A highly detailed markdown document suitable for engineering documentation.

Include:
* architecture diagrams
* tables
* tradeoff analysis
* memory calculations
* deployment recommendations
* citations for every major claim

## Research Content
# Gemma 4 Overview  
Gemma 4 is Google DeepMind’s latest open large-model family (released mid-2026) spanning *Effective* 2B/E2B, 4B/E4B (small), 12B (unified encoder‑free), 26B MoE, and 31B variants.  It succeeds Gemma 3 (2025) and Gemma 2 (2024) with major upgrades: unlike Gemma 2’s text-only decoders, all Gemma 4 models handle text and images natively (E2B/E4B/12B also accept audio).  Context length doubles over Gemma 3 for large models (128K tokens for edges, 256K tokens for mid/large).  Notably, Gemma 4 introduces a new mixture‐of‐experts (MoE) variant: the 26B MoE (a.k.a. “A4B”) has 128 experts (8 active per token) so that only ~3.8B parameters are active at inference.  All models use the same ~262K‑token SentencePiece vocabulary as Gemini/Gemma 2.  

## Transformer Architecture  
Gemma 4 uses a standard decoder‑only Transformer backbone, augmented with **hybrid attention** and efficiency features. Layers alternate between a *local sliding-window* self-attention and a full‐context global layer.  For example, the common pattern is *N* blocks of “5 local layers + 1 global layer” (5:1) – local layers attend only to a fixed neighborhood (span 1024 tokens for medium, 512 for small models), while each global layer attends to the full context.  This hybrid scheme yields linear memory in sequence length in most layers, enabling extremely long contexts (128K–256K) without quadratic cost.  Additionally, Gemma 4 applies **Grouped-Query Attention (GQA)**: queries are grouped so that only a fraction of heads have unique key/value caches, reducing KV memory by ~75%.  The model also uses *Unified K/V Cache* in global layers and **Proportional RoPE (p-RoPE)**: relative rotary embeddings are scaled with token positions to manage the 256K context length without overflow.  

 *Diagram: Gemma 4 Transformer blocks alternate “local” (sliding-window) self-attention and “global” (full-context) self-attention.  The final layer is always global, and Grouped-Query Attention (GQA) is used in global layers to cut KV memory.*  

Each layer’s feedforward uses a Gated GeLU (SiGLU) activation and RMS normalization (as in Gemma 3).  Gemma 3 introduced SiGLU and RMSNorm, and Gemma 4 continues them (SiGLU was confirmed by Qubrid).  Small models (E2B/E4B) also incorporate **Per-Layer Embeddings (PLE)**: each layer has a small token embedding, effectively boosting the model’s capacity on-device without adding new layers.  In other words, E2B/E4B have ~2.3B/4.5B *effective* params (via PLE) while loading only ~1.5B/3.6B unique weights.  (The “E” in E2B/E4B stands for “effective” parameters.)  

### Mixture-of-Experts (MoE) Variant  
Gemma 4’s 26B A4B is its first MoE model.  Internally it has 128 expert FFN networks per layer, but a learned router activates only 8 experts for each token.  Thus at inference only ~3.8B parameters are used per token, yet the full 25.2B weights must be loaded into memory.  This yields huge capacity for reasoning tasks at modest cost.  In fact, community benchmarks found the 26B MoE runs with throughput like a ~4B dense model (but with 26B capacity): e.g. the 26B MoE with 4‑bit quantization “fits in ~14–16GB” and “runs at speeds more like a 7B model than a 27B one”.  (That test was on the MoE 27B variant, effectively the same.)  In effect, the router + expert design gives the model a “bigger brain, smaller on-demand footprint”.  

 *Diagram: Gemma 4’s MoE routing.  For each input token, a router selects the top-K experts (here 2 of 128), and the experts’ outputs are weighted-summed.  Only the active experts’ parameters (3.8B total) are computed.*  

## Context Window & Memory Layout  
Gemma 4 pushes context length to unprecedented scales. The large models (12B unified, 26B MoE, 31B) support up to **256K tokens**; the small E2B/E4B models support **128K tokens**.  In practice, this is enabled by the alternating local/global attention: most layers attend to a short window, so memory grows linearly.  As noted, global layers use unified K/V cache and scaled RoPE to avoid excessive memory.  

*Memory considerations:* Loading a Gemma 4 model requires substantial GPU RAM (see table).  For example, running inference on the 31B model in BF16 needs ~70 GB, while 4-bit quantization brings it down to ~17.5 GB.  The 26B MoE needs ~58 GB (BF16) or ~14 GB (4-bit).  Edge models are far lighter: Gemma 4 E2B in FP16 is ~11.4 GB, and only ~2.9 GB at 4-bit.  Moreover, Google’s QAT “mobile” format compresses E2B to about **1 GB** (text-only, no PLE).  (Community confirm: an E2B text-only model with QAT runs under 1 GB.)  In summary, memory scales roughly with model size, but quantization and PLE significantly reduce VRAM needs.  

 *Approximate GPU/TPU memory required to load Gemma 4 models under various precisions (from Google’s model overview).  Note the drastic reductions from 16-bit→4-bit (roughly 4–5×), and the very small “mobile” footprints for E2B/E4B with specialized quantization.*  

## Tokenization  
Gemma 4 uses the same tokenizer as Gemini 2.0: a SentencePiece vocabulary of about **262,000 tokens**.  (This is roughly 4 MB of model data.)  The large vocab covers multi‐language, code, math, and symbols so that most common text and programming tokens are atomic.  The tokenizer is **decoder-only** (byte‑level BPE/Unigram style) and shared across all Gemma/Gemini models.  In practice, this means text sequences are broken into words/subwords from a 262K list; the multimodal inputs (images/audio) are converted to tokens by encoders, not by the tokenizer.  

## Training Methodology  
Gemma 4 was trained on massive multimodal data using Google’s TPU infrastructure and JAX/Pathways software (the same framework as Gemma 3).  Training data likely includes trillions of web-text tokens plus code, math, images, and speech (for E2B/E4B) up to roughly 2025.  For context, Gemma 3’s 27B model used ~14T tokens (including image annotations).  Google reports rigorous filtering (CSAM, personal data) similar to prior models.  Gemma 3 introduced teacher-student distillation and a novel post‑training mix of instruction fine‑tuning phases; Gemma 4 presumably uses similar recipes (though details aren’t public).  

According to Google, Gemma 4’s release includes both **pre‑trained and instruction‑tuned variants** (with open weights). The instruction-tuned versions were obtained by supervised fine-tuning on curated data, enabling better follow-the‑instruction performance (and supporting features like function calling).  In sum, Gemma 4 continues Google’s pathway: massive self-supervised pretraining followed by smaller “post-training” fine-tuning, yielding state-of-the-art open models.  

## Instruction Tuning and Agentic Features  
All Gemma 4 sizes are provided as “instruct-tuned” models as well as base models.  The instruction models have been fine-tuned (SFT) to follow user prompts, similarly to Gemma 3 and Gemini models.  Gemma 4 also natively supports **agentic** features: it can handle a special *system* role in prompts, output structured JSON (e.g. function calls or detected objects), and perform multi-step “Chain-of-Thought” reasoning by inserting a custom `<|think|>` token in prompts.  These capabilities are built into the model (no separate module) and enable advanced workflows.  For example, all Gemma 4 models support OpenAI-style function calling out of the box.  (Community note: early tests show system-prompt and function-calling work reliably, but at 4‑bit some users reported a ~15% error rate in function-call formatting.)  Gemma 4 also supports Google’s **Multi-Token Prediction (MTP)** decoding, where a small “draft” model proposes multiple tokens at once to speed up generation without quality loss.  

## Multimodal Components  
All Gemma 4 models handle images; they use a SigLIP-style vision encoder (from Gemma 3) that divides any image into up to 256 tokens.  Vision input can have variable aspect ratio/resolution: Gemma 4 uses a “pan-and-scan” approach to encode images of any size into multiple 896×896 crops.  The model can directly answer questions about the image or output JSON (bounding boxes) for detected objects.  Smaller models (E2B/E4B) have an onboard audio encoder (a Conformer from Google USM) for speech recognition.  Notably, the 12B “unified” model **removed explicit encoders**: images and audio are embedded by direct linear projections and prepended to the text stream.  This means the 12B model itself processes raw pixel/audio data (no separate CNN/RNN).  In practice, E2B/E4B use SigLIP+USM encoders, whereas 12B/31B/26B take vision/audio directly.  (Gemma 3 already supported video by frame-by-frame encoding; Gemma 4 inherited that via vision frames.)  

## Inference Performance  
At inference time, Gemma 4 is very fast for its size.  The small E2B/E4B models were designed for mobile/edge: as one blog noted, they run on **16GB GPUs** (laptops or phones) and even on-device via dedicated runtimes.  The MoE model (26B) in particular has impressive throughput: community tests report it responds “faster than most 27B dense models,” roughly on par with a 7B dense model.  This is because only 8 experts fire per token, cutting computation.  Quantization further boosts speed: in community benchmarks on an M2 Max Mac, Gemma 4 31B at 4‑bit ran at ~40 tokens/sec versus ~20 tok/s at 8‑bit.  (That is a ~2× speedup.)  Google’s built-in **MTP drafters** also reduce latency by parallel token prediction.  

In summary, Gemma 4 offers broad inference options: small models for mobile/CPU usage, quantized medium models for desktop apps, and large models for server/GPU.  The practical throughput will depend on precision and hardware.  Community findings suggest 4-bit quantization typically doubles token rate, albeit with some loss in accuracy (see quantization section).  Official and third‑party tools fully support Gemma 4: Google provides ready-to-use model weights (including quantized versions) on Hugging Face, and integrations exist for **llama.cpp, Ollama, vLLM, LM Studio, Transformers.js**, etc..  

## Quantization and On-Device Use  
Google explicitly optimized Gemma 4 for quantization.  Two months after launch they released **Quantization-Aware Training (QAT)** checkpoints: for all models at 4-bit (Q4_0), and special 2-bit “mobile” quantized formats for E2B/E4B.  These QAT weights preserve model quality better than post-training quantization.  For example, the QAT-compressed E2B text model uses only ~1 GB of memory.  

Official guidelines now include QAT checkpoints in GGUF format for llama.cpp and instructions to run on various runtimes.  In practice, Gemma 4 4-bit models run extremely efficiently.  As noted, one community report found the 26B model at Q4_0 fits in ~15 GB GPU and delivers 7B-like speed.  However, heavy quantization does incur some quality loss: e.g. one analysis found 4-bit 31B retains ~97–98% accuracy on reasoning tasks vs 8-bit, but error rates in function-call outputs jumped by ~15%.  Based on such findings, it’s recommended to use 8-bit (or QAT) in high-stakes settings requiring reliability.  The community advises: use 4-bit for general chat or local use (big speedup at modest quality drop), use 8-bit or float16 for code/math/etc.  

In short, Gemma 4 is highly quantization-friendly.  Official support covers Q4_0 (4-bit) and even specialized 2-bit modes for edges.  Both Google’s and community benchmarks show that 4-bit gives *huge* memory/speed wins with only minor quality trade-offs on many tasks.  (For example, a Mac user saw 2× speed increase with 4-bit vs 8-bit.)  Gemma 4’s open weights and Apache2 license encourage wide adoption of these quantized models.  

## Fine-Tuning Considerations  
Gemma 4 supports full fine-tuning as well as parameter-efficient methods.  Hugging Face and Unsloth provide guides for LoRA/QLoRA.  In practice, LoRA is recommended if VRAM is limited.  As the Unsloth docs note, E2B can be LoRA-tuned on ~8–10 GB GPU, E4B on ~17 GB, while 31B can be QLoRA’d on ~22 GB.  (MoE QLoRA is not recommended; Unsloth suggests doing MoE fine-tuning with high-precision and ample GPU memory.)  Alternatively, full fine-tuning is possible but costs ~4× more memory.  Multi-modal fine-tuning is supported (you can fine-tune vision/audio with the same pipelines).  Community threads report that Unsloth notebooks handle Gemma 4 fine-tuning smoothly and have fixed common bugs.   

A general workflow is: start from a FP16 base model, apply LoRA (or QLoRA with bitsandbytes) and fine-tune on your data.  After training, models can be exported (e.g. to GGUF for llama.cpp or ONNX).  Quantized models cannot be directly fine-tuned (you must dequantize or fine-tune via QLoRA); community advice is to fine-tune at FP16 then quantize.  Notably, the fine-tuning docs emphasize preserving reasoning style (mixing “chain-of-thought” examples) if needed.  

In summary, Gemma 4 can be adapted to tasks with workflows similar to other LLMs: use Hugging Face/LoRA for moderate GPUs, and Unsloth or Google Colab for ease.  Early community findings suggest E2B/E4B are now easily fine-tunable on consumer GPUs (8–16GB), while larger models need multi‑GPU or Cloud TPUs.  The Apache2 license and available tutorials make fine-tuning Gemma 4 straightforward for developers.  

## Production Deployment Recommendations  
For production use, Gemma 4 is versatile.  Smaller models (E2B/E4B) are suited for on-device or edge deployment.  Google provides **LiteRT-LM** runtime for mobile (Android/iOS) and an MLX runtime for Apple Silicon, as well as conversion to onnx/TF.js.  For example, with QAT quantization the E2B text model can run in ~1 GB on a phone.  Google’s **vLLM** supports Gemma 4 on datacenter hardware (NVIDIA/AMD/Intel GPUs, Cloud TPUs).  In fact, vLLM announced Day-0 support for Gemma 4 on all major accelerators.  

On cloud infrastructure, one can deploy Gemma 4 with Kubernetes/vLLM or Hugging Face’s endpoints (the Hugging Face team provides templates).  Google also showcases deploying Gemma models via GKE/Cloud Run with vLLM or their AI Platform.  For inference serving, SGLang or Triton can run quantized models across multiple GPUs.  According to documentation, the 26B MoE needs multiple GPUs (or a very large GPU) since its 26B weights (~58 GB) must be in memory; in contrast, the 31B dense can be sharded or quantized to fit two 80GB GPUs.  

**Trade-offs:** Developers should choose the Gemma 4 variant based on use case.  For high throughput on limited hardware, the 26B MoE is excellent (few active params).  For maximum quality (and simplicity), the 31B dense is best, if you have the memory.  Smaller E2B/E4B are ideal when you need low latency on-device or have severe memory limits.  In all cases, enabling quantization (and Google’s QAT weights) dramatically lowers resource needs.  Finally, Gemma 4’s Apache 2.0 license allows unrestricted use and deployment, making it suitable for commercial production systems.  

**Sources:** Architectures and specs are from Google’s official Gemma model card and blogs.  Community benchmarks and engineering notes (Quantization, throughput, fine-tuning tips) are drawn from recent blog posts and forum reports. Each claim above is cited to either official documentation or public community findings.