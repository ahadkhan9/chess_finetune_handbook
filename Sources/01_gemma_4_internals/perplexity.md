# 01 Gemma 4 Internals - Perplexity Research

> [!NOTE]
> This file is dedicated to research from Perplexity regarding 01 Gemma 4 Internals.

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
# Gemma 4 Technical Deep Dive for Backend Engineers
## Executive summary
Gemma 4 is Google DeepMind’s latest open-weight model family, spanning 2B–31B parameter variants with both dense and Mixture-of-Experts (MoE) architectures, designed explicitly for high “intelligence per parameter,” long-context reasoning, and multimodal workloads on commodity hardware. Compared to Gemma 2 and 3, Gemma 4 introduces a larger context window (up to 256K tokens), shared KV-cache, Per-Layer Embeddings (PLE) in small models, a 12B encoder-free unified multimodal variant, official quantization-aware training (QAT) checkpoints, and an Apache 2.0 license, making it significantly more practical for production and on-device deployment.[1][2][3][4][5][6]

***
## Model family and high-level architecture
Gemma 4 consists of five core sizes and four architectural “families”: small on-device models (E2B, E4B), a unified 12B encoder-free multimodal model, a 26B MoE (A4B) model, and a 31B dense flagship. All variants are decoder-only transformers with hybrid attention that interleaves local sliding-window and global full attention layers, with the final layer always global. Across the family, the vocabulary is shared (262K tokens), context windows are 128K on the smallest and 256K on mid/large models, and all support text and images, with audio additionally supported on the E2B, E4B, and 12B models.[1][2][4][6]
### Model lineup and basic specs
| Model | Arch type | Total params | Active params | Layers | Context | Sliding window | Modalities |
|------|-----------|-------------|---------------|--------|---------|----------------|-----------|
| Gemma 4 E2B | Dense + PLE | 5.1B (2.3B effective) | 2.3B | 35 | 128K | 512 | Text, Image, Audio[6] |
| Gemma 4 E4B | Dense + PLE | 8B (4.5B effective) | 4.5B | 42 | 128K | 512 | Text, Image, Audio[6] |
| Gemma 4 12B Unified | Dense, encoder-free | 11.95B | 11.95B | 48 | 256K | 1024 | Text, Image, Audio[6][7] |
| Gemma 4 26B A4B | MoE | 25.2B | 3.8B | 30 | 256K | 1024 | Text, Image[6] |
| Gemma 4 31B Dense | Dense | 30.7B | 30.7B | 60 | 256K | 1024 | Text, Image[6] |

Google positions E2B and E4B for on-device/mobile, 12B for laptop-class multimodal workloads, and 26B/31B for local servers or single-accelerator deployments, with bfloat16 weights fitting on a single 80GB H100 and quantized variants targeting consumer GPUs.[1][4][5]

***
## Transformer architecture details
### Core decoder-only stack
All Gemma 4 models use a decoder-only transformer with alternating local (sliding-window) and global attention layers, combined with grouped-query attention (GQA) heads for memory-efficient scaling. The architecture remains broadly similar to Gemma 3 in terms of pre-/post-norm structure and hybrid attention, but adds shared KV-cache and, for smaller models, PLE.[2][8][6][9]

**Confirmed architectural elements (from Google docs/model card and code):**
- Decoder-only transformer, no encoder; even the multimodal model embeds non-text modalities into the same token space and feeds them into the decoder stream.[7][6]
- Hybrid attention: layers alternate between strided local sliding-window attention and full global attention, with the last layer global.[6][9]
- Grouped Query Attention (GQA) rather than full MHA, improving KV-cache size and bandwidth.[10][9]
- Proportional RoPE (p-RoPE) and unified K/V in global layers to stabilize long-context behavior up to 256K and reduce memory.[10][6]

**Community observations (from configs, blogs, and repos):**
- Some practitioners describe Gemma 4 31B as “Gemma 3.1” architecturally, with modest changes beyond KV sharing and minor attention tweaks. This is a qualitative judgment, not an official claim.[9]
- Visual guides summarize the E2B/E4B stacks as 35/42 layers respectively and highlight that only a subset of layers compute distinct KV projections due to shared KV-cache.[11][10]
### Simplified architecture diagram
The following ASCII diagram summarizes the dense models (31B, 12B, and E2B/E4B) at a high level:

```text
Tokens (text / vision / audio)
   │
   ├─► Token & Positional Embeddings (plus PLE injectors for E2B/E4B)
   │
   ▼
┌─────────────────────────────────────────────┐
│   Repeated Transformer Decoder Block (L)   │
│                                             │
│  ┌─────────────┐   ┌────────────────────┐  │
│  │ Local Attn  │   │ Global Attn (GQA)  │  │   (Alternating per layer)
│  │ (sliding    │   │ (full sequence,    │  │
│  │ window, SWA)│   │ shared KV in final │  │
│  └─────────────┘   │ layers)            │  │
│                     └────────────────────┘  │
│            ▲                  ▲            │
│            │                  │            │
│        Shared KV cache across layers       │
│        (with type-aware reuse:            │
│          local↔local, global↔global)      │
└─────────────────────────────────────────────┘
   │
   ▼
Final Layer Norm → LM Head (shared with token embeddings)
```

This pattern applies to both dense and MoE variants; the MoE model replaces the feedforward sub-layer with routed experts while keeping the same attention stack.[2][6]

***
## Attention mechanisms and long-context implementation
### Hybrid local/global attention
Gemma 4 uses a “5:1” style hybrid attention where most layers use local sliding-window attention, interleaved with full global attention layers that operate over the entire sequence. Local layers attend only within a fixed sliding window (512 or 1024 tokens depending on model), significantly reducing the quadratic cost for long sequences while global layers provide long-range connectivity.[8][6][9]

**Confirmed facts:**
- Sliding-window sizes are 512 tokens on E2B/E4B and 1024 on 12B/26B/31B.[6]
- The final layer is always global, ensuring that the output logits can condition on the full context after multiple rounds of compression and propagation.[6]
- Global layers use “unified K/V” (shared keys and values across heads) plus proportional RoPE (p-RoPE) to handle long context more efficiently.[6]

**Community observations:**
- Reddit and blog posts note that Gemma 4’s hybrid attention follows the same 5:1 ratio as Gemma 3 (five local layers per global layer), though Google doesn’t explicitly publish the ratio.[12][9]
- Practitioners report that long-context retrieval quality is significantly better than Gemma 3 at 128K+ tokens, which they attribute to refined RoPE scaling and hybrid attention tuning.[2][12]
### Context window and RoPE scaling
The official model card states that E2B/E4B support 128K tokens, while 12B, 26B, and 31B support 256K. For long-context stability, Gemma 4 uses proportional RoPE (p-RoPE), a variant of rotary position embeddings that scales angular frequencies to match the maximum target context.[10][6]

**Confirmed facts:**
- 128K context for E2B/E4B, 256K for 12B/26B/31B.[6]
- p-RoPE and unified K/V are applied in global layers to stabilize attention over long sequences and reduce KV tensor size.[6]

**Community observations:**
- Some deep-dive posts describe Gemma 4 as using “NTK-aware” RoPE scaling and “context-adaptive rotation matrices,” but these terms do not appear in the official docs; treat them as interpretive labels rather than guarantees.[12]
### KV-cache sharing
Gemma 4 introduces shared KV-cache layers, where the last N layers reuse a previous layer’s K/V tensors instead of computing their own. This is not the same as sharing KV across tokens; it is reusing KV across layers of the same attention type.[11][13]

**Confirmed facts (from Google docs and Google-linked posts):**
- Gemma 4 exposes a `num_kv_shared_layers` hyperparameter; the final `num_kv_shared_layers` transformer layers reuse KV from prior layers.[11]
- KV sharing is type-aware: global attention layers reuse KV from the last *global* layer, local layers from the last *local* layer, avoiding cross-type contamination.[13][11]
- Shared KV-cache reduces memory because fewer layers maintain distinct per-layer KV tensors, enabling longer context at similar VRAM budgets.[14][11]

**Community observations and caveats:**
- Some llama.cpp and local-LLM maintainers highlight that shared KV-cache complicates prompt caching and prefix reuse, causing re-evaluation of prompts until toolchains fully support Gemma 4’s scheme.[15][16]
- Users on r/LocalLLaMA note that the dense 31B model has very high KV-cache memory per token (e.g., 490KB/token at 8-bit), and that 26B A4B uses roughly half the memory for similar context lengths.[17]
### KV-cache memory calculations
The official overview provides memory requirements for the static weights only, excluding KV-cache. The KV-cache memory grows approximately linearly with:[4]

\( M_{KV} \propto L \times d_{head} \times H_{KV} \times N_{tokens} \),

where \(L\) is the number of layers, \(d_{head}\) is head dimension, \(H_{KV}\) is number of KV heads, and \(N_{tokens}\) is sequence length.

**Confirmed data points:**
- 31B dense: 60 layers, 256 head dimension has been cited in community profiling, explaining its large per-token KV footprint versus models with 128-d heads.[10][17]
- 26B A4B shares many architectural parameters but uses MoE, with anecdotal reports of roughly half the KV-cache memory for similar context compared to 31B.[17]

**Implications for backend engineers:**
- KV-cache memory dominates incremental cost at long contexts; for 256K context, expect KV-cache to exceed static weights by a large factor on 31B dense.
- MoE can be significantly more memory-efficient per active parameter because fewer experts are active per token, though all expert weights must still be loaded into device memory.[6][4]

***
## Tokenizer and vocabulary
### Tokenizer design
Gemma 4 uses a shared 262K-token vocabulary across all models. The tokenizer is an updated SentencePiece-style subword tokenizer, with changes to special tokens and chat templates compared to Gemma 3.[18][6]

**Confirmed facts:**
- Vocabulary size is 262K on all five models, including E2B/E4B and 26B/31B.[6]
- Tokenizer supports over 140 languages, matching the multilingual pre-training data.[1][6]
- Chat template uses standard `system`, `user`, and `assistant` roles, and Gemma 4 adds native `system` support and a `<|think|>` token to control internal reasoning output.[6]

**Community observations:**
- Several migration guides note that Gemma 4 changes a subset of special tokens and BOS/EOS conventions relative to Gemma 3, which can break older prompt code if not updated.[18]
### Tokenizer implications
For backend engineers:
- If you integrate Gemma 4 via vLLM, llama.cpp, or HF Transformers, use the official tokenizer from the Gemma 4 repositories rather than reusing Gemma 2/3 tokenizers.[4][19]
- Updating chat templates is essential when migrating fine-tuning recipes from Gemma 3; failing to do so can degrade performance or cause unexplained behavior in instruction following.[18]

***
## Training methodology
Google has not yet released a dedicated “Gemma 4 Technical Report” on arXiv, but the Gemma 4 model card and preceding Gemma technical reports provide a strong signal of the training pipeline.[6][20]
### Pretraining data and objectives
**Confirmed facts (Gemma 4 model card):**
- Pretraining data is a large-scale, multimodal mixture of web documents, code, mathematics, images, and audio, covering 140+ languages.[6]
- Data underwent extensive filtering for CSAM and sensitive personal information, plus quality filtering according to Google policies.[6]
- Models use standard autoregressive next-token prediction across all modalities, with images and audio transformed into token sequences.[6]

**Inferred from earlier Gemma technical report (Gemma 1/2/3):**
- Gemma predecessors used up to 6T tokens of text for pretraining and code-heavy mixtures to improve coding benchmarks.[8][20]
- Similar training infrastructure and recipes (optimizer, learning rate schedules, and data mixtures) are likely reused or incrementally improved, but exact numbers for Gemma 4 are not publicly documented yet.
### Training infrastructure
**Confirmed facts:**
- Gemma 4 is “built from Gemini 3 research and technology,” implying similar TPU-based training and scaling infrastructure.[1][5]
- Safety and robustness evaluations follow the same pipelines as Gemini models, with automated and human evaluations for harmful content and bias.[6]

**Community observations:**
- Blog posts and benchmarks emphasize that Gemma 4’s performance jump, especially on AIME 2026 and coding, is too large to be explained by architecture alone, suggesting improved data curation and curriculum, but Google has not quantified these changes.[3][21]

***
## Instruction tuning and “thinking mode”
### Instruction-tuned variants
Gemma 4 is released in both pretrained and instruction-tuned (“IT”) variants across all sizes. Benchmarks in the model card and launch blog refer to the IT models, especially for reasoning and coding tasks.[1][5][6]

Instruction tuning follows the pattern established by previous Gemma models and Gemini: supervised fine-tuning (SFT) on instruction-following and conversation datasets, followed by preference optimization (e.g., DPO/RLHF), though the exact algorithm is not named for Gemma 4.[6][20]
### Thinking mode and control tokens
Gemma 4 introduces an explicit “thinking” mode, controlled via a `<|think|>` token in the system prompt that triggers internal chain-of-thought generation before the final answer.[6]

**Confirmed facts:**
- Insert `<|think|>` at the start of the system prompt to enable thinking; remove to disable.[6]
- When enabled, the model outputs a “thought” channel then a final answer channel; when disabled, it still emits an empty thought channel in most variants.[6]
- Historical conversation turns must not include previous thought content, only final answers, to avoid context contamination.[6]

**Implications for infra:**
- Your chat stack must either strip the thought channel before showing output to end users or display thoughts only in developer/debug UIs.
- Logging and PII handling must treat thought content carefully, as thinking traces may contain user information or internal reasoning that you do not want persisted long-term.

***
## Multimodal architecture
### Dense multimodal variants (E2B/E4B/31B)
All Gemma 4 models support images; audio is supported on E2B, E4B, and the 12B unified model. Dense models other than 12B use separate lightweight encoders for vision (and audio, where applicable), whose outputs are projected into the LLM token embedding space.[1][6]

**Confirmed facts (model card & 12B blog):**
- Vision encoder parameters: ~150M for E2B/E4B, ~550M for 31B and 26B.[6]
- Audio encoder parameters: ~300M for E2B/E4B; 31B has no audio encoder.[6]
- Images are represented with a configurable visual token budget: 70, 140, 280, 560, or 1120 tokens, trading off detail versus compute.[6]
- Modality ordering best practice: images before text, audio after text.[6]
### Unified 12B architecture (encoder-free)
Gemma 4 12B Unified removes separate encoders and feeds images and audio directly into the decoder-only backbone via linear projections.[7]

**Confirmed facts:**
- No dedicated multimodal encoders; raw image patches and audio waveforms are projected into the token embedding space with lightweight linear modules.[7]
- This unifies modality processing so that all modalities share the same transformer layers, reducing latency and simplifying fine-tuning.[7]
- Designed to run on laptops or small servers with 16GB of VRAM/unified memory in quantized form.[7]

**Implications:**
- Fine-tuning multimodal tasks on 12B is simpler: single backbone to adapt versus separate encoders plus LLM.
- For dense 31B/26B, multimodal fine-tuning may require careful freezing or partially fine-tuning encoders to avoid overfitting.

***
## Memory characteristics and deployment sizing
### Static model memory
The official overview page provides approximate VRAM requirements for loading Gemma 4 models (weights only) under various precisions.[4]

| Model | BF16 (16-bit) | SFP8 (8-bit) | Q4_0 (4-bit) | Mobile | Mobile (text-only) |
|-------|---------------|--------------|--------------|--------|--------------------|
| E2B | 11.4 GB | 5.7 GB | 2.9 GB | 1.1 GB | 0.84 GB[4] |
| E4B | 17.9 GB | 8.9 GB | 4.5 GB | 2.5 GB | 2.2 GB[4] |
| 12B | 26.7 GB | 13.4 GB | 6.7 GB | – | –[4] |
| 26B A4B | 57.7 GB | 28.8 GB | 14.4 GB | – | –[4] |
| 31B | 69.9 GB | 34.9 GB | 17.5 GB | – | –[4] |

Google notes that these numbers include a 20% overhead but exclude runtime KV-cache and framework overhead.[4]
### Mobile and QAT-optimized variants
A dedicated blog post on Gemma 4 QAT describes mobile-optimized formats where E2B text-only variants can run under 1GB of memory by aggressively compressing embeddings and KV-cache.[22]

**Confirmed facts:**
- Gemma 4 offers QAT checkpoints for Q4_0 quantization across all sizes, with variants targeting llama.cpp (GGUF), vLLM compressed tensors, and mobile transformers stacks.[4]
- E2B text-only model (without PLE) requires <1GB memory in mobile format; KV-cache and embeddings are highly compressed and some modalities can be dropped to reduce footprint further.[22]
### Community KV-cache behavior
Community profiling shows KV-cache can dominate memory usage at high context lengths, especially on 31B dense.[16][17]

**Community findings:**
- Dense 31B in typical Q8 KV-cache setups may need ~490KB per token, yielding only ~115K tokens of context on 35GB of VRAM at 8-bit cache; switching to Q4 KV-cache is often required.[17]
- 26B A4B can reach ~128K context in f16 KV-cache on 24GB cards, while 31B struggles to exceed 8K–32K in many setups; this aligns with lower per-token KV footprint due to architecture differences.[17]
- Some engines initially fail to reuse KV-cache because shared KV layers break assumptions, forcing full prompt re-evaluation until those engines are updated.[15]

These are community observations and may vary with implementation and future optimizations.

***
## Quantization compatibility and QAT
### Official QAT support
Gemma 4 is designed for aggressive quantization with official quantization-aware training.[4]

**Confirmed facts:**
- QAT integrates 4-bit weight quantization into training (w4a16 style) so the quantized model closely matches the BF16 baseline.[4]
- Google publishes families like `gemma-4-*-qat-q4_0-gguf` for llama.cpp/LM Studio, `-w4a16-ct` for vLLM/SGLang, and mobile schemas like `wNa8o8` for edge devices.[4]
- QAT weights are available for E2B, E4B, 12B, 26B A4B, and 31B.[4]
### Community quantization behavior
**Community observations:**
- Users report that Gemma 4’s dense models, especially 31B, are somewhat sensitive to KV-cache quantization; Q4_0 KV may noticeably degrade reasoning quality versus Q8_0 KV, whereas 26B A4B tolerates more aggressive KV quantization.[23]
- Compression-focused techniques (turbo quantization, SWA-specific KV compression) are being rapidly developed in llama.cpp and similar engines, improving effective context lengths at low precision.[16][23]

When planning production deployment, you should verify target quantization schemes (weights + KV) using your own evaluation suites; QAT improves robustness, but domain-specific workloads can still be sensitive.

***
## Benchmarks and comparative performance
### Official benchmarks vs Gemma 3
The Gemma 4 model card includes direct comparisons with Gemma 3 27B:[6]

| Benchmark | Gemma 3 27B | Gemma 4 31B | Gemma 4 26B A4B |
|-----------|------------|-------------|------------------|
| MMLU Pro | 67.6% | 85.2% | 82.6% |
| AIME 2026 (no tools) | 20.8% | 89.2% | 88.3% |
| LiveCodeBench v6 | 29.1% | 80.0% | 77.1% |
| GPQA Diamond | 42.4% | 84.3% | 82.3% |
| BigBench Extra Hard | 19.3% | 74.4% | 64.8% |
| MMMLU | 70.7% | 88.4% | 86.3% |

These numbers show large jumps in math, coding, and agentic benchmarks, with Gemma 4 31B performing at or above much larger open models on multiple leaderboards.[2][5][6]
### External deployment-aware evaluation
An independent deployment-aware evaluation compares Gemma 4 E4B and 26B A4B with other open reasoning models, considering latency, VRAM, and accuracy across ARC-Challenge, GSM8K, MATH, and TruthfulQA.[24]

**Key findings:**
- Gemma 4 26B A4B with zero-shot prompting achieves the highest weighted aggregate score (0.794) among the evaluated models.[24]
- Gemma 4 E4B is near the Pareto frontier across multiple prompting strategies, with substantially lower latency and memory, making it a strong practical choice for constrained deployments.[24]

These results support Google’s claim that Gemma 4 delivers high intelligence-per-parameter and that E4B offers an attractive tradeoff between quality and resource usage.

***
## Differences from Gemma 2 and Gemma 3
The main differences between Gemma 4 and earlier generations span architecture, context, multimodality, licensing, and deployability.
### Feature comparison table
| Dimension | Gemma 2 | Gemma 3 | Gemma 4 |
|----------|---------|---------|---------|
| License | Custom restricted | Custom restricted | Apache 2.0[18][5] |
| Architectures | Dense only | Dense only | Dense + MoE + Unified multimodal[6][18] |
| Max context | 8K–32K (typical) | Up to 128K | 128K (E2B/E4B), 256K (12B/26B/31B)[6][18] |
| Multimodality | Mostly text | Text, image | Text, image, audio, video (subset)[1][6] |
| Audio input | No | No | E2B, E4B, 12B unified[6][7] |
| Architecture tricks | Standard decoders | Hybrid local/global attention | Hybrid attention + shared KV + PLE (small) + unified multimodal (12B)[6][11] |
| Quantization | PTQ, partial | PTQ | Official QAT (Q4_0, w4a16, mobile)[4] |
| System prompt | Custom template | Custom | Native `system` role, `<|think|>` reasoning token[6] |
| Benchmarks | Strong but trailing | Strong | Matches or exceeds many >100B open models on math/coding[6][21] |
### Architectural evolution
**From Gemma 2 → Gemma 3:** introduction of long-context hybrid attention, better RoPE scaling, and improved safety, but still dense-only and custom-licensed.[8][20]

**From Gemma 3 → Gemma 4:**
- MoE 26B with 3.8B active parameters for better speed and memory.[2][6]
- Shared KV-cache and unified K/V to reduce memory at long contexts.[6][11]
- PLE for small effective models (E2B/E4B) to push intelligence to mobile edge.[11][6]
- Unified encoder-free multimodal 12B variant.[7]
- Native audio in small models and 12B; extended multimodal capabilities including video and variable-resolution images.[1][6]
- Apache 2.0 license opening up unrestricted commercial use.[18][5]

***
## Fine-tuning and customization considerations
### Fine-tuning approaches
Gemma 4 supports full fine-tuning and parameter-efficient fine-tuning (PEFT) using tools like Keras, TRL, vLLM, Unsloth, and Vertex AI.[5][19]

**Confirmed facts/best practices from docs and ecosystem guides:**
- Use QAT-unquantized checkpoints for highest quality full-precision fine-tuning; use QAT Q4_0 for PEFT when targeting low-precision deployment.[4]
- For large models (26B/31B), PEFT methods like LoRA/QLoRA are strongly recommended due to memory requirements; full finetune typically requires multi-GPU or TPU pods.[3][4]
- For 12B unified, fine-tuning a single backbone allows task-specific multimodal adaptation; freezing or partially fine-tuning vision/audio projections is a common pattern.[7]
### Special considerations (KV sharing and PLE)
**Shared KV-cache:**
- When extending serving engines or custom kernels, ensure KV sharing is implemented according to Gemma 4’s type-aware scheme; naïvely duplicating KV state per layer will increase memory and break the intended efficiency.[11][14]
- For inference-time adaptation (prefix-tuning, prompt caching), test that your framework’s KV reuse is compatible; several engine authors reported initial incompatibilities.[15]

**Per-Layer Embeddings (PLE):**
- PLE is used only in smaller E2B/E4B models, not in 26B/31B.[13][11]
- PLE introduces per-layer embedding tables and gating; PEFT methods must either:
  - include PLE-specific layers in adaptation (risking increased memory), or
  - treat PLE as frozen and only adapt downstream projection layers.
- Community experiments suggest that freezing PLE while fine-tuning standard attention/MLP layers yields good results for many tasks, but detailed ablations are not yet widely published.[11]
### Instruction tuning and safety alignment
For further instruction tuning:
- Respect Google’s guidance that Gemma 4’s base models are not safety-aligned; deploying raw pretrained variants may produce unsafe outputs.[6]
- Use instruction-tuned variants as the base for additional domain adaptation; this keeps safety behavior closer to the original distribution.[20][6]

***
## Inference behavior and production deployment
### Latency, throughput, and speculative decoding
Gemma 4 includes native multi-token prediction (MTP) draft models for speculative decoding, significantly improving tokens-per-second when supported by the serving engine.[7][4]

**Confirmed facts:**
- Each size ships with a matching drafter model (assistant) for speculation.[4]
- vLLM, SGLang, and other engines are adding support for Gemma 4’s MTP workflow.[19][4]

In practice, speculative decoding can yield substantial end-to-end latency gains, especially for larger models and long generations, with minimal quality loss.
### Deployment patterns and recommendations
**Edge/mobile (E2B/E4B):**
- Use mobile QAT formats (`-mobile-transformers`/`-mobile-ct`) with LiteRT-LM or Android ML Kit.[4][22]
- Drop modalities you don’t need (e.g., audio) to reduce memory; E2B text-only can run under 1GB.[22]
- Set conservative context windows (e.g., 8K–32K) for responsiveness; 128K is technically supported but may be overkill for most on-device tasks.[6]

**Laptop/workstation (12B unified):**
- Use Q4_0 or SFP8 weights to fit within 16–24GB VRAM; 12B unified is explicitly designed for this hardware tier.[7][4]
- Exploit unified multimodal architecture to build single-model pipelines for text+vision+audio tasks; this simplifies infra.[7]

**Server (26B A4B / 31B):**
- For latency-sensitive workloads with moderate context, prefer 26B A4B; its active parameter count (3.8B) yields higher throughput on the same GPU compared to 31B dense.[2][24][6]
- For maximum quality at the cost of higher latency and memory, choose 31B dense.[5][6]
- Use QAT Q4_0 plus speculative decoding in vLLM/SGLang to achieve high throughput while maintaining quality.[24][4]
### Operational considerations
**Prompting and system prompts:**
- Use the official Gemma 4 chat template and include `system` role messages; this is part of the model’s intended interface.[4][6]
- Use `<|think|>` selectively; for low-latency use cases, disable thinking or only enable for complex queries, as thinking can increase tokens generated.[6]

**Logging and observability:**
- Track KV-cache memory per request and overall VRAM usage; long contexts can cause sudden OOMs, especially when mixing many concurrent requests.[16][4]
- Monitor quantization-induced errors by comparing outputs from QAT models with full-precision baselines on a rolling evaluation set.[23][4]

**Scaling strategies:**
- For high-concurrency APIs, use 26B A4B with w4a16-ct compressed tensors on GPU servers to maximize throughput; this configuration was explicitly optimized for high-concurrency serving.[24][4]
- For multi-tenant environments, carefully evaluate KV-cache sharing and quantization strategies to balance isolation with efficiency; some community tuning tricks assume single-tenant usage.[16]

***
## Trade-off analysis for backend engineers
### Architecture/size vs hardware budget
- **E2B/E4B:** Best when you must deploy on mobile or low-end edge hardware; PLE and KV sharing maximize capability per byte but increase architectural complexity slightly.[6][22]
- **12B unified:** Sweet spot for laptop/workstation deployments with full multimodal capability and simpler unified architecture; strong candidate for IDE assistants and small-scale agents.[7][24]
- **26B A4B:** Optimized for throughput and deployment-aware reasoning; ideal for GPU-backed APIs where you want high quality but also high QPS.[24][6]
- **31B dense:** Highest open quality from Gemma 4 family; suitable for smaller-scale, high-value workloads (e.g., internal tools, research) where you can afford more VRAM and latency.[5][6]
### Dense vs MoE
| Aspect | Dense 31B | 26B A4B MoE |
|--------|-----------|-------------|
| Active params | 30.7B | 3.8B[6] |
| Quality | Slightly higher on most benchmarks | Slightly lower but close[6] |
| Latency | Higher (more MACs per token) | Lower (fewer active params)[2][24] |
| VRAM (weights) | ~70GB BF16 | ~58GB BF16[4] |
| KV-cache | Large per-token | Smaller per-token[17] |
| Best use | Max-quality agents, offline tools | High-throughput APIs, routing ensembles |
### Long context vs throughput
- Long contexts (128K–256K) are a core selling point but come with steep KV-cache costs, especially on 31B.[6][17]
- For typical production workloads (chat, code assistance), capping context at 8K–32K and using retrieval-augmented generation (RAG) is far more efficient than pushing to 256K.[24][14]
- Use long context when you genuinely need holistic reasoning over large corpora (e.g., whole repositories, long documents), and provision additional VRAM accordingly.

***
## Confirmed facts vs community observations
### Confirmed from Google model card/docs/blogs
- Model sizes, architectures (dense/MoE/unified), and exact parameter counts.[7][4][6]
- Context windows (128K for E2B/E4B; 256K for 12B/26B/31B).[6]
- Hybrid attention with sliding-window + global layers, final layer always global.[6]
- p-RoPE and unified K/V for global layers.[6]
- Multimodality: all models support images; E2B/E4B/12B support audio; video is handled as frames.[1][6]
- Vision/audio encoder parameter sizes, and encoder-free architecture of 12B unified.[7][6]
- Shared KV-cache and PLE (small models only) as architectural optimizations.[11][6]
- QAT support for Q4_0, compressed tensors, and mobile formats.[4][22]
- Benchmarks versus Gemma 3 and other open models on AIME, LiveCodeBench, MMLU, etc.[5][6]
- Apache 2.0 licensing and supported tooling ecosystem (vLLM, llama.cpp, etc.).[19][5]
### Community-derived observations (treat with caution)
- Specific head dimensions (e.g., 256) and descriptive labels like “NTK-aware RoPE” and “context-adaptive rotation matrices.”[12][10]
- Exact 5:1 ratio of local vs global layers; while consistent with Gemma 3, it is inferred from configs, not official text.[9]
- Detailed behaviors of KV-cache at extreme contexts (e.g., 490KB/token on 31B), which depend heavily on engine implementation and quantization choices.[16][17]
- Relative sensitivity of 31B vs 26B to KV-cache quantization; multiple Reddit analyses suggest 26B is more robust, but these are empirical reports, not controlled studies.[23]
- Practical issues around cache reuse and latency in specific engines (llama.cpp) due to shared KV-cache implementation details.[15]

Backend engineers should treat community data as valuable early signals, but validate them in their own environment and keep an eye on updates from engine maintainers and Google.

***
## Practical deployment checklist
For backend engineers transitioning into AI infrastructure, the following checklist summarizes key steps when adopting Gemma 4:

1. **Choose the right size and architecture** based on hardware and latency budget (E2B/E4B for edge, 12B for workstation multimodal, 26B A4B for throughput, 31B for quality).[4][6]
2. **Pick an engine with first-class Gemma 4 support** (vLLM, SGLang, llama.cpp, MLX, Ollama) and verify it understands Gemma 4’s tokenizer, chat template, KV sharing, and MTP drafters.[5][19]
3. **Plan GPU/TPU memory** with both static weights and KV-cache: use Google’s baseline table for weights and simulate KV-cache growth for your target context and batch size.[14][4]
4. **Decide on quantization strategy**: start with QAT Q4_0 weights and Q8 KV-cache, then experiment with more aggressive KV quantization while tracking quality degradation on your own benchmarks.[23][4]
5. **Integrate thinking mode** via `<|think|>` token only where extra reasoning is worth the latency; always strip thought channel from user-visible output.[6]
6. **Use instruction-tuned variants** as bases for additional fine-tuning, and ensure downstream data and safety policies align with Google’s usage guidance.[6][20]
7. **Implement observability**: monitor per-request VRAM, context length, latency, and quantization configuration; log failures due to KV-cache or OOM to refine capacity planning.[24][16]
8. **Iterate**: use community findings (e.g., MoE vs dense tradeoffs, KV cache tuning) as starting points but validate with your datasets and workloads.

With this approach, Gemma 4 can serve as a strong backbone for local-first, high-quality AI services that remain under your operational control while approximating the capabilities of much larger frontier models.