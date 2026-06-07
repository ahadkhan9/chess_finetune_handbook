# 02 Qlora Peft - Perplexity Research

> [!NOTE]
> This file is dedicated to research from Perplexity regarding 02 Qlora Peft.

## Research Focus & Requirements
Conduct a deep engineering research study on:
* LoRA
* QLoRA
* PEFT
* Adapter tuning

The goal is to understand exactly how modern fine-tuning works internally.

Focus on:
* mathematical intuition
* matrix decomposition
* low-rank adaptation
* memory savings calculations
* optimizer state impact
* quantization interaction
* NF4
* Double Quantization
* Gradient checkpointing interactions

Compare:
* Full Fine-Tuning
* LoRA
* QLoRA
* DoRA
* LoRA+
* VeRA
* Other modern adapter methods

Research latest developments from 2025–2026.

Include:
* implementation details
* memory formulas
* VRAM budgeting examples
* real-world benchmarks
* failure modes
* scaling limits

## Research Content
Modern fine‑tuning of LLMs is largely “low‑rank updates on a frozen backbone plus aggressive quantization and careful optimizer engineering.” LoRA, QLoRA, DoRA, LoRA+, VeRA, and newer adapter variants make different trade‑offs in how they parameterize that low‑rank subspace, how many parameters they touch, and how they interact with quantization and optimizer states. [arxiv](https://arxiv.org/abs/2106.09685)

Below is a documentation‑style deep dive.

***

## 1. Baseline: full fine‑tuning

Consider a linear weight \(W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}\). Full fine‑tuning updates all entries of \(W\) with an optimizer like AdamW.

### Memory and optimizer states

For each trainable parameter, Adam stores:

- Weight
- Gradient
- First moment (m)
- Second moment (v)

If you train in bf16:

- Weight: 2 bytes
- Gradient: 2 bytes (sometimes transient, but often resident for speed)
- m and v: typically 4 bytes each (fp32)  
  ⇒ roughly \(2 + 2 + 4 + 4 = 12\) bytes per trainable parameter in practice (some implementations reuse memory, but 8–12 bytes is common).  

So memory for parameters and optimizer states is approximately

\[
M_{\text{full}} \approx P \cdot \beta_{\text{full}} \quad\text{bytes} \tag{1}
\]

where \(P\) is total parameter count and \(\beta_{\text{full}}\) is bytes per parameter (≈ 8–12). Activations for backprop and gradient checkpointing add a similar‑order term, but those depend on sequence length and batch size rather than just model size. [arxiv](https://arxiv.org/abs/2305.14314)

Example: LLaMA 7B full FT (bf16):

- 7B params × ~2 bytes (weights) ≈ 14 GB just for weights.
- With gradients + Adam states and activations, practitioners report needing multi‑GPU setups (2×30 GB, 4×22 GB, etc.) to fine‑tune 7B with standard tooling. [sebastianraschka](https://sebastianraschka.com/blog/2023/llm-finetuning-lora.html)

For a 70B model in bf16, full FT can require on the order of hundreds of GB of VRAM (e.g., ~280 GB cited for a 70B model with Adam and activations) — hence the need for PEFT. [ikangai](https://www.ikangai.com/lora-without-regret-a-practitioners-guide-to-reliable-fine-tuning/)

***

## 2. LoRA: low‑rank adaptation as matrix decomposition

### Core parameterization

LoRA freezes the pre‑trained weight \(W_0\) and learns a low‑rank update \(\Delta W\) in the form:

\[
W = W_0 + \Delta W,\quad \Delta W = B A \tag{2}
\]

with

- \(A \in \mathbb{R}^{r \times d_{\text{in}}}\)
- \(B \in \mathbb{R}^{d_{\text{out}} \times r}\)
- Rank \(r \ll \min(d_{\text{in}}, d_{\text{out}})\). [arxiv](https://arxiv.org/abs/2106.09685)

Sometimes a scale \(\alpha/r\) is applied: \(\Delta W = \frac{\alpha}{r} B A\). [huggingface](https://huggingface.co/docs/peft/developer_guides/lora)

This mimics a truncated SVD: any matrix \(M\) has \(M \approx U_r \Sigma_r V_r^\top\), a rank‑\(r\) approximation capturing the most important directions. LoRA assumes the *task‑specific* update \(\Delta W\) is approximately low rank — i.e., you mostly need to tweak a few dominant directions in feature space. [arxiv](https://arxiv.org/abs/2106.09685)

Trainable parameters per adapted matrix:

\[
P_{\text{LoRA,layer}} = r\,(d_{\text{in}} + d_{\text{out}}) \tag{3}
\]

Comparing to full \(d_{\text{out}} d_{\text{in}}\), this is a rank‑like factor reduction.

### Memory and optimizer impact

With LoRA:

- Base weights \(W_0\) are frozen; no gradients, no optimizer states.
- Only LoRA matrices \(A,B\) are trainable, with their own gradients and optimizer states.

If we denote total LoRA parameters by \(P_{\text{LoRA}}\), the optimizer‑state memory is

\[
M_{\text{LoRA-params}} \approx P_{\text{LoRA}} \cdot \beta_{\text{LoRA}} \tag{4}
\]

where \(\beta_{\text{LoRA}}\) is again ~8–12 bytes per trainable parameter depending on implementation. Base model storage is still required (e.g., 16‑bit), but that’s read‑only and does not scale with number of tasks or adapters. [sebastianraschka](https://sebastianraschka.com/blog/2023/llm-finetuning-lora.html)

Because \(P_{\text{LoRA}} \ll P\), optimizer state memory is reduced by 1–3 orders of magnitude. Hu et al. report up to a 10,000× reduction in trainable parameters and ~3× GPU memory savings vs full FT for GPT‑3‑scale models. [arxiv](https://arxiv.org/abs/2106.09685)

### Practical numbers

- For LLaMA 7B (23 GB bf16 checkpoint), a LoRA adapter with rank \(r=8\) can be as small as ~8 MB of weights; full checkpoint remains 23 GB but is shared across tasks. [sebastianraschka](https://sebastianraschka.com/blog/2023/llm-finetuning-lora.html)
- For Llama 2 70B, a rank‑32 LoRA adapter touches only ~0.1% of parameters, reducing VRAM from ~280 GB (full FT bf16) to ~40 GB on an A100 80 GB for a math‑reasoning task. [ikangai](https://www.ikangai.com/lora-without-regret-a-practitioners-guide-to-reliable-fine-tuning/)

### Implementation details (PEFT)

In Hugging Face PEFT, a typical LoRA config for attention Q,V projections looks like: [huggingface](https://huggingface.co/docs/peft/developer_guides/lora)

```python
from peft import LoraConfig, get_peft_model

config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
)
model = get_peft_model(base_model, config)
```

QLoRA‑style setups often extend `target_modules` to include all linear layers (attention + MLP), which empirical work shows is key to match full FT. [huggingface](https://huggingface.co/docs/peft/developer_guides/lora)

### Failure modes and scaling limits

Recent analyses show:

- LoRA underperforms full FT on challenging programming and math tasks, even though it “forgets less” (less catastrophic forgetting of pre‑training) — consistent with a capacity limit in the low‑rank subspace. [arxiv](https://arxiv.org/html/2405.09673v1)
- LoRA is highly sensitive to learning rate; suboptimal LR scheduling can cause either under‑utilization (barely learning) or instability. [arxiv](https://arxiv.org/html/2405.09673v1)
- Empirical “LoRA Without Regret” work suggests:
  - Limiting LoRA to attention only underperforms by 5–15% on downstream metrics vs full FT; adding MLP adapters closes most of the gap. [ikangai](https://www.ikangai.com/lora-without-regret-a-practitioners-guide-to-reliable-fine-tuning/)
  - Rank acts as a capacity knob; e.g., rank‑32 on a 7B model matched full FT up to ~50k samples, but needed higher ranks (64–128) for larger datasets. [ikangai](https://www.ikangai.com/lora-without-regret-a-practitioners-guide-to-reliable-fine-tuning/)
- Theoretical work shows LoRA’s gradient structure admits specialized low‑rank algorithms and yields approximation thresholds; beyond certain complexity, low rank becomes a bottleneck. [openreview](https://openreview.net/pdf/03df46cbfde4cae68ec05904b7a9486a7b36bd74.pdf)

***

## 3. QLoRA: LoRA + 4‑bit NF4 + double quantization

QLoRA compresses the *base* model into 4‑bit precision while training LoRA adapters in 16‑bit, enabling 33B–65B models to be fine‑tuned on a single 48 GB GPU. [huggingface](https://huggingface.co/blog/4bit-transformers-bitsandbytes)

### Storage vs compute types

- Storage type: NF4 (4‑bit NormalFloat) for base weights.
- Compute type: bf16/fp16/fp32 for matmuls and gradient computations.
- Trainable parameters: LoRA adapters in bf16/fp16 with Adam states. [apxml](https://apxml.com/courses/fine-tuning-adapting-large-language-models/chapter-4-parameter-efficient-fine-tuning/qlora-introduction)

Forward/backward:

1. Quantized weights \(w_q \in \text{NF4}\) are dequantized blockwise to the compute dtype.
2. Matmul uses dequantized weights + LoRA updates.
3. Gradients are only computed for LoRA parameters, not for \(W_0\). [apxml](https://apxml.com/courses/fine-tuning-adapting-large-language-models/chapter-4-parameter-efficient-fine-tuning/qlora-introduction)

### NF4 mathematically

NF4 is a 4‑bit codebook optimized for Gaussian weights:

- 16 code levels \(q_i\) chosen so each represents equal probability mass under \(N(0,1)\):  

  \[
  q_i = \frac{1}{2}\left[Q\left(\frac{i}{17}\right) + Q\left(\frac{i+1}{17}\right)\right],\quad i=0,\dots,15 \tag{5}
  \]

  where \(Q\) is the quantile function (inverse CDF) of \(N(0,1)\). [emergentmind](https://www.emergentmind.com/topics/4-bit-normalfloat-nf4-quantization)
- Weights are normalized per block by absmax \(M = \max_j |w_j|\), then quantized: \(x_j = w_j / M\), \(x_j \to \text{nearest }q_i\). [emergentmind](https://www.emergentmind.com/topics/4-bit-normalfloat-nf4-quantization)
- Codebook is rescaled to \([-1,1]\), with exact zero and more levels near zero to match typical weight distributions. [hexdocs](https://hexdocs.pm/viva_tensor/viva_tensor/quant/nf4.html)

This non‑uniform, distribution‑aware design reduces quantization error compared to uniform INT4, often ~2× lower error for Gaussian weights. [apxml](https://apxml.com/courses/quantized-llm-deployment/chapter-1-advanced-llm-quantization-fundamentals/low-bit-quantization-techniques)

### Double quantization

Standard NF4 requires:

- 4 bits/weight for quantized data
- A scale (e.g., fp16) per block of B weights → \(\approx 16/B\) bits/weight for the scale. [hexdocs](https://hexdocs.pm/viva_tensor/viva_tensor/quant/nf4.html)

Double quantization in QLoRA additionally quantizes the scales themselves in a second stage (e.g., FP8‑like), reducing scale storage from ~0.5 bits/weight to ~0.127 bits/weight at block size 64. [emergentmind](https://www.emergentmind.com/topics/4-bit-normalfloat-nf4)

From Dettmers et al. and detailed NF4 docs:

- NF4 base compression: ≈ 32/4 = 8× theoretical.
- With block scales: ~7.5× effective.
- With double quantization: ~7.8× effective; overhead per weight goes from ~1 bit to ~0.627 bits (data + scale), so total ~4.627 bits per parameter. [emergentmind](https://www.emergentmind.com/topics/4-bit-normalfloat-nf4)

### Memory implications

Let \(P\) be model params, and \(P_{\text{LoRA}}\) adapter params. Roughly:

- Base model storage:

  \[
  M_{\text{base,QLoRA}} \approx P \cdot \frac{4.627}{8}\; \text{bytes} \approx 0.578 P \;\text{bytes}. \tag{6}
  \]

  Compared to 2 bytes/param in bf16, that’s ~3.4× savings on weights alone, plus you avoid gradients and optimizer states for \(W_0\). [huggingface](https://huggingface.co/blog/4bit-transformers-bitsandbytes)

- LoRA adapters + optimizer:

  \[
  M_{\text{LoRA,QLoRA}} \approx P_{\text{LoRA}} \cdot \beta_{\text{LoRA}} \tag{7}
  \]

Total training memory is \(M_{\text{base,QLoRA}} + M_{\text{LoRA,QLoRA}} + M_{\text{activations}}\).

### Concrete VRAM examples

Reported in QLoRA and follow‑up guides:

- A 65B model fine‑tuned on a single 48 GB GPU using QLoRA with NF4, double quantization, and paged optimizers, while matching 16‑bit FT performance on instruction‑following benchmarks. [medium](https://medium.com/@tonytong.ai/interactive-study-with-conversation1st-ai-qlora-efficient-finetuning-of-quantized-llms-7b50cb31ea19)
- A 7B model that used >50 GB for 16‑bit FT can be fine‑tuned with QLoRA on a 24 GB GPU; 4‑bit base weights consume ≈ 4 GB, with LoRA and optimizer states adding a few hundred MB. [mbrenndoerfer](https://mbrenndoerfer.com/writing/qlora-efficient-finetuning-quantized-language-models)

Hugging Face bitsandbytes integration:

```python
from transformers import BitsAndBytesConfig, AutoModelForCausalLM

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype="bfloat16",
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-13b-chat-hf",
    quantization_config=bnb_config,
)
```

This sets NF4 with double quantization and bf16 compute; LoRA is then applied via PEFT on top. [huggingface](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes)

### Gradient checkpointing and paged optimizers

QLoRA specifically addresses interactions between gradient checkpointing and optimizer states:

- Gradient checkpointing reduces activation memory by recomputing activations in the backward pass, but can cause *spikes* when optimizer states are updated, since all adapter parameters’ states may be touched at once. [mbrenndoerfer](https://mbrenndoerfer.com/writing/qlora-efficient-finetuning-quantized-language-models)
- Paged optimizers (e.g., in bitsandbytes) page optimizer state between GPU and CPU using unified memory, avoiding GPU OOM during these spikes without changes to model code. [linkedin](https://www.linkedin.com/pulse/trends-llms-qlora-efficient-finetuning-quantized-vijay)

This makes QLoRA particularly robust in low‑VRAM settings with checkpointing enabled.

### Performance

Dettmers et al. show:

- Guanaco models (QLoRA‑fine‑tuned LLaMA/T5 variants) achieve ~99.3% of ChatGPT quality on Vicuna benchmark, with 4‑bit QLoRA matching 16‑bit LoRA and full FT on multiple instruction‑following tasks. [arxiv](https://arxiv.org/abs/2305.14314)
- Follow‑up guides confirm that 4‑bit QLoRA with NF4 and double quantization can match 16‑bit LoRA performance across varied datasets, given appropriate hyperparameters. [medium](https://medium.com/@tonytong.ai/interactive-study-with-conversation1st-ai-qlora-efficient-finetuning-of-quantized-llms-7b50cb31ea19)

***

## 4. Classical adapters and PEFT more broadly

Adapter tuning inserts small bottleneck MLPs into each transformer block:

\[
h \mapsto h + W_{\text{up}} \sigma(W_{\text{down}} h),
\]

with \(W_{\text{down}} \in \mathbb{R}^{b \times d}\), \(W_{\text{up}} \in \mathbb{R}^{d \times b}\), and bottleneck \(b \ll d\). This is again a low‑rank‑like update but implemented as a non‑linear residual pathway. Parameter count per layer is \(2db\), comparable to LoRA with rank \(r = b\). [pub.towardsai](https://pub.towardsai.net/parameter-efficient-finetuning-peft-and-adapter-modules-in-transformers-784230ef5a10)

Empirical comparisons:

- On LLaMA 7B, adapter‑style modules and LoRA have similar RAM footprints (~21–22 GB for bf16 fine‑tuning on a single A100) with slight differences in throughput. [sebastianraschka](https://sebastianraschka.com/blog/2023/llm-finetuning-lora.html)
- In Fourier operator models (LOMs) for PDEs, researchers found LoRA can perform poorly compared to adapters; stacked LoRA incurs a depth‑amplified lower bound on approximation error in Fourier layers, while adapters retain universal approximation and achieve exponentially decaying error with bottleneck width. [neurips](https://neurips.cc/virtual/2025/poster/119790)

PEFT surveys now classify methods into:

- Additive (adapters, LoRA, VeRA, VB‑LoRA),
- Reparameterization,
- Selective/partial fine‑tuning (e.g., only bias or top layers). [arxiv](https://arxiv.org/html/2504.13822v1)

***

## 5. DoRA: decomposing magnitude and direction

DoRA (“Weight‑Decomposed Low‑Rank Adaptation”) decomposes each weight matrix into magnitude and direction and applies LoRA only to the *direction* component. [arxiv](https://arxiv.org/abs/2402.09353)

### Parameterization

Simplified:

1. Decompose \(W_0\):

   - Compute a per‑row (or per‑column) norm vector \(g = \|W_0\|\) (magnitude).
   - Normalize direction \(V_0 = W_0 / g\).

2. Learn:

   \[
   V = V_0 + \Delta V,\quad \Delta V = B A \quad (\text{LoRA in directional space}) \tag{8}
   \]

3. Recompose:

   \[
   W = \text{diag}(g)\,V. \tag{9}
   \]

Intuition: magnitude and direction play different roles; allowing low‑rank flexibility in direction while preserving magnitude structure improves optimization stability and capacity.

### Performance

DoRA consistently outperforms LoRA on LLaMA, LLaMA‑2, and LLaMA‑3 across commonsense reasoning, vision‑language tasks, and instruction‑following. [arxiv](https://arxiv.org/html/2402.09353v5)

Example results (LLaMA‑7B and LLaMA2‑7B): [arxiv](https://arxiv.org/html/2402.09353v5)

- LLaMA‑7B:

  - LoRA (2.31% params): score 5.1.
  - DoRA (2.33% params): score 5.5.
  - VeRA (0.02% params): score 4.3.
  - DVoRA (DoRA + VeRA random low‑rank): 0.04% params, score 5.0.

- LLaMA2‑7B:

  - LoRA: score 5.7.
  - DoRA: 6.0.
  - VeRA: 5.5.
  - DVoRA: 6.0.

DoRA even outperforms full FT on some tasks (e.g., +0.7–1.1 points averaged over certain VL benchmarks), suggesting the decomposition acts as an inductive bias. [arxiv](https://arxiv.org/html/2402.09353v5)

### Implementation (PEFT)

PEFT exposes DoRA via `use_dora=True` in `LoraConfig`; DoRA currently supports embedding, linear, and Conv2d layers. There is minimal inference overhead when weights are merged post‑training. [huggingface](https://huggingface.co/docs/peft/developer_guides/lora)

DoRA can also be combined with VeRA, yielding “DVoRA”, which uses VeRA’s parameter sharing plus DoRA’s decomposition to reach LoRA‑level performance with VeRA‑level parameter counts. [arxiv](https://arxiv.org/html/2402.09353v5)

***

## 6. LoRA+: separate learning rates for A and B

LoRA+ is a minimal but impactful tweak: use different learning rates for A and B. [linkedin](https://www.linkedin.com/posts/rohan-paul-ai_standard-lora-where-adapter-matrices-activity-7189981173945622528-1Vqr)

### Motivation and math

Standard LoRA uses the same learning rate \(\eta\) for both matrices in \(\Delta W = B A\). Scaling‑limit analysis shows this is suboptimal for wide networks; gradient contributions for A and B scale differently with width, so a single learning rate fails to exploit full feature‑learning capacity. [arxiv](https://arxiv.org/abs/2402.12354)

LoRA+ proposes:

\[
\eta_B = \lambda\,\eta_A,\quad \lambda \gg 1 \tag{10}
\]

In practice, \(\lambda \approx 24\) works well across models. [linkedin](https://www.linkedin.com/posts/rohan-paul-ai_standard-lora-where-adapter-matrices-activity-7189981173945622528-1Vqr)

Intuition: B maps low‑rank space into output space and should adapt more aggressively; A shapes the “input directions” more slowly.

### Empirical effects

- 1–2% improvements in test accuracy across RoBERTa, GPT‑2, LLaMA compared to vanilla LoRA at same compute. [arxiv](https://arxiv.org/abs/2402.12354)
- Up to ~2× faster convergence (lower loss versus steps) at equal compute budgets. [arxiv](https://arxiv.org/abs/2402.12354)

LoRA+ has no inference cost versus LoRA — it’s purely an optimizer configuration change. PEFT v0.13.0 adds a helper to initialize optimizers accordingly. [github](https://github.com/huggingface/peft/releases/tag/v0.13.0)

***

## 7. VeRA: scaling via random shared projections

VeRA (“Vector‑based Random Matrix Adaptation”) further shrinks parameter counts by sharing low‑rank matrices across layers and training only scaling vectors. [aiexpjourney.substack](https://aiexpjourney.substack.com/p/vera-parameter-efficient-fine-tuning-algorithm-with-10x-smaller-training-parameters-than-lora-eeac2ab0c9f5)

### Parameterization

For each adapted weight \(W\):

1. Sample random matrices \(A \in \mathbb{R}^{r \times d_{\text{in}}}\), \(B \in \mathbb{R}^{d_{\text{out}} \times r}\) once, freeze and *share* them across layers.
2. Learn layer‑specific diagonal scaling matrices \(\Lambda_b, \Lambda_d\) implemented via trainable vectors \(b, d\).  
3. Low‑rank update becomes something like:

   \[
   \Delta W = \Lambda_b B A \Lambda_d. \tag{11}
   \]

Trainable parameters per layer are then just two vectors (rows/columns), not full matrices. [huggingface](https://huggingface.co/docs/peft/package_reference/vera)

### Memory and storage

- For smallest rank \(r=1\), VeRA uses about half the trainable parameters of LoRA; as rank increases, LoRA’s parameters grow as \(O(r d)\) per layer, whereas VeRA’s growth is only in the small scaling vectors. [aiexpjourney.substack](https://aiexpjourney.substack.com/p/vera-parameter-efficient-fine-tuning-algorithm-with-10x-smaller-training-parameters-than-lora-eeac2ab0c9f5)
- The frozen random matrices can be regenerated from a seed; with `save_projection=False` in PEFT’s `VeraConfig`, checkpoints store only scaling vectors plus a PRNG seed — leaving large projections implicit. [huggingface](https://huggingface.co/docs/peft/package_reference/vera)

This is especially attractive for per‑user adapters at massive scale: you store only a tiny adapter per user.

### Performance

- VeRA maintains similar or slightly worse performance than LoRA at much lower parameter counts. [aiexpjourney.substack](https://aiexpjourney.substack.com/p/vera-parameter-efficient-fine-tuning-algorithm-with-10x-smaller-training-parameters-than-lora-eeac2ab0c9f5)
- When combined with DoRA (DVoRA), it reaches LoRA‑level performance with much fewer trainable parameters, as shown in DoRA’s LLaMA‑7B/2‑7B experiments. [arxiv](https://arxiv.org/html/2402.09353v5)

***

## 8. VB‑LoRA and other extreme‑sharing schemes

VB‑LoRA (“Vector‑Bank LoRA”) generalizes VeRA’s sharing idea. [huggingface](https://huggingface.co/papers/2405.15179)

### Vector‑bank paradigm

- All low‑rank matrices across all layers and modules (Q,K,V, FFN) are decomposed into sub‑vectors drawn from a *global* vector bank.
- A differentiable top‑k admixture module selects which vectors from the bank to use for a given layer’s low‑rank representation.
- This breaks the notion of rank as strictly \(r\) columns/rows per layer; instead, you have a shared pool reused with sparse combinations. [arxiv](https://www.arxiv.org/abs/2405.15179)

### Efficiency and results

- When fine‑tuning Llama2‑13B, VB‑LoRA stores only ~0.4% of LoRA’s adapter parameters while achieving comparable or better performance across NLU, NLG, instruction tuning, and math reasoning. [arxiv](https://arxiv.org/abs/2405.15179)
- VB‑LoRA has been merged into PEFT under `VBLoraConfig`, exposing knobs for vector bank size, top‑k, and storage behavior. [huggingface](https://huggingface.co/docs/peft/package_reference/vblora)

Other LoRA‑derivative methods:

- **LoRA‑Mini**: decomposes low‑rank matrices into four parts and trains only the inner ones, achieving up to 20× fewer trainable params than LoRA with similar performance. [arxiv](https://arxiv.org/html/2411.15804v1)
- **WeightLoRA / WeightLoRA+**: assigns trainable weights to multiple mini‑LoRA adapters and selects top‑K; WeightLoRA+ further grows rank adaptively, improving over LoRA at same or fewer parameters. [arxiv](https://arxiv.org/html/2506.02724)

***

## 9. Other modern adapter and low‑rank methods

A non‑exhaustive sample of 2024–2026 work:

- **GaLore**: gradient low‑rank approximation during training to reduce optimizer and gradient memory, reported up to ~30% memory reduction vs LoRA during pre‑training. [scribd](https://www.scribd.com/document/791561979/2403-03507v2)
- **Flat‑LoRA**: explicitly seeks low‑rank solutions in flat regions of the *full* parameter loss landscape using a Bayesian expectation objective and random perturbations, improving in‑ and out‑of‑domain generalization. [icml](https://icml.cc/virtual/2025/poster/46534)
- **AltLoRA**: alternating‑projection method for better gradient approximation and stable feature learning, integrating momentum without extra memory complexity; narrows the gap to full FT while retaining LoRA’s memory advantages. [neurips](https://neurips.cc/virtual/2025/poster/119533)
- **F‑Adapter**: frequency‑adaptive adapters for Fourier operator models; shows LoRA has depth‑amplified approximation error in PDE regimes, whereas adapters (with spectral allocation) reach exponentially decaying error with bottleneck size. [neurips](https://neurips.cc/virtual/2025/poster/119790)
- **IniLoRA**: improved initialization schemes so that \(BA\) starts closer to \(W_0\); leads to better convergence than default zero‑product initialization. [arxiv](https://arxiv.org/html/2510.03731v1)

These methods mostly adjust optimization geometry, sharing, or initialization rather than the core low‑rank idea.

***

## 10. Quantization internals: NF4 and double quantization

We covered NF4 qualitatively; here are more concrete math and memory aspects.

### NF4 codebook and quantization

Given a set of weights \(w_j\) in a block:

1. Normalize by absmax: \(x_j = w_j / M\) with \(M = \max_j |w_j|\). [emergentmind](https://www.emergentmind.com/topics/4-bit-normalfloat-nf4-quantization)
2. Quantize:

   \[
   \hat{x}_j = \operatorname{argmin}_{q_i \in \mathcal{Q}} |x_j - q_i|
   \]

   where \(\mathcal{Q} = \{q_0,\dots,q_{15}\}\) is the NF4 codebook derived from normal quantiles as in (5). [emergentmind](https://www.emergentmind.com/topics/4-bit-normalfloat-nf4-quantization)
3. Store the 4‑bit index of \(\hat{x}_j\) plus the scale \(M\).

Dequantization: \( \tilde{w}_j = M \cdot \hat{x}_j \), executed in bf16/fp16 for matmuls. [emergentmind](https://www.emergentmind.com/topics/4-bit-normalfloat-nf4)

### Double quantization math

Let:

- \(B\) = block size (e.g., 64).
- Each block has 1 scale; storing FP16 scales → 16 bits/scale → 16/B bits/weight.

Double quantization quantizes these scales with a second (usually 8‑bit) quantizer in *super‑blocks* (e.g., 256 scales per super‑block), so you store:

- Quantized scale values in fewer bits.
- Scale‑of‑scales per super‑block.

Approximate numbers from NF4 docs:

- Base NF4: ~0.5 bits/weight for data plus ~0.5 bits/weight for scales = 1 bit overhead.
- With double quant: ~0.5 bits/weight for data plus ~0.127 bits/weight for scales = ~0.627 bits overhead. [hexdocs](https://hexdocs.pm/viva_tensor/viva_tensor/quant/nf4.html)

These optimizations are what allow QLoRA to keep 65B quantized weights on a single GPU with room for LoRA and activations.

***

## 11. Memory formulas and VRAM budgeting

For practical budgeting, you typically estimate:

\[
M_{\text{total}} \approx M_{\text{weights}} + M_{\text{trainable}} + M_{\text{activations}} \tag{12}
\]

### Full FT (bf16, Adam‑like)

- Weights: \(P \cdot 2\) bytes.
- Trainable (weights+grad+Adam states): \(P \cdot (\beta_{\text{grad}} + \beta_{\text{adam}})\), where \(\beta_{\text{grad}}+ \beta_{\text{adam}}\) ≈ 6–10 bytes.
- So \(M_{\text{weights}} + M_{\text{trainable}} \approx P \cdot 8\text{–}12\) bytes. [arxiv](https://arxiv.org/abs/2305.14314)

For 7B: ~56–84 GB just for params and states; multi‑GPU or ZeRO sharding is needed. [sebastianraschka](https://sebastianraschka.com/blog/2023/llm-finetuning-lora.html)

### LoRA (16‑bit base)

- Base weights: \(P \cdot 2\) bytes (bf16/fp16). Shared across tasks.
- LoRA params per layer: \(r (d_{\text{in}} + d_{\text{out}})\), total \(P_{\text{LoRA}}\).
- LoRA + optimizer: \(P_{\text{LoRA}} \cdot 8\text{–}12\) bytes.
- Total training overhead is dominated by \(P_{\text{LoRA}}\), which for a rank‑32, all‑linear LoRA on LLaMA 7B is ~0.3–0.5% of P (depending on which modules you target). [arxiv](https://arxiv.org/abs/2106.09685)

This is why rank‑32 on a 70B model is feasible in ~40 GB. [ikangai](https://www.ikangai.com/lora-without-regret-a-practitioners-guide-to-reliable-fine-tuning/)

### QLoRA (NF4 base)

- Base weights: \(P \cdot 0.578\) bytes (using ~4.627 bits/param); ~3–4× smaller than bf16 weights. [huggingface](https://huggingface.co/blog/4bit-transformers-bitsandbytes)
- LoRA + optimizer: same as LoRA case, but often you can afford to increase rank or target more modules due to freed memory.
- Activations: gradient checkpointing + paged optimizers help keep them within remaining VRAM. [mbrenndoerfer](https://mbrenndoerfer.com/writing/qlora-efficient-finetuning-quantized-language-models)

Example rough budgets for 7B:

- Full FT (bf16): >50 GB (as reported) when accounting for activations and optimizer states. [mbrenndoerfer](https://mbrenndoerfer.com/writing/qlora-efficient-finetuning-quantized-language-models)
- LoRA (bf16 base, rank‑16 all linear): ~20–24 GB total on single A100, from empirical reports. [sebastianraschka](https://sebastianraschka.com/blog/2023/llm-finetuning-lora.html)
- QLoRA (4‑bit NF4, rank‑16 all linear): base ~4 GB + LoRA/optimizer (~1–2 GB) + activations ≈ fits in 24 GB consumer GPU. [huggingface](https://huggingface.co/blog/4bit-transformers-bitsandbytes)

***

## 12. Optimizer state and gradient checkpointing interactions

### Optimizer‑state footprint

Key differences:

- Full FT: optimizer states for all \(P\) parameters; absolute dominant term.
- LoRA/DoRA/VeRA/VB‑LoRA: optimizer states only for adapter params \(P_{\text{adapter}} \ll P\).
- QLoRA: same as LoRA but with smaller base weights; optimizer states still only for adapters.

Methods like GaLore further reduce memory by approximating gradients themselves with low rank, shrinking gradient/optimizer footprint even more. [scribd](https://www.scribd.com/document/791561979/2403-03507v2)

### Gradient checkpointing

Checkpointing trades compute for memory:

- Forward pass: only a subset of activations is stored.
- Backward pass: missing activations are recomputed from intermediate checkpoints.

This reduces activation memory but can interact badly with optimizer updates:

- When checkpoint boundaries align poorly, many parameters’ gradients become available at once, and optimizer updates (allocating or touching optimizer state buffers) can cause instantaneous spikes in VRAM usage. [linkedin](https://www.linkedin.com/pulse/trends-llms-qlora-efficient-finetuning-quantized-vijay)

QLoRA’s paged optimizers solve this by:

- Keeping most optimizer state paged to CPU.
- Only bringing small chunks onto GPU exactly when needed.
- Leveraging unified memory to move pages automatically. [linkedin](https://www.linkedin.com/pulse/trends-llms-qlora-efficient-finetuning-quantized-vijay)

In practice: for large models with checkpointing, using a paged optimizer or ZeRO‑like sharding becomes almost mandatory to avoid random OOMs.

***

## 13. Real‑world benchmarks and qualitative comparison

### LLaMA/Llama‑2 examples

- Full FT vs LoRA vs adapter on LLaMA‑7B (math‑like task): full FT required multi‑GPU setups (2×30 GB or 4×22 GB) and hours of training; LoRA/adapter ran on a single 24 GB A100 with similar RAM (~21–22 GB) and much shorter wall‑clock for comparable downstream performance. [sebastianraschka](https://sebastianraschka.com/blog/2023/llm-finetuning-lora.html)
- LoRA on Llama 2 70B: rank‑32 LoRA with adapters on attention+MLP matched full FT on math reasoning while using ~40 GB vs ~280 GB for full FT. [ikangai](https://www.ikangai.com/lora-without-regret-a-practitioners-guide-to-reliable-fine-tuning/)
- QLoRA on LLaMA 33B/65B: QLoRA achieved instruction‑following SOTA using single‑GPU 4‑bit fine‑tuning; Guanaco models reached ~99.3% of ChatGPT on Vicuna. [medium](https://medium.com/@tonytong.ai/interactive-study-with-conversation1st-ai-qlora-efficient-finetuning-of-quantized-llms-7b50cb31ea19)

### DoRA vs LoRA vs VeRA

DoRA experiments (LLaMA‑7B/LLaMA2‑7B): [arxiv](https://arxiv.org/html/2402.09353v5)

- DoRA improves LoRA by 2–4 accuracy points on various benchmarks at similar parameter counts.
- DVoRA (DoRA + VeRA) matches or exceeds LoRA with significantly fewer trainable parameters, confirming compatibility of decomposition and random projection sharing.

### VB‑LoRA

- On Llama2‑13B, VB‑LoRA stores 0.4% of LoRA’s adapter parameters while achieving equal or better scores across NLU, NLG, instruction, and math benchmarks. [arxiv](https://www.arxiv.org/abs/2405.15179)

### LoRA vs adapters on PDE / spectral tasks

- F‑Adapter work shows LoRA performs “markedly poorer” than adapter tuning on Fourier operator models; stacked LoRA has a depth‑amplified lower bound on approximation error, whereas adapters with frequency‑adaptive capacity achieve exponentially decaying error with bottleneck width. [neurips](https://neurips.cc/virtual/2025/poster/119790)

***

## 14. Failure modes and scaling limits

### Capacity and expressivity

- LoRA can “learn less” than full FT on challenging domains (code, math), even with reasonably high ranks. [arxiv](https://arxiv.org/html/2405.09673v1)
- However, it “forgets less” — catastrophic forgetting is mitigated compared to full FT, making LoRA attractive for continual and multi‑task settings. [arxiv](https://arxiv.org/html/2504.13822v1)
- Empirically, LoRA’s performance is constrained by adapter rank and placement; using all linear layers and increasing rank restores parity with full FT up to moderate dataset sizes. [huggingface](https://huggingface.co/docs/peft/developer_guides/lora)

Theoretical work (complexity of LoRA gradients, redundancy analyses) confirms that low‑rank parameterizations have fundamental approximation limits; beyond certain task complexity, full‑rank updates are provably more expressive. [openreview](https://openreview.net/forum?id=pxclAomHat)

### Quantization‑related issues

- NF4 + double quantization works well when weights are near‑Gaussian; atypical distributions or aggressively pruned/sparse models can suffer more degradation.
- 4‑bit training is sensitive to outlier activations and may require careful weight scaling or mixed‑precision tricks in a few critical layers. [apxml](https://apxml.com/courses/quantized-llm-deployment/chapter-1-advanced-llm-quantization-fundamentals/low-bit-quantization-techniques)
- Some toolchains report stability issues with QDoRA (DoRA + 4‑bit quantization) under certain distributed training setups (e.g., DeepSpeed ZeRO‑2). [huggingface](https://huggingface.co/docs/peft/developer_guides/lora)

### Optimization sensitivity

- LoRA is highly sensitive to learning rate and warmup; poor LR selection leads to unstable or under‑utilized adapters. [arxiv](https://arxiv.org/html/2405.09673v1)
- LoRA+ mitigates this for large‑width networks by decoupling A/B learning rates. [linkedin](https://www.linkedin.com/posts/rohan-paul-ai_standard-lora-where-adapter-matrices-activity-7189981173945622528-1Vqr)
- Flat‑LoRA and AltLoRA show that naive LoRA solutions may sit in sharp full‑space regions even if low‑rank space looks flat; specialized training objectives and perturbation strategies improve generalization. [arxiv](https://arxiv.org/html/2409.14396v2)

### Domain‑specific failures

- LoRA is not always the best PEFT choice: in PDE and spectral domains, Fourier‑aware adapters outperform low‑rank updates. [neurips](https://neurips.cc/virtual/2025/poster/119790)
- For extreme continued pre‑training (e.g., cross‑domain language shifts), full FT or partial FT of deeper layers may still be required; current PEFT methods are best seen as *adaptation* methods, not full specialization tools. [arxiv](https://arxiv.org/html/2504.13822v1)

***

## 15. Summary comparison table

“Full FT” below assumes 16‑bit training with Adam‑like optimizer; adapter methods assume LoRA‑style ranks at typical settings reported in the literature.

| Method | Trainable params (vs full FT) | Base precision | Extra optimizer states for base? | Typical VRAM for 7B‑class | Performance vs full FT | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Full FT | 100% | 16‑bit | Yes | >50 GB single‑GPU (needs multi‑GPU)  [arxiv](https://arxiv.org/abs/2305.14314) | Upper bound | Max flexibility but huge memory and forgetfulness. |
| LoRA | ~0.1–1% (rank‑8–32)  [arxiv](https://arxiv.org/abs/2106.09685) | 16‑bit | No | ~20–24 GB for LLaMA‑7B  [sebastianraschka](https://sebastianraschka.com/blog/2023/llm-finetuning-lora.html) | Within 0–10% on many tasks; worse on math/code  [ikangai](https://www.ikangai.com/lora-without-regret-a-practitioners-guide-to-reliable-fine-tuning/) | Low‑rank updates to selected linears; sensitive to rank/placement/LR. |
| QLoRA | Similar to LoRA (adapters only)  [arxiv](https://arxiv.org/abs/2305.14314) | 4‑bit NF4 (+double quant)  [emergentmind](https://www.emergentmind.com/topics/4-bit-normalfloat-nf4) | No | 7B on 24 GB; 65B on 48 GB  [arxiv](https://arxiv.org/abs/2305.14314) | Matches 16‑bit LoRA/full FT on many instruction tasks  [arxiv](https://arxiv.org/abs/2305.14314) | 4‑bit NF4 + double quant + paged optimizers. |
| DoRA | Slightly > LoRA (adds magnitude params; ~2.33% vs 2.31%)  [arxiv](https://arxiv.org/html/2402.09353v5) | Usually 16‑bit | No | Slightly above LoRA | Better than LoRA; often ∼= full FT, sometimes better  [arxiv](https://arxiv.org/html/2402.09353v5) | Decomposes weights into magnitude/direction; LoRA on direction. |
| LoRA+ | Same as LoRA | 16‑bit | No | Same as LoRA | +1–2% accuracy; up to 2× faster convergence  [arxiv](https://arxiv.org/abs/2402.12354) | Different LRs for A and B; zero inference overhead. |
| VeRA | ≪ LoRA (e.g., half at r=1, growth only in vectors)  [aiexpjourney.substack](https://aiexpjourney.substack.com/p/vera-parameter-efficient-fine-tuning-algorithm-with-10x-smaller-training-parameters-than-lora-eeac2ab0c9f5) | 16‑bit (or 4‑bit with Q* hybrids) | No | Slightly below LoRA | Slightly below LoRA alone; with DoRA (DVoRA) ≈ LoRA  [arxiv](https://arxiv.org/html/2402.09353v5) | Random projections shared across layers; train only scaling vectors. |
| VB‑LoRA | ~0.4% of LoRA’s adapter params  [arxiv](https://www.arxiv.org/abs/2405.15179) | Typically 16‑bit base (can combine with QLoRA) | No | Slightly above LoRA | Comparable/better than LoRA on Llama2‑13B tasks  [arxiv](https://www.arxiv.org/abs/2405.15179) | Global vector bank with sparse top‑k mixing; extreme storage reduction. |
| Classical adapters | Similar to LoRA (bottleneck size)  [pub.towardsai](https://pub.towardsai.net/parameter-efficient-finetuning-peft-and-adapter-modules-in-transformers-784230ef5a10) | 16‑bit | No | ~21–22 GB for LLaMA‑7B  [sebastianraschka](https://sebastianraschka.com/blog/2023/llm-finetuning-lora.html) | Often comparable; superior in some PDE/spectral tasks  [neurips](https://neurips.cc/virtual/2025/poster/119790) | Non‑linear residual modules; more expressive in some regimes. |

***

This gives you a reference frame for how LoRA‑style methods are actually implemented (low‑rank decompositions in practice), how they interact with NF4/double quantization, optimizer states, and gradient checkpointing, and where newer variants like DoRA, LoRA+, VeRA, and VB‑LoRA sit on the trade‑off curve between memory, parameter count, and learning capacity.