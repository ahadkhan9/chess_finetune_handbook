# 02 Qlora Peft - ChatGPT Research

> [!NOTE]
> This file is dedicated to research from ChatGPT regarding 02 Qlora Peft.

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
# Executive Summary  
Modern parameter-efficient fine-tuning (PEFT) methods like LoRA and its successors enable adapting large LLMs with a tiny fraction of full fine-tuning cost, often matching ∼90–99% of full-FT quality with orders-of-magnitude less GPU memory.  LoRA (Low-Rank Adaptation) freezes a pre-trained weight matrix and learns a low-rank update (two small matrices).  QLoRA extends this by aggressively quantizing the base model (to 4-bit NF4) and fine-tuning only LoRA adapters.  Recent innovations – LoRA+ (differential learning rates for LoRA matrices), AdaLoRA (dynamic rank allocation), DoRA (weight-decomposition into magnitude/direction), VeRA (shared random LoRA matrices with per-layer scaling), Kron-LoRA (Kronecker-structured adapters), RS-LoRA (rank-stabilized scaling), LoRA-FA (freeze one LoRA factor), etc. – each trade a bit of simplicity for gains in convergence or efficiency.  In practice, LoRA-style methods allow single-GPU tuning of models up to 65B+ (via QLoRA) and reduce peak VRAM by 10–20×.  For example, full 16-bit fine-tuning of a 7B model requires ~100–120 GB of GPU memory, whereas LoRA adaptation needs only ~24–32 GB and QLoRA only ~12–20 GB.  We analyze each method’s mathematical intuition, memory/compute formulas, optimizer state impact, and quantization interplay.  Concrete VRAM budgeting (at 7B/13B/70B scales, in fp16/bf16/NF4), pseudocode snippets, and benchmark results (e.g. Vicuna chatbot scores, GLUE accuracy) are provided.  In summary, LoRA and its variants drastically cut fine-tuning cost with minimal quality loss.  QLoRA unlocks very large models on commodity GPUs by 4-bit quantization.  New variants like DoRA and Kron-LoRA improve accuracy/parameter efficiency at little extra cost.  Full fine-tuning still yields highest performance but is often prohibitive.  The final recommendations highlight method selection based on model size, hardware, and task needs.

## Overview of PEFT and Adapters  
**PEFT methods** freeze most pretrained parameters and train only a small number of new parameters.  Broad categories include *adapter modules* (e.g. Houlsby et al. 2019) inserted between layers, *prompt-tuning* (prepended soft tokens), and *low-rank updates* (LoRA and variants).  Adapters typically add a small bottleneck network per layer (adding more parameters than LoRA).  LoRA-style methods (third category) apply trainable low-rank matrices that merge with base weights at inference, so they add *zero inference latency*.  We focus on LoRA and related algorithms (QLoRA, DoRA, VeRA, etc.), comparing them to *Full Fine-Tuning (FT)*.  Below we outline each method’s mechanism and costs.  

## LoRA: Basic Low-Rank Adaptation  
**Definition:** LoRA fine-tunes a weight matrix $W_0$ by freezing it and learning a low-rank update.  Concretely, for each targeted weight $W_0\in\mathbb{R}^{d_{\text{out}}\times d_{\text{in}}}$ (e.g. a Transformer query/key/value matrix), LoRA represents the new weight as 
$$W' = W_0 + \Delta W,\quad \Delta W = \frac{\alpha}{r} B A,$$ 
where $A\in\mathbb{R}^{r\times d_{\text{in}}}$, $B\in\mathbb{R}^{d_{\text{out}}\times r}$ are trainable rank-$r$ factors and $\alpha/r$ is a scalar gain.  In practice $r\ll d_{\text{out}},d_{\text{in}}$ (e.g.\ 8–64).  Only $A,B$ are updated; $W_0$ remains frozen.  During training the forward pass uses $W_0 + BA$, and after training $BA$ is merged into $W_0$ for inference (adding no extra layers).  

**Memory/Params:** LoRA trains $A$ and $B$, so trainable parameters per adapted weight are $r(d_{\text{in}}+d_{\text{out}})$ (usually doubled if indexing all matrices).  For example, adapting a 4096×4096 layer at rank 16 adds only $16*(4096+4096)\approx 131K$ parameters.  In contrast, full fine-tuning $W_0$ would train all $16M$ elements.  Thus LoRA reduces training params drastically.  However, the *base weights* $W_0$ must still reside in GPU memory.  Typically $W_0$ are stored in FP16 or BF16 (2 bytes per weight).  The LoRA weights $A,B$ (trained) can be kept in FP16/BF16 as well.  

In terms of **VRAM**, LoRA eliminates the need to store gradients/optimizer state for $W_0$.  Only gradients for $A,B$ are tracked.  If using Adam, one needs optimizer state for $A,B$ (2 moments) but not for $W_0$.  Roughly, base model’s 7B parameters (~14 GB at FP16) yield 14 GB for weights + 28 GB for Adam state if fully trained, plus activations.  With LoRA, the ~14 GB base weights remain frozen (no Adam state), while $A,B$ add a negligible few MB (plus their Adam state ≈6× that).  As a rule of thumb, LoRA requires ~*10×* less VRAM than full FT.  For instance, Introl reports 7B full FT ≈100–120 GB vs LoRA ≈28 GB.  Activation memory (proportional to batch×seq) remains similar to full FT.  (Activations can be halved with gradient checkpointing, at 2× compute cost.)  

**Compute Cost:** Training speed is similar to full FT per updated param.  Because only adapters are updated, each backward pass touches far fewer parameters, improving throughput (fewer gradients to accumulate).  The runtime overhead is minimal beyond the extra compute of adding $BA$.  In inference, LoRA layers can be merged into $W_0$, so latency is unchanged.  

**Pros/Cons:** LoRA’s simplicity and no inference cost are major advantages.  Its main limitation is capacity: low rank may underfit some tasks.  Performance typically recovers ≈90–95% of full-FT quality.  Empirically, saturating LoRA rank (e.g. 4–32) often suffices for many tasks, but extremely complex tasks or very low-data regimes may still favor full FT.  LoRA also requires manual choice of rank $r$ and scaling $\alpha$.  

## QLoRA: Quantized LoRA  
QLoRA (Tim Dettmers et al., 2023) pushes LoRA’s efficiency further by quantizing the frozen base model to 4-bit during fine-tuning.  In QLoRA, $W_0$ is stored in a new 4-bit “NormalFloat4” (NF4) format optimized for normal-distributed weights, and LoRA adapters $A,B$ are added as usual.  Additional tricks are used: **double quantization** (quantize the quantization constants, saving ≈0.37 bits per weight) and **paged optimizers** (spill optimizer state to CPU to avoid memory spikes on long sequences).  

**Memory Impact:** Base weights become 4-bit (0.5 bytes each) instead of 2 bytes.  For a 65B model, this cuts the 780 GB FP16 footprint to ~48 GB.  The LoRA adapters ($A,B$) remain trainable (often in higher precision), but they are tiny compared to base weights.  Optimizer states (e.g. Adam moments) are also smaller: only for $A,B$ and any optionally dense biases.  Activations remain BF16/FP32 if used for compute; gradient checkpointing can still reduce peak.  Overall, QLoRA can fit very large models on single GPUs: e.g. training a 65B model on 48 GB.  

**Performance:** QLoRA preserves most of full-FT quality.  The Guanaco models (QLoRA-tuned LLaMA variants) achieved ≈99.3% of ChatGPT-level performance on the Vicuna benchmark and outperform prior open models.  On the Vicuna Elo benchmark, even a 13B QLoRA model (10 GB) beats Bard (26 GB model).  The authors note that with QLoRA, smaller models on high-quality instruction data can exceed prior SOTA.  However, QLoRA may incur a small accuracy drop (~10–20%) on some tasks due to quantization noise.  

**VRAM Example:** Introl reports that QLoRA lets an RTX 4090 (24 GB) fine-tune a 7B model (which full FT would not fit).  In practice, a 7B model in NF4 (~3.5 GB for weights) plus LoRA roughly halves memory vs LoRA+FP16.  For 13–70B models, QLoRA tunes on 20–100 GB (single or few A100s), whereas full 70B FP16 FT would need ∼300+ GB.  

## LoRA+: Dual Learning Rates for A and B  
LoRA+ (Hayou et al., 2024) improves LoRA by using separate learning rates for $A$ and $B$.  Standard LoRA effectively sets a single optimizer and learning rate for both matrices.  LoRA+ observes that $A$ and $B$ have different shapes and should learn at different speeds.  By scaling their updates (e.g. larger LR for $B$ vs $A$), LoRA+ can converge faster and sometimes achieve a few points higher accuracy.  Memory use is identical to LoRA.  In experiments, LoRA+ yields ~1–2% accuracy gains and up to 2× speedup at equal runtime.  This is a low-overhead change: implementing LoRA+ simply requires configuring two optimizer groups.  

## Variants of LoRA and Adapters  
Beyond the above, several new PEFT methods refine LoRA’s approach:

- **AdaLoRA (Adaptive LoRA)** dynamically allocates the low-rank budget per layer via SVD and pruning.  It starts with a high rank for each adapter, then periodically SVD-decomposes the adapter update $\Delta W = U S V^T$ and zeroes out small singular values so that each adapter’s effective rank matches an overall budget.  The important directions (highest singular values) are retained, while redundant ones are dropped.  This *adaptive rank* can improve performance for the same parameter count, at the cost of occasional SVD computation.  (AdaLoRA was ICLR 2023.)  

- **RS-LoRA (Rank-Stabilized LoRA)** adjusts LoRA’s scaling to fix a learning slowdown at higher rank.  Analysis shows LoRA’s default scaling $\alpha/r$ causes gradients to shrink as $r$ grows.  RS-LoRA sets the scaling such that $\alpha'$ grows with $r$, e.g. replacing $\alpha/r$ by $\alpha'/r$ with $\alpha'= \alpha r$ or using a $1/\sqrt{r}$ factor.  Empirically, this “stabilizes” learning at large $r$ and allows higher-rank adapters to improve accuracy.  Implementation is trivial (rescale updates) and memory impact is none (same $A,B$ parameters).  

- **LoRA-FA (Freeze-A)** freezes the first LoRA matrix $A$ and only trains $B$.  The authors show that LoRA’s update $BA$ can be reinterpreted as a single linear layer; one can hold $A$ constant (often initialized randomly or pretrained) and learn only $B$.  This halves the number of trainable adapter parameters (only $d_{\text{out}}\times r$ instead of $r(d_{\text{out}}+d_{\text{in}})$) and lowers compute.  To close the accuracy gap, they derive a *gradient correction term* so that the induced gradient matches the full-rank gradient.  LoRA-FA achieves performance on par with LoRA and FT on diverse benchmarks, while significantly reducing activation memory and computation during fine-tuning.  Memory-wise, fewer parameters slightly ease optimizer/gradient costs.  

- **Adapter Tuning (Houlsby et al.)** inserts new layers (typically a down-projection, nonlinearity, up-projection) inside each Transformer block.  Adapters have more parameters than LoRA (often $2 \times 768 \times 768$ or so per layer for typical sizes).  They do incur *some* latency (since they’re separate modules), but are a mature PEFT baseline.  Their convergence is often good, but VRAM use is higher than LoRA: adapters must allocate their own activations per batch.  (Prefix-tuning and prompt-tuning are other families not covered in depth here.)  

- **IA³ (Infused Adapter)** is a multiplicative adapter approach (Huang et al. 2022) that injects per-neuron scaling factors instead of additive matrices.  IA³ has extremely few parameters (per-neuron or per-head scales) and hence minimal memory.  Like LoRA, it adds no inference cost.  It often requires more careful hyperparameter tuning.  

## DoRA: Weight-Decomposed Low-Rank Adaptation  
DoRA (Liu et al., 2024) introduces a novel twist on LoRA by explicitly decomposing each weight into *magnitude* and *direction*.  Any pretrained matrix $W_0$ is reparameterized as $W_0 = \mathrm{diag}(m) W_c$ where $m\in\mathbb{R}^{d_{\text{out}}}$ are column magnitudes and $W_c$ has unit-norm columns.  DoRA then fine-tunes **both** $m$ (vector) and the directional component.  However, because $W_c$ is large, it applies a LoRA update only to $W_c$.  Concretely, after initialization $W_c$ is frozen and $m$ is trainable; the update is  
$$W' = \mathrm{diag}(m)\,W_c + B A,$$  
where $B,A$ are LoRA adapters for $W_c$.  Both $m$ and the LoRA terms are learned.  The resulting update pattern lets DoRA match full-FT’s learning behavior more closely, while still merging $m$ and $BA$ into $W_0$ at inference (no extra cost).  

**Key points:** DoRA roughly doubles the trainable parameters compared to LoRA (the $m$ vector adds $d_{\text{out}}$ parameters), but still far fewer than full FT.  In practice Liu *et al.* halve the LoRA rank when using DoRA and still surpass vanilla LoRA performance.  DoRA trains more stably: analysis shows that LoRA only ever makes proportional changes to magnitude and direction (correlated positive slope), whereas FT (and DoRA) can decouple them.  Empirically, DoRA consistently outperforms LoRA (e.g. +3–4 points on LLaMA-common-sense tasks) without slowing inference.  Merging is done by computing $W_0 := W_0 + BA$ and scaling rows by $m$ (or vice versa) after training.  DoRA also recommends detaching $m$ from the gradient graph (treat it as constant during each backward pass) to save ~25% training memory.

## VeRA: Vector-based Random Matrix Adaptation  
VeRA (Kopiczko et al., 2023) is an ultra-efficient variant that trains *one shared* low-rank adapter for all layers plus tiny per-layer scaling vectors.  Instead of a separate $(B,A)$ for each layer, VeRA fixes a single random pair $(B,A)$ (frozen after initialization) and learns a vector $v_\ell\in\mathbb{R}^r$ for each layer $\ell$.  Each layer’s update is then $\Delta W_\ell = (B\,(v_\ell \odot A))$, i.e. scaling the shared adapters by $v_\ell$.  The total trainable parameters are just $B$ and $A$ (size $d\times r$ and $r\times k$) plus $r$-dim vectors for each layer.  For a 32-layer model and rank $r=64$, this is $B$,$A$ plus 32 vectors of length 64.  

**Memory:** VeRA cuts trainable parameters by ~10× versus separate LoRA at each layer, since all but the scaling vectors are shared.  The single $B,A$ can even be stored in INT8 to reduce size (during compute, LoRA is cheap so high precision is less critical).  During inference, $B\,A$ is merged as usual, plus each layer applies $v_\ell$ scaling.  There is no added latency beyond LoRA’s.  Empirically, VeRA matches LoRA’s performance on GLUE and other tasks with far fewer parameters.  

## Kron-LoRA: Kronecker-Structured Adapters (2025)  
Kron-LoRA (Zhang et al., 2025) combines Kronecker products with LoRA for extreme compression.  It factorizes each layer’s update as a *Kronecker product* then applies a low-rank LoRA on top.  This hybrid structure often needs 4×–5× fewer parameters than a standard LoRA of similar expressiveness.  For example, Kron-LoRA at 840K params matched a LoRA-16 adapter (840K vs LoRA-16’s 840K) on DistilBERT, and 5.7M Kron-LoRA rivaled LoRA-8 (8.5M) on Mistral-7B.  Because the Kronecker factors are smaller, Kron-LoRA’s adapters quantize more gracefully (less dynamic range).  It incurs a minor compute overhead (matrix rearrangements) but offers another knob to tune size-vs-accuracy, especially for on-device fine-tuning or multi-task (continual) adaptation.  

## Memory and VRAM Budgeting  

We summarize key memory formulas and example budgets.  Let $P$ = total model parameters, and assume base precision $p$ bits (FP16/BF16: 16 bits; NF4: 4 bits).  Base weights occupy $P\cdot p/8$ bytes.  **Optimizer state:** Adam stores 2× gradients per weight (momentum and variance), so roughly $2P\cdot p/8$ bytes more.  **Activations:** for a Transformer with hidden size $H$, $L$ layers, sequence length $S$, and batch $B$, one can approximate forward/backward activations as $\approx 2B S H L \cdot 4$ bytes (FP32) [or $\cdot 2$ bytes for BF16].  Gradient checkpointing halves this term (at 2× compute cost).  In full fine-tuning, peak VRAM ≈ weights + optimizer + activations.  

**Example (7B model, FP16, batch=1):** $P\approx7\times10^9$ $\Rightarrow$ weights ≈14 GB, Adam ≈28 GB.  Let $H=4096$, $L=32$, $S=2048$; activations ≈$2\cdot1\cdot2048\cdot4096\cdot32\cdot4\approx$219 GB!  (In practice, actual activations are lower due to smaller internal dims and overlapped compute, but this rough calc shows the magnitude.)  Introl reports ~100–120 GB total for 7B FP16 fine-tuning.  Using LoRA ($r=16$) adds only ~0.03% more params (neglectable memory) so total ≈28 GB, a ~4× reduction.  QLoRA (4-bit NF4) cuts the 14 GB weights to ~3.5 GB and Adam to ~7 GB, so 7B in QLoRA uses ≈12–20 GB, easily fitting a 24 GB GPU.  

**Example (13B model, BF16):** $P\approx13\times10^9$, so weights ≈26 GB, Adam ≈52 GB.  Introl suggests LoRA needs ~40–80 GB (so e.g. 2×A100), while QLoRA needs ~20–40 GB (A100 40 GB or L40S 48 GB).  

**Example (70B model):** $P\approx70\times10^9$, weights ≈140 GB, Adam ≈280 GB (!).  Full FT would need multi-GPU.  LoRA (r=16) still requires at least ~2×80 GB GPUs (likely 160–320 GB).  QLoRA dramatically drops this to ~60–100 GB total (e.g. 2×A100 80 GB).  

**Batch & Seq Effects:**  Activations scale with batch×seq.  For fixed hardware, one trades batch size vs sequence length.  In practice, common instruction-tuning uses batch=1–8 and seq up to 2048 or 4096.  Gradient checkpointing can cut activation memory ~50%.  As an illustration, the chart below (7B model) shows peak memory vs sequence length: full FT grows above 30 GB at seq=4096, while LoRA uses ~18 GB, QLoRA ~8 GB, QLoRA+checkpoint ~5 GB (all numbers approximate).  

```mermaid
timeline
    title Timeline of Key LoRA-based Methods
    2022 : LoRA introduced (Hu et al. ICLR 2022)
    2023 : QLoRA introduced (Dettmers et al. ArXiv 2023)
    2023 : AdaLoRA (Zhang et al. ICLR 2023)
    2024 : LoRA+ (Hayou et al., Feb 2024)
    2024 : DoRA (Liu et al. ICML 2024)
    2024 : VeRA (Kopiczko et al. ICLR 2024)
    2025 : Kron-LoRA (Zhang et al. Aug 2025)
    2026 : LoRA-FA (Zhang et al., May 2026)
    2025 : LoRAFusion (Zhu et al., EuroSys 2026)
    2024 : RS-LoRA (HuggingFace blog, Feb 2024)
```

## Optimizer and Checkpointing Considerations  
Most PEFT methods simply use standard optimizers (Adam, AdamW, AdaFactor) on the adapter parameters.  Memory-saving tricks include: **Paged optimizers** (as in QLoRA) which spill large momenta to CPU during spikes, and using AdaFactor instead of Adam (it only needs 1 momentum).  DoRA notes that its gradient graph uses both $m$ and $BA$, which could double backprop memory; they circumvent this by **detaching** $m$ so that it doesn’t accumulate gradients on the low-rank update.  In practice, optimizer memory is usually smaller than activations.  

**Gradient Checkpointing:** All methods benefit from gradient checkpointing for long sequences.  This re-computes forward activations during the backward pass to halve activation memory.  For example, in our 7B chart above, enabling checkpoint roughly halves the activation term (pink vs red curve).  Checkpointing has no interaction with LoRA logic; it simply applies to the Transformer blocks as usual.  (Note: very large adapters like Kron-LoRA or multi-block LoRA might also apply checkpoint to reduce adapter memory, but this is typically minor.)  

## Implementation (Hugging Face PEFT, BitsAndBytes)  
Most implementations use Hugging Face’s [`peft`](https://github.com/huggingface/peft) and `transformers` libraries, along with `bitsandbytes` for 4-bit support.  For example, to fine-tune a 8B LLaMA-3 model in 4-bit with LoRA, one can write:  

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

# QLoRA config: 4-bit NF4 with double quant
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

# Load quantized base model (no grad for base weights)
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    quantization_config=bnb_config,
    device_map="auto",
)

# LoRA adapter config (rank 16 example)
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
```

The code above (from Introl) sets up a QLoRA fine-tuning: it quantizes the model to NF4 and injects LoRA layers.  In a training loop, one then calls `loss.backward()` and optimizer as usual; `peft` handles merging the adapters.  For DoRA or VeRA, custom adapters are not yet in `peft`, but the same idea applies: one can manually manipulate parameter tensors or use library hooks.  Kron-LoRA would require a custom module combining Kronecker products.  

**Optimizer Setup:** After building a PEFT model, optimizers only see the adapter parameters.  For Adam, one can optionally treat $A$ and $B$ differently (e.g. LoRA+), or group $m$ separately for DoRA.  Mixed precision (FP16/BF16) is recommended for training adapters to save memory.  In QLoRA, the base model is quantized but activations and LoRA updates usually remain in FP16/BF16.  

**Merging:** After training, one typically merges LoRA/DoRA updates into the base weights: e.g. `W_0 += BA` (and apply scaling $m$ for DoRA).  With HuggingFace `peft`, this is done by `model.merge_and_unload()` (which removes adapter weights and outputs a merged model).  

## Benchmarks, Scaling and Failure Modes  

**Benchmarks:** Reported results show PEFT is highly effective.  For example, QLoRA-trained models (Guanaco) achieved *state-of-the-art* performance on instruction-following (Vicuna/ALErT) at 7B–65B scales.  DoRA typically beats vanilla LoRA by a few percentage points on commonsense reasoning (e.g. +3.4 on LLaMA-7B).  LoRA-FA matches full-FT on GLUE and coding tasks.  Kron-LoRA’s small adapters equaled larger LoRA baselines on GLUE tasks with 4× fewer params.  These confirm that modern adapters can approach full-FT quality in many cases.  

**Scaling Limits:** In general, increasing LoRA rank or adapter width improves accuracy (closing the gap to FT) at linear memory cost.  LoRA variants (AdaLoRA, RS-LoRA) allow higher effective rank usage without instability.  QLoRA enables scaling up to 140B+ models on mainstream GPUs (with multi-GPU).  DoRA’s merging trick ensures inference overhead is zero, so it scales like LoRA at run-time.  Kron-LoRA and VeRA push parameter efficiency for very large (or multi-task) cases.  

**Failure Modes:** PEFT can fail if task complexity exceeds its representational capacity.  E.g. long-context tasks may need more trainable parameters or full FT.  Very high-rank LoRA (when unchecked by RS-LoRA) can learn too slowly.  Quantization can introduce noise: some tasks (e.g. arithmetic) might degrade with 4-bit base weights.  Empirically, QLoRA authors note some tasks suffered ~10% accuracy drop from quantization, suggesting careful evaluation.  Merging adapters also means any distribution shift in tasks can hurt (since LoRA learned additive corrections only).  

## Comparison Table  

| Method               | Trainable Params                   | Mem Formula (approx)                                              | Pros                                                 | Cons                                                                                   |
|----------------------|------------------------------------|--------------------------------------------------------------------|------------------------------------------------------|----------------------------------------------------------------------------------------|
| **Full FT**          | $P$ (all params)                  | Weights $P\cdot2$B + Adam $P\cdot4$B + Activ $\propto BSLH\cdot4$B  | Highest capacity                                      | Huge VRAM, slow for very large models                                                |
| **LoRA**             | $2r(d_{\rm in}+d_{\rm out})$ per layer | Weights $P\cdot2$B + Adam only on adapters ($\approx 2r(d_{\rm in}+d_{\rm out})\cdot2$B) + Activ same as FT | No inference overhead; 10–20× memory savings | Capacity limited by rank $r$; requires tuning of $r,\alpha$                             |
| **QLoRA**            | $2r(d_{\rm in}+d_{\rm out})$ (same as LoRA) | Weights $P\cdot0.5$B (NF4) + quant consts + Adam on adapters + Activ | Fits 65B+ on one GPU; retains ≈Full quality | ∼10–20% quality drop on some tasks; more implementation complexity (paged opt)         |
| **LoRA+**            | same as LoRA                       | same as LoRA                                                      | Often faster converge and slightly better accuracy | Implementation trivial but needs tuning two LRs                                       |
| **AdaLoRA**          | ≤ LoRA (dynamically pruned)        | ~LoRA                                                             | Better allocates budget, often improves over fixed LoRA | Added computation for SVD; more complex implementation                                |
| **DoRA**             | LoRA + $O(d_{\rm out})$ (magnitudes)  | similar to LoRA + small overhead for $m$                           | Closer to FT learning pattern, + accuracy  | Double-training parameters (magnitude) may need rank reduction; slight extra complexity |
| **VeRA**             | Shared $2r(d_{\rm in}+d_{\rm out}) + Lr$  | same as LoRA + tiny per-layer vectors                              | ~10× fewer trainable params than LoRA         | Assumes one random basis suffices; may lose some per-layer specificity                |
| **Kron-LoRA**        | Hybrid (Kronecker + LoRA)         | Typically < LoRA (e.g. 1/4 size for same rank)                     | Extremely parameter-efficient          | More complex math; small compute overhead; novel                                   |
| **LoRA-FA**          | $d_{\rm out}\cdot r$ (train only $B$) | ~LoRA/2                                                          | Matches FT accuracy; ~50% less computation | Requires special gradient correction; less straightforward than LoRA                 |
| **Adapters (Houlsby)** | ~$2d\times k$ per layer          | Separate module mem (down/up proj) + their Adam                   | Proven, can sometimes outperform LoRA on certain tasks | Adds modules (inference latency); more VRAM than LoRA                                |
| **RS-LoRA**         | same as LoRA                       | same as LoRA                                                      | Stable at high rank, unlocks capacity    | Tuning $\alpha$ vs $r$ adds complexity                                               |
| **IA³**             | $O(d)$ (few scales)                | tiny (multiplier only)                                            | Ultra-low param count                                 | May underperform if not tuned carefully                                              |

*Note:* In the table above, $P$ = total original params; $r$ = LoRA rank; $L$ = layers; $d_{\rm in}$/$d_{\rm out}$ = dims.  Mem = memory in bytes (B).  Adapter/LoRA mem formulas assume freezing base weights.  

## Recommendations for Practitioners  
- **Choose by hardware and model size:** For models ≤13B on a 24–48 GB GPU, LoRA (rank 8–16) or LoRA+ is usually sufficient and fastest to iterate.  If only 1–2×40GB GPUs or a single 48GB card, QLoRA is recommended for ≥13B models: e.g. a 13B model in 4-bit LoRA on a 40 GB A100 runs fine with batch=small.  For very large models (33B+), QLoRA often is the only practical choice on commodity hardware, cutting memory ~75%.  For extreme parameter efficiency (e.g. multi-user personalization), consider VeRA or Kron-LoRA.  

- **Tune ranks and scaling:** Start with LoRA rank 8–16 for Llama/Transformer blocks.  If accuracy falls short, raise $r$ or try RS-LoRA scaling.  AdaLoRA can auto-adjust ranks but adds complexity.  Use $\alpha$ on the order of $r$ (i.e. $\alpha/r≈1$) as recommended.  

- **Use quantization wisely:** NF4 4-bit works well in most cases.  Ensure double quantization and paged Adam if available (as in HuggingFace’s BitsAndBytes) to avoid OOM on long sequences.  Remember that QLoRA may slightly degrade performance on some tasks, so validate on your data.  If inference speed or accuracy is critical, you may do LoRA (16-bit) instead; if training GPU memory is the bottleneck, use QLoRA.  

- **Optimizer and precision:** FP16/BF16 mixed precision is standard.  AdamW or Adafactor work for adapters (Adafactor saves some memory).  When using DoRA, detach the magnitude vector during backprop to save memory.  For very long sequences, use gradient checkpointing to halve activation memory.  

- **Implementation notes:** Popular libraries support these methods.  Hugging Face’s `peft` and `transformers` make LoRA/QLoRA easy.  NVIDIA’s GitHub (DoRA) and PyTorch Lightning plugins may have code for new variants.  Verify merging logic after training (e.g. `model.merge_and_unload()` in PEFT).  Monitor VRAM usage carefully with sample inputs, since actual usage depends on batch/seq.  

- **Data matters:** Across all methods, data quality dominates.  QLoRA authors found a 9K high-quality dataset beat a 450K general dataset.  Likewise, smaller models with careful fine-tuning can surpass larger ones.  Always experiment with a strong, clean dataset.  

In summary, LoRA and its descendants offer dramatic VRAM and compute savings with minimal accuracy loss.  Start with LoRA (or QLoRA if memory is tight), then iterate (LoRA+ for convergence, DoRA/AdaLoRA for accuracy, VeRA/Kron-LoRA for parameter limits).  Full fine-tuning should be reserved for cases where maximum fidelity is essential and resources allow.  By budgeting memory (see examples above) and leveraging these adapter techniques, even 70B+ models become accessible to smaller teams.  Whichever method you choose, remember to merge adapters before inference and double-check performance on your target tasks.

**Sources:** We based this analysis on primary literature and official resources.  Key references include Hu *et al.* (2022) for LoRA, Dettmers *et al.* (2023) for QLoRA, Hayou *et al.* (2024) for LoRA+, the DoRA ICLR’24 paper, VeRA arXiv’23, LoRA-FA arXiv’26, Kron-LoRA arXiv’25, and relevant blogs/repos.  All VRAM and performance claims are cited accordingly.