diff --git a/README.md b/README.md
index c0d141e..ff9467b 100644
--- a/README.md
+++ b/README.md
@@ -1,218 +1,72 @@
-# GhostWeight 👻
-**Training-Free Activation Sparsity for LLM Inference on Consumer Hardware**
+# GhostWeight
 
-[![PyPI version](https://badge.fury.io/py/ghostweight.svg)](https://badge.fury.io/py/ghostweight)  
-[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)  
-[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)  
-[![CUDA 12.6](https://img.shields.io/badge/CUDA-12.6-green.svg)](https://developer.nvidia.com/cuda-downloads)  
+Threshold-gated SiLU for activation-sparsity experiments on LLMs. Research prototype.
 
----
+> **Correction (December 2026).** Earlier versions of this README claimed that 27.3% of Qwen2.5-7B MLP neurons never activate, that removing them cost 0.00% perplexity, and speedups of up to 110%. **These claims are withdrawn.** GhostWeight has not demonstrated any end-to-end speedup.
 
-## 🚀 What Is GhostWeight?
+## What was wrong
 
-GhostWeight is a **training-free sparsity framework** that speeds up LLM inference by removing useless computation.
+| Earlier claim | What actually happened |
+|---|---|
+| 0.00% perplexity change from static pruning | The mask was never applied. It looked up `...mlp.gate_proj.act_fn`, but the index keys are `...mlp.act_fn`, so 0 of 56 layers matched. |
+| 27.3% of neurons never activate | The index counted neurons firing less than 20% of the time, after gating at τ=0.25, on 25 short English prompts. |
+| 38% to 110% speedup | Timed `torch.mv` on smaller random matrices, not model inference. |
+| 20.8% sparsity at τ=0.05 on Qwen2.5-7B | That figure was measured on Llama-3.2-1B. |
+| Predictor tax (-27.69% vs +37.59%) | Arithmetic on hard-coded constants, not a measurement. |
+| Qwen2.5-72B on an 8 GB GPU | No code or logs for this are in the repository. |
 
-> **Core insight:**  
-> **27.3% of MLP neurons in Qwen2.5-7B never activate.**  
-> They consume compute and memory — while contributing nothing.
+The affected scripts and JSON files remain in `benchmarks/` and `data/` as a record. Do not cite their speedup or static-mask numbers.
 
-GhostWeight removes them **permanently**.
-
-```python
-pip install ghostweight
-
-from ghostweight import ghost_surgery
-model, replaced = ghost_surgery(model, threshold=0.05)
-```
-
----
-
-## ⚡ Key Results
-
-**Model:** Qwen2.5-7B-Instruct (4-bit)  
-**Hardware:** RTX 5060 8GB  
-
-| Strategy | Sparsity | Speedup | Perplexity Δ |
-|----------|--------:|--------:|-------------:|
-| Baseline | 0% | +0.00% | +0.00% |
-| Static dead neurons | 27.3% | **+38.35%** | **0.00%** |
-| + GhostGate (τ=0.05) | 42.4% | **+74.71%** | +5.91% |
-| + GhostGate (τ=0.10) | 52.3% | **+110.53%** | +11.16% |
-
-> Kernel-level speedups verified.  
-> End-to-end integration is ongoing.
-
----
-
-## 🧠 How It Works
-
-### 1. Static Dead Neuron Removal
-- Identify neurons that **never activate**
-- Remove them permanently
-
-✔ Zero accuracy loss  
-✔ Zero runtime overhead  
-✔ Immediate speedup  
-
----
-
-### 2. GhostGate
-
-Threshold-gated SiLU activation:
+## What the library does
 
 ```
 GhostGate(x) = SiLU(x) * (|SiLU(x)| > τ)
 ```
 
-- Small activations → hard zero  
-- No retraining required  
-
----
-
-### 3. Sparse Kernel (Row Packing)
-
-Naive sparsity fails on GPUs due to warp divergence.
-
-| Method | Result |
-|--------|--------|
-| Branch skipping | ❌ Slower (-9.43%) |
-| Row packing | ✅ Faster (+69.83%) |
-
----
-
-## 🧪 Key Finding: “Predictor Tax”
-
-Dynamic sparsity **hurts performance**.
-
-| Approach | Result |
-|----------|--------|
-| Neural predictor | **-27.69% (slower)** |
-| Static removal | **+37.59% (faster)** |
-
-> A neural network to optimize a neural network made things worse.
-
----
-
-## 🖥️ 72B on 8GB GPU
-
-GhostWeight enables running large models on consumer hardware:
-
-- **Model:** Qwen2.5-72B  
-- **GPU:** RTX 5060 8GB  
-- **Speed:** 0.022 tok/s  
-- **Status:** Works (IO-bound)
-
-> Sparsity reduces the 47GB memory footprint — key to real-time inference.
-
----
-
-## 📦 Installation
+It replaces SiLU modules with this gate, without retraining. The full SiLU is still computed and then masked, and the following matrix multiplication stays dense. **It does not make inference faster.**
 
 ```bash
 pip install ghostweight
 ```
 
-Or:
-
-```bash
-pip install git+https://github.com/manjitpokhrel/GhostWeight.git
-```
-
----
-
-## ⚡ Quick Start
-
 ```python
 from transformers import AutoModelForCausalLM
 from ghostweight import ghost_surgery
 
-model = AutoModelForCausalLM.from_pretrained(
-    "Qwen/Qwen2.5-7B-Instruct",
-    device_map="cuda"
-)
-
+model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", device_map="cuda")
 model, replaced = ghost_surgery(model, threshold=0.05)
-
-print(f"Modified {replaced} layers")
-```
-
----
-
-## 🔬 Reproducing Results
-
-```bash
-python prototypes/build_weight_index.py
-python prototypes/threshold_sweep.py
-python benchmarks/perplexity_eval_v2.py
-python benchmarks/speedup_curve_v2.py
-python benchmarks/predictor_tax.py
+print(f"Replaced {replaced} activation modules")  # 0 means nothing was changed
 ```
 
----
-
-## ⚠️ Limitations
-
-- No end-to-end speedup yet (kernel-only)
-- Evaluation on small dataset
-- English-only neuron index
-- Native CUDA kernel integration pending
-
----
-
-## 🗺️ Roadmap
-
-**v0.2.0**
-- End-to-end speedup  
-- Native CUDA integration  
-- MMLU benchmark  
-
-**v0.3.0**
-- Multilingual sparsity  
-- Fine-tuning recovery  
-- Attention sparsity  
+## Measurements on the real model
 
----
+Qwen2.5-7B-Instruct, bitsandbytes NF4 (double quantization), RTX 5060 8 GB. GhostGate only.
 
-## 📚 Related Work
+| τ | Zeroed activations | Perplexity change, run A | Perplexity change, run B |
+|---:|---:|---:|---:|
+| 0.05 | not measured | +5.2% | +5.9% |
+| 0.10 | 34.4% | +14.6% | +11.2% |
+| 0.15 | 44.5% | +44.2% | not run |
+| 0.20 | 55.9% | +79.4% | not run |
+| 0.25 | 70.3% | +345.2% | +426.8% |
 
-- TEAL (ICLR 2025 Spotlight) — training-free activation sparsity  
-- SparseGPT — weight pruning  
-- PowerInfer — CPU/GPU hybrid inference  
-- DejaVu — dynamic sparsity  
+Each run uses 10 short English sentences about machine learning (run B uses shorter ones). Baseline perplexity was 4.94 (A) and 6.94 (B). Treat these as indicative only: there are no confidence intervals, standard benchmarks, or non-English text.
 
----
-
-## 💻 Hardware
-
-- RTX 5060 (8GB)  
-- CUDA 12.6  
-- PCIe Gen4 x8  
-
-> Built on a consumer GPU — not a research cluster.
-
----
-
-## 📖 Citation
-
-```bibtex
-@misc{pokhrel2026ghostweight,
-  author = {Pokhrel, Manjit},
-  title  = {GhostWeight},
-  year   = {2026}
-}
-```
+## Synthetic kernel benchmark
 
----
+On random matrices and a random 73% sparse input vector, a hand-written CuPy kernel that packs active inputs ran 69.8% faster than a hand-written dense kernel. A branch-skipping kernel ran 9.4% slower. The baseline is not cuBLAS, and neither kernel is integrated into model inference.
 
-## 👤 Author
+## Open work
 
-**Manjit Pokhrel**  
-AI Researcher (Nepal)
+- [ ] Apply static pruning correctly, by neuron index, and verify that weights changed
+- [ ] Measure end-to-end tokens per second against an unmodified model, with repeats
+- [ ] Evaluate on a standard held-out corpus and MMLU, with intervals
+- [ ] Test whether gating changes refusal behaviour
 
----
+## Related work
 
-## 📜 License
+TEAL (training-free activation sparsity), SparseGPT, PowerInfer, Deja Vu.
 
-MIT License
+## License
 
----
+MIT. Author: Manjit Pokhrel.
diff --git a/ghostweight/__init__.py b/ghostweight/__init__.py
index 42fe3da..cd4d001 100644
--- a/ghostweight/__init__.py
+++ b/ghostweight/__init__.py
@@ -1,8 +1,9 @@
 from .ghostgate import GhostGate, apply_ghostgate, measure_sparsity
 
 def ghost_surgery(model, threshold=0.05):
-    model, replaced = apply_ghostgate(model, threshold), 0
+    model = apply_ghostgate(model, threshold)
+    replaced = sum(isinstance(m, GhostGate) for m in model.modules())
     return model, replaced
 
-__version__ = "0.1.0"
+__version__ = "0.1.1"
 __author__ = "Manjit Pokhrel"
\ No newline at end of file
diff --git a/ghostweight/ghostgate.py b/ghostweight/ghostgate.py
index 0c81ebb..631e370 100644
--- a/ghostweight/ghostgate.py
+++ b/ghostweight/ghostgate.py
@@ -5,22 +5,15 @@ from transformers.activations import SiLUActivation
 
 class GhostGate(nn.Module):
     """
-    Threshold-gated SiLU activation for controllable sparsity.
+    Threshold-gated SiLU: SiLU(x) * (|SiLU(x)| > threshold).
 
-    GhostGate(x) = SiLU(x) * (|SiLU(x)| > threshold)
-
-    Replaces SiLU in transformer MLP blocks with a hard-zeroing
-    variant that creates structured activation sparsity without
-    retraining.
+    Zeroes small activations without retraining. The full SiLU is still
+    computed and later matrix multiplications stay dense, so this does
+    not speed up inference.
 
     Args:
-        threshold: Activation magnitude cutoff. Values below this
-                   are zeroed. Higher = more sparsity = more speedup
-                   = more quality loss.
-
-    Empirical results on Qwen2.5-7B-Instruct (4-bit NF4):
-        t=0.05 -> 42.4% total sparsity | +5.91%  PPL | +74.71%  speedup
-        t=0.10 -> 52.3% total sparsity | +11.16% PPL | +110.53% speedup
+        threshold: Activation magnitude cutoff. Higher values zero more
+                   activations and degrade quality more.
     """
 
     def __init__(self, threshold: float = 0.05):
diff --git a/pyproject.toml b/pyproject.toml
index 7c4ce3d..d7f01f8 100644
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -4,11 +4,11 @@ build-backend = "setuptools.build_meta"
 
 [project]
 name = "ghostweight"
-version = "0.1.0"
+version = "0.1.1"
 authors = [
-  { name="Manjit Pokhrel", email="your@email.com" },
+  { name="Manjit Pokhrel" },
 ]
-description = "Surgical Activation Sparsity for LLMs on Blackwell Architectures"
+description = "Threshold-gated SiLU for activation-sparsity experiments (no demonstrated speedup)"
 readme = "README.md"
 requires-python = ">=3.10"
 dependencies = [
