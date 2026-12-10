# GhostWeight

Threshold-gated SiLU for activation-sparsity experiments on LLMs. Research prototype.

> **Correction (December 2026).** Earlier versions of this README claimed that 27.3% of Qwen2.5-7B MLP neurons never activate, that removing them cost 0.00% perplexity, and speedups of up to 110%. **These claims are withdrawn.** GhostWeight has not demonstrated any end-to-end speedup.

## What was wrong

| Earlier claim | What actually happened |
|---|---|
| 0.00% perplexity change from static pruning | The mask was never applied. It looked up `...mlp.gate_proj.act_fn`, but the index keys are `...mlp.act_fn`, so 0 of 56 layers matched. |
| 27.3% of neurons never activate | The index counted neurons firing less than 20% of the time, after gating at τ=0.25, on 25 short English prompts. |
| 38% to 110% speedup | Timed `torch.mv` on smaller random matrices, not model inference. |
| 20.8% sparsity at τ=0.05 on Qwen2.5-7B | That figure was measured on Llama-3.2-1B. |
| Predictor tax (-27.69% vs +37.59%) | Arithmetic on hard-coded constants, not a measurement. |
| Qwen2.5-72B on an 8 GB GPU | No code or logs for this are in the repository. |

The affected scripts and JSON files remain in `benchmarks/` and `data/` as a record. Do not cite their speedup or static-mask numbers.

## What the library does

```
GhostGate(x) = SiLU(x) * (|SiLU(x)| > τ)
```

It replaces SiLU modules with this gate, without retraining. The full SiLU is still computed and then masked, and the following matrix multiplication stays dense. **It does not make inference faster.**

```bash
pip install ghostweight
```

```python
from transformers import AutoModelForCausalLM
from ghostweight import ghost_surgery

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", device_map="cuda")
model, replaced = ghost_surgery(model, threshold=0.05)
print(f"Replaced {replaced} activation modules")  # 0 means nothing was changed
```

## Measurements on the real model

Qwen2.5-7B-Instruct, bitsandbytes NF4 (double quantization), RTX 5060 8 GB. GhostGate only.

| τ | Zeroed activations | Perplexity change, run A | Perplexity change, run B |
|---:|---:|---:|---:|
| 0.05 | not measured | +5.2% | +5.9% |
| 0.10 | 34.4% | +14.6% | +11.2% |
| 0.15 | 44.5% | +44.2% | not run |
| 0.20 | 55.9% | +79.4% | not run |
| 0.25 | 70.3% | +345.2% | +426.8% |

Each run uses 10 short English sentences about machine learning (run B uses shorter ones). Baseline perplexity was 4.94 (A) and 6.94 (B). Treat these as indicative only: there are no confidence intervals, standard benchmarks, or non-English text.

## Synthetic kernel benchmark

On random matrices and a random 73% sparse input vector, a hand-written CuPy kernel that packs active inputs ran 69.8% faster than a hand-written dense kernel. A branch-skipping kernel ran 9.4% slower. The baseline is not cuBLAS, and neither kernel is integrated into model inference.

## Open work

- [ ] Apply static pruning correctly, by neuron index, and verify that weights changed
- [ ] Measure end-to-end tokens per second against an unmodified model, with repeats
- [ ] Evaluate on a standard held-out corpus and MMLU, with intervals
- [ ] Test whether gating changes refusal behaviour

## Related work

TEAL (training-free activation sparsity), SparseGPT, PowerInfer, Deja Vu.

## License

MIT. Author: Manjit Pokhrel.
