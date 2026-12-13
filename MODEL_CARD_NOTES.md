# Model Card and Architecture Notes

## 1. Selected Model

- Model ID: `Qwen/Qwen3.5-2B`
- Provider: Alibaba Qwen
- Source: https://huggingface.co/Qwen/Qwen3.5-2B
- Model type: Post-trained instruction model
- Parameters: 2 Billion
- Architecture: Hybrid Vision-Language Model

## 2. Architecture Overview

The model contains:

- 24 text backbone layers.
- Gated DeltaNet linear-attention layers.
- Standard Gated Attention layers.
- Vision encoder.
- Feed-forward network.

The architecture follows a 3:1 ratio:

- Three Gated DeltaNet layers.
- One standard Gated Attention layer.

## 3. Fine-Tuning Strategy

The project will use:

- 4-bit QLoRA.
- NF4 quantization.
- Double quantization.
- FP16 computation.
- Frozen base model weights.
- Frozen/excluded visual encoder.
- PEFT adapters.

Target hardware: Google Colab NVIDIA T4 (16 GB VRAM typically).

## 4. LoRA Target Modules

Initial candidate modules:

**Standard attention**
- `q_proj`
- `k_proj`
- `v_proj`
- `o_proj`

**Gated DeltaNet**
- `linear_attn.in_proj_qkv`
- `linear_attn.in_proj_z`
- `linear_attn.out_proj`

Important: These are candidate suffixes, not a confirmed injection list. Actual module names must be inspected using `named_modules()` before training.

## 5. Text-Only Training

This project uses text-only medical QA datasets.

- No image or video inputs.
- No visual encoder adaptation.
- Use the official tokenizer/chat template.
- Keep generation in non-thinking mode.
- Disable `use_cache` during training.

## 6. Transformers Loading Considerations

The current Hugging Face Transformers documentation describes:

- `Qwen3_5ForCausalLM` for text-only generation.
- `Qwen3_5ForConditionalGeneration` with a processor for multimodal generation.

Implementation must verify the correct loading API against the pinned Transformers version and the exact checkpoint.

Reference: https://huggingface.co/docs/transformers/model_doc/qwen3_5

## 7. Compatibility Verification Status

| Component | Status |
|---|---|
| Exact model checkpoint | Identified |
| Hybrid architecture | Verified from model documentation |
| Text-only loading API | Documented; runtime test pending |
| 4-bit quantization on T4 | Not tested |
| LoRA module injection | Not tested |
| Forward/backward pass | Not tested |
| Checkpoint save/reload | Not tested |
| Full SFT compatibility | Not tested |
| DPO compatibility | Not tested |

## 8. Important Constraints

1. Do not silently replace the selected model.
2. Inspect and verify LoRA target modules.
3. Do not train vision-side parameters.
4. Use FP16 rather than BF16 on the T4.
5. Complete GPU smoke tests before full training.
6. Record exact model and library revisions.

## 9. References

- Model card: https://huggingface.co/Qwen/Qwen3.5-2B
- Transformers documentation: https://huggingface.co/docs/transformers/model_doc/qwen3_5
- PEFT: https://huggingface.co/docs/peft/index
- Bitsandbytes: https://huggingface.co/docs/transformers/quantization/bitsandbytes

**Last documentation check:** December 13, 2026.
