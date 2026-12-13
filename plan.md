# Project Plan: Medical Question Answering Fine-Tuning with Qwen3.5-2B

> **Audience:** Codex / coding agent implementing this repository  
> **Last verified against upstream documentation:** 2026-12-13  
> **Primary execution target:** One Google Colab session with an NVIDIA T4 (typically 16 GB VRAM); persist every important artifact to Google Drive so the work survives a runtime reset.

---

## 0. Instructions to Codex

Build this project as a reproducible, testable Python repository. The Colab notebook must orchestrate the package; do not put the only copy of the training logic in notebook cells.

### Non-negotiable implementation rules

1. Use **`Qwen/Qwen3.5-2B`** as the main model ID. This is the post-trained / instruction-tuned checkpoint. Do not silently substitute `Qwen3.5-2B-Base`, Qwen3-1.7B, or another model.
2. Use **4-bit QLoRA** as the first-choice fine-tuning method. Do not attempt full fine-tuning on the T4.
3. Qwen3.5 is a hybrid vision-language architecture with Gated DeltaNet linear-attention blocks and regular attention blocks. Do not assume that the old `q_proj`, `k_proj`, `v_proj`, `o_proj`-only LoRA target list is sufficient. Inspect module names and verify LoRA injection before training.
4. Use text-only inputs. Freeze/exclude the visual encoder from adapter training unless a future experiment explicitly requires vision.
5. Use FP16 on the T4. Do not assume BF16 is supported by the T4.
6. Preserve the official train/validation/test boundaries. Never use test examples for SFT, DPO, prompt selection, hyperparameter tuning, or early stopping.
7. Use fixed seeds, versioned configurations, fixed evaluation manifests, and record the model/dataset revisions.
8. Every run must log parameters, metrics, artifacts, Git SHA, data fingerprints, runtime details, and failures to MLflow.
9. Never invent, estimate, or fill in model scores. Every reported metric must come from a saved prediction file and a reproducible evaluation script.
10. Do not describe the trained model as clinically validated, suitable for diagnosis, or safe for patient care. This is a research/benchmark project only.
11. Do not commit datasets, API keys, checkpoints, MLflow databases, or other large/secret artifacts to Git.
12. If Qwen3.5-2B cannot be loaded or trained with the selected stack on the T4, stop and report the precise failure. Try the documented fallbacks in this plan, but do not silently switch models.

### Work in milestones

Implement in the order shown below. Each milestone must have tests and a concise completion report. Do not start a long GPU run until data validation, model loading, LoRA injection, one-batch forward/backward, and checkpoint writing have passed.

---

## 1. Project goal and research question

### Goal

Build a compact, reproducible medical-domain QA fine-tuning pipeline that can be executed within one Colab T4 session, with resumable checkpoints and experiment tracking.

### Primary research question

> Does supervised fine-tuning on medical examination questions, followed by a small preference-optimization stage derived from expert-labeled biomedical research QA, improve a small open-weight model's performance on medical and biomedical QA benchmarks?

### Tasks to deliver

- **Task 0 — Engineering foundation:** Git repository, reproducible environment, Colab workflow, configuration management, tests, MLflow tracking and artifact persistence.
- **Task 1 — Dataset:** Prepare a reduced, deterministic MedQA SFT dataset and a separate PubMedQA preference dataset, plus clean validation/test manifests.
- **Task 2 — Baselines:** Evaluate Qwen3.5-2B zero-shot and few-shot. Also evaluate one OpenAI frontier model on the same fixed benchmark examples.
- **Task 3 — SFT:** Run two QLoRA configurations and one ablation. Compare results rather than reporting a single run.
- **Task 4 — Alignment-lite:** Run DPO on 250 PubMedQA preference pairs. Implement rejection-sampling as a fallback if DPO cannot fit or finish in the available session.
- **Task 5 — Evaluation and tracking:** Evaluate each stage with task-appropriate metrics and track the complete process in MLflow.

### Scope boundary

This project is not a clinical assistant, diagnostic tool, treatment recommender, or medical-device evaluation. It measures benchmark performance on public, curated datasets only.

---

## 2. Model and framework decisions

### 2.1 Main model

```yaml
model_id: Qwen/Qwen3.5-2B
model_revision: resolve_and_record_at_first_run
model_mode: instruction_tuned_post_trained
```

Use the exact `Qwen/Qwen3.5-2B` repository. The separate `Qwen/Qwen3.5-2B-Base` checkpoint is a pre-trained-only variant and is not the default for this project.

Qwen3.5-2B is a 2B-parameter, multimodal model with a hybrid text backbone. Its documented 24-layer text stack interleaves three Gated DeltaNet linear-attention layers with one standard attention layer. The model card states that it operates in non-thinking mode by default. Keep one consistent non-thinking setup for baselines, SFT evaluation, DPO evaluation, and final testing.

**Important model-specific requirement:** include both regular-attention and Gated DeltaNet projections when building the LoRA target list. At minimum, inspect for these suffixes before attaching adapters:

```python
candidate_target_modules = [
    # Standard full-attention blocks
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    # Gated DeltaNet / linear-attention blocks
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
]
```

The project must inspect the loaded model's actual `named_modules()` and verify that every intended suffix matched at least one module. If module paths differ in the pinned Transformers release, derive the final list from the actual model tree, add a test, and document it. Do not blindly use `all-linear` because that can include modules (including vision-side modules) that are not intended to train.

An optional wider-target experiment may add text FFN projections (`gate_proj`, `up_proj`, `down_proj`) after the initial smoke test. Do not include them in the core rank comparison unless the target configuration is logged and clearly explained.

### 2.2 Model loading API

The current Qwen3.5 model card demonstrates loading through `AutoProcessor` and `AutoModelForMultimodalLM`. Use the model-card-supported loading path for the installed Transformers version. For a text-only dataset:

- use the official Qwen3.5 processor/tokenizer and chat template;
- send text-only messages (no image/video payloads);
- freeze or exclude the visual encoder from LoRA targets;
- set `use_cache=False` while training;
- restore `use_cache=True` for inference;
- use an SDPA attention implementation where supported; do not require FlashAttention 2 on a T4;
- turn off sample packing initially, avoiding unnecessary Flash Linear Attention dependencies.

The implementation must contain a model smoke test that loads the checkpoint, tokenizes a short text conversation, performs one forward pass, performs one backward pass after LoRA attachment, and saves/reloads an adapter.

### 2.3 Runtime and library stack

Use compatible, pinned versions at implementation time, and record the exact installed versions in every run. Do not put floating `latest` dependencies into the final reproducibility file.

Expected core stack:

- Python compatible with the current Colab runtime
- PyTorch build matching the Colab CUDA runtime
- `transformers` version with Qwen3.5 support
- `accelerate`
- `bitsandbytes`
- `peft`
- `trl`
- `datasets`
- `evaluate` / `scikit-learn`
- `mlflow`
- `pydantic` or equivalent strict schema validation
- `huggingface_hub`
- OpenAI Python SDK for the external baseline only

Create two dependency files if necessary:

- `requirements-colab.txt`: known-good Colab/T4 environment.
- `requirements-dev.txt`: linting, tests, notebook checks, and local development dependencies.

The setup cell must print Python, PyTorch, CUDA, Transformers, PEFT, TRL, bitsandbytes, MLflow versions and `nvidia-smi` output. If a clean compatible set cannot be installed, fail early with a clear diagnostic.

### 2.4 T4 memory policy

Initial settings (adjust only after the smoke test):

```yaml
quantization:
  load_in_4bit: true
  quant_type: nf4
  double_quant: true
  compute_dtype: float16

training:
  fp16: true
  bf16: false
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 8
  gradient_checkpointing: true
  use_cache: false
  max_sequence_length: 1024
  dataloader_num_workers: 0
  packing: false
```

Additional safeguards:

- Detect the actual GPU model and free VRAM at runtime; do not assume a T4 was assigned.
- Print allocated/reserved VRAM before and after model load and each training run.
- Run garbage collection and `torch.cuda.empty_cache()` between model stages where safe.
- Use batch size 1 and short generation limits.
- If OOM occurs, retry in this order: reduce sequence length to 768; reduce micro-batch to 1 (if not already); increase gradient accumulation to preserve effective batch size; disable optional FFN LoRA targets; then try non-quantized FP16 LoRA only if measured memory permits.
- Do not spend the session debugging sample packing. Keep `packing=false` for the core project.
- Save a resumable checkpoint after each experiment and at regular step intervals.

A 4-bit load succeeding is not enough. Prove that forward, backward, optimizer step, checkpoint save, and checkpoint reload all work before a full run.

---

## 3. Data sources and split policy

### 3.1 MedQA

Primary source:

- Hugging Face dataset: <https://huggingface.co/datasets/awinml/medqa>
- Original source repository: <https://github.com/jind11/MedQA>

Use the English USMLE question configuration, not the textbook corpus:

```python
load_dataset("awinml/medqa", "questions")
```

The dataset card documents official splits of 10,178 train, 1,272 validation, and 1,273 test examples (12,723 total). Verify the counts and field names from the revision actually downloaded; fail on unexpected schema changes.

Expected core fields include question text, four options, answer text, and correct answer index/label. Build a schema adapter rather than hard-coding an assumption about one field spelling. Validate that each row has exactly four options and exactly one valid correct label (`A`, `B`, `C`, or `D`).

### 3.2 MedQA reduced sample design

Use the official splits; sample within each split only.

| Partition | Planned number | Use |
|---|---:|---|
| Train | 2,000 | SFT |
| Validation | 300 | model/config selection |
| Test | 500 | final, fixed benchmark comparison |

Sampling rules:

- Stratify by correct answer label (`A`/`B`/`C`/`D`) where possible.
- Use a fixed seed (`42`) and a deterministic stable row identifier.
- Save all selected IDs/hashes in JSON manifests.
- Optionally run the final local model evaluation on the full official MedQA test split (1,273) if the session permits. The 500-example sampled benchmark remains the required, fixed, budget-controlled comparison set.
- Clearly label reported scores as scores on the selected sample; do not represent them as the full official MedQA benchmark score.

### 3.3 PubMedQA

Primary source of truth:

- Official homepage: <https://pubmedqa.github.io/>
- Official repository: <https://github.com/pubmedqa/pubmedqa>
- Paper: <https://aclanthology.org/D19-1259/>
- Hugging Face mirror (use only if its schema is verified against the official source): <https://huggingface.co/datasets/bigbio/pubmed_qa>

PubMedQA has three subsets:

- **PQA-L:** 1,000 expert-labeled examples; the only PubMedQA subset used for the core DPO experiment.
- **PQA-A:** approximately 211.3K artificially labeled examples.
- **PQA-U:** approximately 61.2K unlabeled examples.

The core one-session experiment deliberately excludes PQA-A and PQA-U. Their extra size, possible heuristic label noise, and possible PMID overlap are not worth the added complexity in the first experiment.

A PubMedQA record contains a question, an abstract/context (without the conclusion), a long answer/conclusion, and a final decision (`yes`, `no`, or `maybe`). Do not put `final_decision` or `long_answer` in the model prompt.

### 3.4 Official PubMedQA split

The official repository's `split_dataset.py` documents the PQA-L split procedure:

1. Split the 1,000 PQA-L records into a 500-example held-out test set and a 500-example cross-validation pool.
2. Split the 500-example cross-validation pool into ten folds.
3. Each fold supplies approximately 50 dev examples and approximately 450 train examples.

Use one official fold, e.g. fold 0, for the main experiment. Reproduce the official split procedure and record the exact Git commit of the PubMedQA repository and the generated ID manifests. The official split implementation uses seed 0 and stratifies by the three labels.

| PubMedQA partition | Planned number | Use |
|---|---:|---|
| Official fold-0 train | ~450 | split into SFT and DPO subsets |
| Official fold-0 dev | ~50 | validation / sanity checks only |
| Official held-out test | 500 | final PubMedQA benchmark only |

For the 450 training examples:

- select 200 examples for PubMedQA SFT;
- select 250 disjoint examples for DPO pair construction;
- ensure no PMID occurs in both subsets;
- do not use the 50 dev or 500 test examples for SFT/DPO.

This design yields one multi-task SFT training set consisting of 2,000 MedQA examples plus 200 PQA-L examples. The DPO stage uses 250 different PQA-L training examples. The PQA-L dev and official test remain disjoint.

If reproducing official split files from the repository becomes impractical, implement the same algorithm in this project and test exact counts, label stratification, deterministic seed behavior, and pairwise disjointness. Document any deviation from the official script.

### 3.5 Cross-dataset leakage checks

Implement `src/data/leakage.py` and test:

- no duplicate PMID across PubMedQA SFT, DPO, dev, and test partitions;
- no duplicate normalized question hash across any PubMedQA partitions;
- no exact normalized question duplicate between MedQA train/validation/test partitions;
- no test example ID/hash in any training, DPO, few-shot example pool, or validation pool;
- any PQA-A/PQA-U expansion (future optional work) must be PMID-deduplicated against PQA-L before training.

The DPO input prompt must be built only from PubMedQA `question` and `context`; do not leak the label, conclusion, or `long_answer` into the prompt.

---

## 4. Canonical task formats and prompt contracts

Use one prompt-building module for all baseline/training/evaluation paths. Do not maintain slightly different duplicated prompt strings across notebooks and scripts.

### 4.1 Shared system behavior

The system instruction should:

- identify the task as research/benchmark QA;
- tell the model to use only provided information where a context is supplied;
- require one JSON object and no prose outside it;
- prohibit unsupported certainty;
- avoid clinical/patient-specific advice;
- state that PubMedQA supports `yes`, `no`, and `maybe` decisions.

Do not request lengthy hidden reasoning or free-form chains of thought. For reproducibility, score the final structured answer only.

### 4.2 MedQA prompt

Input contains:

- clinical vignette/question;
- choices A, B, C, D;
- explicit instruction to select exactly one correct option.

Expected output schema:

```json
{"answer": "C"}
```

Use the same schema for zero-shot, few-shot, SFT, and final evaluation.

### 4.3 PubMedQA prompt

Input contains:

- research question;
- corresponding abstract/context only;
- explicit instruction to decide whether the abstract supports `yes`, `no`, or `maybe`.

Expected output schema:

```json
{"decision": "yes"}
```

Use the same schema for PubMedQA zero-shot, SFT, DPO, and final evaluation.

### 4.4 Chat template and generation

- Apply the official processor/tokenizer chat template for Qwen3.5.
- Use the model's default non-thinking mode. Qwen3.5-2B is documented as non-thinking by default; do not inject Qwen3 `/think` or `/nothink` strings.
- Record exact generation settings. Use greedy decoding (`do_sample=false`) for deterministic primary benchmark results unless the model API requires another mode.
- Set short, task-appropriate output limits (e.g. 48–64 new tokens for JSON answers).
- Use the exact same prompt examples and ordering for local and OpenAI baselines.
- Keep raw model outputs for all examples.

### 4.5 Output validation

Implement strict parsing that:

- parses exactly one JSON object;
- validates the task-specific schema;
- normalizes answer labels to uppercase for MedQA;
- normalizes PubMedQA decisions to lowercase;
- records a parse/validity flag;
- records invalid output as incorrect for accuracy/F1 (do not repair invalid responses before scoring);
- preserves raw generations for manual inspection.

A separate optional robustness analysis may measure whether a forgiving parser could recover an answer, but the headline score must use the strict parser.

---

## 5. Task 0 — Repository, reproducibility, and MLflow

### 5.1 Expected repository layout

Create the repository in this structure (minor naming changes are acceptable if documented):

```text
qwen35-medical-qa/
├── README.md
├── PLAN.md                       # copy of this plan; user requested plan.md
├── DATA_SOURCES.md
├── MODEL_CARD_NOTES.md
├── CITATION.cff
├── pyproject.toml
├── requirements-colab.txt
├── requirements-dev.txt
├── .gitignore
├── .env.example
├── configs/
│   ├── data.yaml
│   ├── model.yaml
│   ├── baseline.yaml
│   ├── sft_rank8.yaml
│   ├── sft_rank16.yaml
│   ├── sft_data_ablation.yaml
│   └── dpo.yaml
├── notebooks/
│   └── colab_t4_pipeline.ipynb
├── src/
│   └── medqa_project/
│       ├── __init__.py
│       ├── config.py
│       ├── reproducibility.py
│       ├── data/
│       │   ├── download.py
│       │   ├── medqa.py
│       │   ├── pubmedqa.py
│       │   ├── prepare.py
│       │   ├── prompts.py
│       │   ├── dpo_pairs.py
│       │   └── leakage.py
│       ├── model/
│       │   ├── load.py
│       │   ├── inspect_modules.py
│       │   └── peft.py
│       ├── training/
│       │   ├── train_sft.py
│       │   ├── train_dpo.py
│       │   └── checkpointing.py
│       ├── evaluation/
│       │   ├── generate.py
│       │   ├── parse.py
│       │   ├── metrics.py
│       │   ├── evaluate_local.py
│       │   └── evaluate_openai.py
│       └── tracking/
│           ├── mlflow_utils.py
│           └── system_info.py
├── scripts/
│   ├── prepare_data.py
│   ├── run_baselines.py
│   ├── run_sft.py
│   ├── run_dpo.py
│   ├── evaluate.py
│   └── export_results.py
├── tests/
│   ├── test_data_schemas.py
│   ├── test_splits_and_leakage.py
│   ├── test_prompt_formats.py
│   ├── test_output_parser.py
│   ├── test_metrics.py
│   ├── test_lora_targets.py
│   └── test_checkpoint_roundtrip.py
├── data/
│   ├── raw/                       # ignored by Git
│   ├── processed/                 # ignored by Git
│   └── manifests/                 # small ID/hash manifests may be committed
├── outputs/                       # ignored by Git
├── mlruns/                        # ignored by Git, persisted to Drive
└── reports/
    ├── experiment_results.md
    ├── tables/
    └── figures/
```

The on-disk filename requested by the user is `plan.md`. The repository can use `PLAN.md` for conventional capitalization, but keep the downloaded root file named `plan.md` unless the user asks otherwise.

### 5.2 Git and configuration

- Initialize Git and create a clear first commit before any GPU training.
- Put hyperparameters in YAML, not hard-coded in notebooks.
- Add `--config`, `--seed`, `--run-name`, `--resume-from-checkpoint`, and `--dry-run` flags to the relevant CLI entry points.
- Log `git rev-parse HEAD` and whether the worktree is dirty.
- Add pre-commit or equivalent checks for formatting and tests.
- Add a `.gitignore` for data, adapters, model snapshots, logs, MLflow runs, API keys, and notebook outputs.
- Store secrets only in Colab secrets/environment variables.
- Do not push a GitHub remote unless the user configures/provides it and explicitly wants a push.

### 5.3 Reproducibility

Set and log:

```python
SEED = 42
random.seed(SEED)
numpy.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
```

Set the relevant Transformers/datasets seeds. Enable deterministic operations only where practical; document any non-deterministic CUDA kernels. Store:

- Python and package versions;
- PyTorch/CUDA/GPU name and memory;
- base model repository and resolved commit revision;
- tokenizer/processor revision;
- dataset repository and resolved revision or source Git SHA;
- sample IDs and SHA256 fingerprints;
- configuration YAML snapshot;
- Git SHA and dirty state;
- training/evaluation command;
- timestamps and elapsed seconds.

### 5.4 Google Drive persistence

The Colab notebook must:

1. Mount Google Drive.
2. Create a project workspace, e.g. `/content/drive/MyDrive/qwen35_medical_qa/`.
3. Keep `mlruns/`, checkpoints, adapters, logs, processed manifests, predictions, and final reports under this workspace.
4. Copy raw/processed data to `/content` for fast runtime I/O when appropriate, but persist its manifest and fingerprint to Drive.
5. Save checkpoints directly to Drive only if throughput is acceptable; otherwise save locally and copy to Drive after each completed checkpoint/run.
6. Verify that saved files exist and can be reloaded before proceeding to the next phase.

Do not rely on Colab `/content` surviving a runtime reset.

### 5.5 MLflow experiment design

Use one MLflow experiment, e.g. `qwen35-medical-qa`.

Create separate runs for:

- data preparation;
- each local baseline (zero-shot and few-shot);
- OpenAI frontier baseline;
- SFT rank-8;
- SFT rank-16;
- SFT data ablation;
- DPO;
- each final evaluation.

Log at least:

**Parameters**

- `model_id`, `model_revision`, quantization, dtype, max sequence length;
- dataset names/revisions/sample counts;
- seed, rank, alpha, dropout, target modules, learning rate, epochs, batch size, gradient accumulation;
- optimizer, scheduler, warmup, weight decay;
- DPO beta, number of pairs, and chosen/rejected construction method;
- generation config and prompt-template version;
- code Git SHA and environment version identifiers.

**Metrics**

- train loss and eval loss per evaluation interval;
- MedQA accuracy, macro-F1, per-class F1, strict JSON validity, invalid-output rate;
- PubMedQA accuracy, macro-F1, per-class F1, strict JSON validity, invalid-output rate;
- DPO chosen/rejected preference accuracy or reward margin if provided by TRL;
- wall-clock time, peak allocated/reserved VRAM, examples/second, tokens/second where available;
- OpenAI token usage and API cost estimate (when available from response usage and the price snapshot used).

**Artifacts**

- resolved config YAML;
- dataset manifests and fingerprints;
- predictions JSONL/CSV;
- classification reports and confusion matrices;
- training logs;
- adapter/checkpoint references or adapter files;
- run summary JSON;
- plots and final metrics tables.

Use MLflow autologging only if it does not create duplicate/incomplete records; manual logging is preferred for explicit experiment control.

For a Colab dashboard, persist the MLflow store to Drive. Provide a notebook cell to start `mlflow ui` and, where supported by Colab, expose the port with the Colab port proxy. Also document how to download the tracking directory and open the dashboard locally. Do not imply that the dashboard is permanently hosted after the Colab session ends.

---

## 6. Task 1 — Dataset preparation

### 6.1 Data preparation command

Implement a single idempotent command:

```bash
python scripts/prepare_data.py --config configs/data.yaml
```

It must download/load datasets, validate schema, produce deterministic manifests, run leakage checks, create SFT/DPO JSONL files, and log a dataset-preparation run in MLflow.

### 6.2 SFT sample mix

Core SFT training set:

- 2,000 sampled MedQA examples from the official MedQA train split;
- 200 PubMedQA PQA-L examples from the selected official fold's train set.

Keep task identity explicit (`task_name=medqa_mcq` or `task_name=pubmedqa_evidence`) so the model sees the correct task schema.

Use a weighted sampler or deterministic interleaving so the larger MedQA dataset does not completely drown out PubMedQA. Start with an approximate 90:10 MedQA:PubMedQA example mix in each epoch; log the actual counts. Do not upsample the 200 PubMedQA rows excessively.

Validation:

- 300 MedQA examples from the official validation split;
- approximately 50 PubMedQA dev examples from the selected official fold.

The validation sets are separate by task. Report each task's metrics separately.

### 6.3 SFT row representation

Normalize every sample into a common internal structure:

```json
{
  "example_id": "stable_hash_or_source_id",
  "source": "medqa",
  "task_name": "medqa_mcq",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."}
  ],
  "target": "{\"answer\":\"C\"}",
  "label": "C",
  "split": "train"
}
```

Use the equivalent structure for PubMedQA with `task_name=pubmedqa_evidence`, target `{"decision":"yes"}`, and label `yes`.

SFT must mask loss on the prompt/system/user portion and compute loss on the assistant target tokens only. Add a test verifying the assistant-target masking behavior.

### 6.4 DPO pair construction

Build exactly 250 pairs from the disjoint 250-example PubMedQA PQA-L train subset.

Canonical pair representation expected by the DPO training layer:

```json
{
  "example_id": "stable_source_id",
  "prompt": "...question and abstract context only...",
  "chosen": "{\"decision\":\"yes\"}",
  "rejected": "{\"decision\":\"no\"}",
  "gold_label": "yes",
  "negative_label": "no",
  "source": "pubmedqa_pqa_l",
  "preference_origin": "synthetic_from_expert_gold_label"
}
```

Construction rules:

1. Prompt uses question and context only.
2. `chosen` is the gold `final_decision` encoded using the canonical JSON response schema.
3. `rejected` is one of the other two legal labels, selected deterministically with a seed; never choose the gold label.
4. Keep chosen and rejected output formats identical apart from the decision value.
5. Save the chosen and rejected labels, PMID/example ID, construction seed, and method for auditing.
6. Verify exactly 250 records, no duplicate source IDs, no overlap with PubMedQA SFT/dev/test, and no invalid labels.

**Research limitation to state in the report:** these are *synthetic label-derived preference pairs*, not clinician-ranked or human preference annotations. They demonstrate the DPO pipeline and optimize preference for the expert gold decision; they do not establish that DPO learned a clinically valid reasoning style. If time permits, add a small manually reviewed audit of a sample of pairs, but do not mislabel the whole dataset as human preference data.

Do not include long answers/conclusions in the DPO prompt. Do not fabricate rejected rationales. This first DPO experiment trains answer-decision preference only.

### 6.5 Dataset QA report

Produce `reports/data_quality_report.md` with:

- source URLs and revisions/SHAs;
- official and sampled split counts;
- class distribution by partition;
- examples of normalized rows with PHI-free public content (public dataset examples only);
- malformed/missing-row counts;
- duplicate and overlap checks;
- median/95th percentile token lengths;
- truncation counts and truncation policy;
- DPO chosen/rejected label distribution;
- fingerprint and seed.

Fail data preparation if any leakage assertion fails.

---

## 7. Task 2 — Baseline evaluation

### 7.1 Baseline runs

Run at least:

| Run | Model | Prompting | Purpose |
|---|---|---|---|
| `baseline_qwen_zero_shot` | Qwen/Qwen3.5-2B | zero-shot | local pre-SFT reference |
| `baseline_qwen_few_shot` | Qwen/Qwen3.5-2B | 3-shot | in-context reference |
| `baseline_openai_frontier` | OpenAI `gpt-6.3-astra` at time of plan verification | zero-shot | external frontier comparison |

The OpenAI model ID must be configurable. At execution, confirm that the configured ID is currently available to the API account; record the exact returned model ID. If the API no longer offers it, list currently available model IDs from official API documentation and require explicit config change rather than silently selecting another.

For the local model, evaluate the same fixed 500-example MedQA test manifest and 500-example PubMedQA official test set. For the OpenAI baseline, use those same IDs where budget permits. The primary comparison should use a shared subset if an API budget cap forces a smaller OpenAI sample; make the shared IDs explicit and apply the same IDs to the local model's comparison row.

### 7.2 Few-shot construction

- Use three examples from the corresponding training partition only.
- Select examples deterministically (fixed list or fixed seed); do not retrieve examples from validation/test.
- Show both input and correct target in each demonstration.
- Use task-matched examples: MedQA prompts get MedQA demonstrations; PubMedQA prompts get PubMedQA demonstrations.
- Record the demonstration IDs and prompt-template version.

### 7.3 OpenAI API baseline

- Read the API key from `OPENAI_API_KEY`; never put it into notebook source or MLflow params.
- Use the Responses API or supported current SDK interface.
- Use structured output/JSON schema enforcement if supported for the selected model, but still run the same local strict parser on returned text.
- Add retry with exponential backoff for transient errors and bounded retries for rate limits.
- Store model ID, response usage, request ID, latency, and price snapshot; do not store secret headers.
- Add `MAX_OPENAI_USD` configuration and stop before exceeding it.
- Run a 10-example smoke test first; only run the full shared sample if the estimated cost is under the configured cap.
- Record API errors/missing responses; never silently drop examples from the evaluation denominator.

The OpenAI result is an external reference, not a model that can be fine-tuned on the Colab GPU. Keep its API cost and local GPU usage separate.

### 7.4 Baseline outputs

Save:

```text
outputs/baselines/qwen_zero_shot_medqa.jsonl
outputs/baselines/qwen_few_shot_medqa.jsonl
outputs/baselines/openai_zero_shot_medqa.jsonl
outputs/baselines/qwen_zero_shot_pubmedqa.jsonl
outputs/baselines/qwen_few_shot_pubmedqa.jsonl
outputs/baselines/openai_zero_shot_pubmedqa.jsonl
```

Each row must contain example ID, prompt hash, raw generation, parsed prediction, gold label, validity flag, latency, model ID, run ID, and token usage if available.

---

## 8. Task 3 — QLoRA SFT experiments

### 8.1 Common SFT behavior

- Use QLoRA 4-bit NF4 with double quantization.
- Use FP16 compute on the T4.
- Freeze base model weights and the visual encoder.
- Train only PEFT adapter parameters.
- Use the same train/validation manifests and prompt templates in each configuration.
- Train for one epoch initially to fit the single-session budget.
- Log train/eval loss and task-specific validation scores.
- Save adapter and tokenizer/processor references after each run.

### 8.2 Core runs

The main comparison should isolate LoRA rank while holding other factors constant.

| Setting | SFT-A | SFT-B |
|---|---:|---:|
| Train examples | 2,200 total (2,000 MedQA + 200 PubMedQA) | same |
| Epochs | 1 | 1 |
| LoRA rank (`r`) | 8 | 16 |
| LoRA alpha | 16 | 32 |
| LoRA dropout | 0.05 | 0.05 |
| Learning rate | 2e-4 | 2e-4 |
| Target modules | standard attention + Gated DeltaNet | same |
| Effective batch size | 8 | 8 |
| Max sequence length | 1,024, fallback 768 | same |
| Optimizer | AdamW; use 8-bit optimizer only if tested | same |

The target module list must include the model-specific Gated DeltaNet projections discovered during the smoke test, as well as regular-attention projections. Record the actual exact module paths matched by PEFT.

### 8.3 Ablation

Run one data-size ablation using SFT-A settings:

| Setting | SFT-A reference | SFT-data-ablation |
|---|---:|---:|
| MedQA examples | 2,000 | 1,000 |
| PubMedQA SFT examples | 200 | same 200 |
| LoRA rank | 8 | 8 |
| Alpha | 16 | 16 |
| Learning rate | 2e-4 | 2e-4 |
| Target modules | same | same |
| Epochs | 1 | 1 |

The 1,000 MedQA examples must be a deterministic, label-stratified subset of the 2,000-example SFT-A MedQA train manifest. The PubMedQA SFT examples remain fixed. This isolates the impact of reducing MedQA training volume.

Optional stretch experiment (only if the core runs finish): add FFN target modules (`gate_proj`, `up_proj`, `down_proj`) and measure whether broader adaptation helps. Do not make this a core requirement for the single-session run.

### 8.4 Optimizer and scheduling

Use a conservative scheduler and warmup. Initial settings:

```yaml
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
num_train_epochs: 1
learning_rate: 0.0002
lr_scheduler_type: cosine
warmup_ratio: 0.03
weight_decay: 0.0
max_grad_norm: 1.0
logging_steps: 10
eval_strategy: steps
save_strategy: steps
save_steps: 50
save_total_limit: 2
```

The actual total step count depends on the data batching implementation. Calculate and log it before training. If training time is too high, use a documented lower `max_steps` for the first smoke run, but do not present a smoke run as a completed one-epoch experiment.

### 8.5 Model selection

Choose the SFT checkpoint for DPO using validation results only. Use a predeclared selection rule:

- primary: mean of MedQA validation accuracy and PubMedQA validation accuracy, each task weighted equally;
- tie-breaker: higher MedQA validation accuracy;
- further tie-breaker: lower validation loss.

Also report both task-specific validation metrics. Because PubMedQA dev is only around 50 examples, explicitly warn that the PubMedQA validation estimate is noisy. Do not use final test performance to pick the SFT checkpoint.

### 8.6 SFT deliverables

For each SFT run save:

- adapter weights and adapter config;
- resolved YAML config;
- trainer state and checkpoint metadata;
- training/evaluation loss history;
- MLflow run ID;
- validation predictions and metrics;
- peak VRAM and elapsed time.

---

## 9. Task 4 — DPO alignment-lite

### 9.1 DPO goal

Start from the SFT checkpoint selected by the validation-only rule. Train on 250 label-derived preference pairs from PubMedQA PQA-L training data, disjoint from the PubMedQA SFT subset, dev set, and official test set.

### 9.2 Initial DPO configuration

```yaml
num_preference_pairs: 250
beta: 0.1
learning_rate: 5.0e-6
num_train_epochs: 1
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
max_prompt_length: 768
max_completion_length: 64
fp16: true
bf16: false
```

Use TRL `DPOTrainer` with the current supported `prompt`, `chosen`, and `rejected` format. Ensure the assistant response tokens, not prompt tokens, are used in the preference loss. Keep the reference-policy setup PEFT-aware and test that it does not duplicate the entire base model unnecessarily in VRAM.

Before training, implement a one-batch DPO smoke test that confirms:

- policy and reference log probabilities can be computed;
- chosen/rejected tokenization is correct;
- gradients are non-zero for adapter parameters;
- one optimizer step completes;
- the adapter saves and reloads.

Because TRL APIs evolve, pin a version whose current API supports the model class and PEFT integration. Do not invent unsupported trainer arguments. Confirm each argument from the pinned package API and tests.

### 9.3 DPO tracking

Log:

- beta, learning rate, pair count, epochs, batch/accumulation, sequence limits;
- chosen/rejected construction type (`synthetic_from_expert_gold_label`);
- train loss, chosen reward, rejected reward, reward margin, preference accuracy where exposed;
- PubMedQA and MedQA validation metrics before/after DPO;
- VRAM, time, MLflow run ID, adapter path.

### 9.4 DPO fallback

If DPO cannot be completed because of memory, incompatible TRL APIs, or session budget:

1. Preserve and evaluate the selected SFT checkpoint.
2. Run a rejection-sampling pass on the same 250 prompts if time allows: generate a small number of candidate outputs per prompt, parse labels, and select the candidate matching the expert label. Save selected responses and selection rate.
3. If all candidate outputs are incorrect or invalid, do not claim alignment success; report the rejection-sampling failure rate.
4. Do not relabel rejection sampling as DPO.

A completed SFT project with a clearly documented DPO blocker is preferable to losing all artifacts while attempting an unstable run.

---

## 10. Task 5 — Evaluation design

### 10.1 Main metrics

| Metric | MedQA | PubMedQA | Notes |
|---|---|---|---|
| Accuracy / exact answer match | yes | yes | headline task metric |
| Macro-F1 | yes | yes | equal treatment of classes |
| Per-class precision/recall/F1 | A/B/C/D | yes/no/maybe | reveal class imbalance |
| Strict JSON validity | yes | yes | format reliability |
| Invalid-output rate | yes | yes | count as incorrect in headline score |
| Confusion matrix | yes | yes | saved artifact |
| Train loss / validation loss | yes | yes | training diagnostics |
| DPO preference accuracy/reward margin | n/a | yes | alignment diagnostics |

Do not use ROUGE as a primary metric because the main supervised targets are short class labels, not free-form reference explanations. ROUGE may be added only for a separately defined long-answer generation experiment with reference text.

### 10.2 Evaluation model states

At minimum evaluate these states:

1. Qwen3.5-2B zero-shot baseline;
2. Qwen3.5-2B 3-shot baseline;
3. SFT-A (rank 8);
4. SFT-B (rank 16);
5. SFT-data-ablation;
6. SFT checkpoint selected for DPO;
7. DPO adapter (or rejection-sampling output if DPO fallback used);
8. OpenAI frontier zero-shot baseline.

Where the selected SFT checkpoint duplicates SFT-A or SFT-B, avoid redundant generation and link the same prediction artifact/run instead of re-running it.

### 10.3 Fixed evaluation manifests

Use exactly the same MedQA 500-example test manifest and PubMedQA 500-example official test manifest for all model comparisons. The OpenAI run may use a smaller cost-capped shared subset, but then all local rows in that specific comparison table must be computed on the same subset.

Save test IDs before any training. Test labels must only be loaded by the evaluation process, not the training process.

### 10.4 Metric implementation

Implement metrics independently of generation code. Tests must cover:

- all-correct predictions;
- all-wrong predictions;
- missing/invalid JSON;
- unsupported label;
- class absent from predictions;
- class-imbalanced samples;
- strict matching and case normalization.

Use scikit-learn `accuracy_score`, `f1_score(average="macro")`, `classification_report`, and confusion matrix as appropriate. For PubMedQA, also run/compare against the official evaluation convention where possible: predictions are keyed by PMID and scored for accuracy and macro-F1 on all and only the official test IDs.

### 10.5 Statistical reporting

For the 500-item test sample, report:

- raw numerator/denominator for accuracy;
- macro-F1 and class-wise support;
- bootstrap 95% confidence interval for accuracy where feasible;
- paired per-example comparison between baseline and fine-tuned model (e.g. bootstrap difference or McNemar test for paired binary correctness).

Do not overclaim small score differences from a 500-example sample. State that the PubMedQA held-out set is 500 items and MedQA is a deterministic 500-item sample from its official test split.

### 10.6 Error analysis

Save a stratified set of incorrect/invalid outputs with:

- example ID;
- task;
- gold label;
- prediction;
- raw output;
- parse failure reason;
- model/run name.

Categorize errors at least as:

- wrong class/option;
- invalid JSON;
- multiple labels;
- no answer/refusal;
- truncation;
- evidence/context not used (manual review sample only).

Do not publish private chain-of-thought. The project should store final answers and concise diagnostic categories, not hidden reasoning traces.

---

## 11. One-session Colab execution plan

### 11.1 Notebook design

The notebook should have clearly separated, restart-safe sections:

1. Mount Drive and establish paths.
2. Detect hardware and print diagnostics.
3. Install pinned requirements.
4. Clone/open repository and record Git SHA.
5. Load config and set seeds.
6. Download and validate datasets.
7. Build deterministic manifests and leakage report.
8. Initialize MLflow and log data-preparation run.
9. Load Qwen3.5-2B in 4-bit and run the model/LoRA smoke test.
10. Run zero-shot and few-shot local baselines.
11. Run the OpenAI baseline (optional if API key/cost approval not configured).
12. Train SFT-A and evaluate validation.
13. Train SFT-B and evaluate validation.
14. Train data ablation and evaluate validation.
15. Select best SFT checkpoint from validation metrics.
16. Build/validate DPO pairs.
17. Run DPO smoke test and full DPO; fall back to rejection-sampling if required.
18. Run final fixed test evaluation for every selected model state.
19. Generate MLflow comparison table and report.
20. Verify all artifacts exist in Drive; export the MLflow store and final report.

Each section must be safely re-runnable. Use `outputs/markers/` or MLflow run metadata to detect completed tasks, but do not skip a task merely because an output directory exists; verify artifact checksums and config identity.

### 11.2 Priority order if the session is interrupted

The full scope is the target, but never sacrifice all results to chase the final stage. Preserve work in this order:

- **P0:** dataset manifests, tests, baseline predictions, one complete SFT run, MLflow logs, Drive persistence;
- **P1:** second SFT run, data ablation, final validation comparisons;
- **P2:** DPO smoke test and DPO run (or rejection-sampling fallback);
- **P3:** full local final-test matrix, OpenAI API extension, figures/report polishing.

If a time limit is reached, resume from saved Drive artifacts in another session without redoing completed work. The experiment plan still requires all stages; this priority list is only an interruption policy.

### 11.3 Runtime budget controls

- Start with a 10-example end-to-end smoke test.
- Use a configurable `MAX_TRAINING_STEPS` for debugging only; the final runs must record whether they completed one epoch.
- Use a configurable `MAX_OPENAI_USD` cost cap.
- Check remaining session availability between major stages where Colab exposes it; do not rely on a particular duration.
- Save the adapter immediately at the end of each run and write a completion marker with run ID/config hash.
- If an experiment is interrupted, resume from its last valid checkpoint, not from an unverified half-written checkpoint.

---

## 12. Suggested configuration files

### `configs/model.yaml`

```yaml
model_id: Qwen/Qwen3.5-2B
model_revision: null  # resolve once, persist in run metadata
trust_remote_code: false  # change only if required and documented by pinned Transformers
load_in_4bit: true
bnb_4bit_quant_type: nf4
bnb_4bit_use_double_quant: true
compute_dtype: float16
fp16: true
bf16: false
use_cache: false
attn_implementation: sdpa
freeze_vision_encoder: true
```

### `configs/data.yaml`

```yaml
seed: 42
medqa:
  dataset_id: awinml/medqa
  config: questions
  train_samples: 2000
  validation_samples: 300
  test_samples: 500
  stratify_by: answer_idx
pubmedqa:
  source: official_github
  source_repo: https://github.com/pubmedqa/pubmedqa
  official_fold: 0
  sft_samples: 200
  dpo_pairs: 250
  dev_samples: use_all_official_fold_dev
  test_samples: use_all_official_test
```

The exact MedQA stratification column must be confirmed against the downloaded schema; adapt if the source uses a different field name.

### `configs/sft_rank8.yaml`

```yaml
run_name: sft_rank8
seed: 42
num_train_epochs: 1
learning_rate: 0.0002
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
max_sequence_length: 1024
lora_r: 8
lora_alpha: 16
lora_dropout: 0.05
packing: false
```

### `configs/sft_rank16.yaml`

```yaml
run_name: sft_rank16
seed: 42
num_train_epochs: 1
learning_rate: 0.0002
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
max_sequence_length: 1024
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
packing: false
```

### `configs/sft_data_ablation.yaml`

```yaml
run_name: sft_data_ablation_1000
seed: 42
medqa_train_samples: 1000
pubmedqa_sft_samples: 200
num_train_epochs: 1
learning_rate: 0.0002
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
max_sequence_length: 1024
lora_r: 8
lora_alpha: 16
lora_dropout: 0.05
packing: false
```

### `configs/dpo.yaml`

```yaml
run_name: dpo_pubmedqa_250
seed: 42
preference_pairs: 250
beta: 0.1
learning_rate: 0.000005
num_train_epochs: 1
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
max_prompt_length: 768
max_completion_length: 64
fp16: true
bf16: false
```

These are initial values, not a promise that every value will fit every Colab allocation. The smoke test and measured VRAM determine whether sequence length/targets must be reduced. Any deviation must be logged and documented.

---

## 13. Test plan and acceptance criteria

### 13.1 Unit tests (CPU-friendly)

- dataset schema adapters parse representative MedQA and PubMedQA rows;
- answer label normalization works;
- official split generator is deterministic;
- train/dev/test and SFT/DPO partitions have no overlap;
- prompts exclude PubMedQA answer/conclusion fields;
- chat templates produce valid model inputs;
- strict JSON parser detects malformed and unsupported responses;
- metrics calculate correctly for known examples;
- config validation rejects impossible/invalid settings;
- model target-module inspection catches missing Gated DeltaNet modules;
- MLflow logging utility records a small dummy run.

### 13.2 GPU smoke tests

Before long training:

- model loads on the assigned T4;
- a short prompt generates the expected structured response format (accuracy not required for smoke test);
- 4-bit model forward pass succeeds;
- PEFT adapter attaches to intended modules;
- backward pass produces non-zero gradients for trainable adapter weights;
- one optimizer step completes;
- one mini SFT run completes;
- adapter save/reload yields valid inference;
- one mini DPO batch computes its loss and updates adapter parameters;
- Drive persistence and adapter reload succeed.

### 13.3 Definition of done

The project is complete only when all applicable deliverables exist and are verified:

- [ ] Reproducible Git repository with README, configuration, environment files, tests, and Colab notebook.
- [ ] Qwen3.5-2B exact model ID/revision recorded.
- [ ] MedQA sample manifests: 2,000 train, 300 validation, 500 fixed test.
- [ ] PubMedQA official fold split reproduced and recorded.
- [ ] 200 PubMedQA SFT examples and 250 disjoint DPO pairs prepared.
- [ ] Data QA and leakage report passes.
- [ ] Qwen zero-shot baseline evaluated.
- [ ] Qwen 3-shot baseline evaluated.
- [ ] One OpenAI frontier baseline evaluated or API-unavailable/cost blocker documented.
- [ ] SFT-A rank-8 completed and evaluated.
- [ ] SFT-B rank-16 completed and evaluated.
- [ ] 1,000-example data-size ablation completed and evaluated.
- [ ] DPO completed on 250 pairs, or rejection-sampling fallback completed and accurately labeled; any failure documented.
- [ ] All final model states evaluated on the same fixed test manifests.
- [ ] Metrics, predictions, confusion matrices, error analysis, and checkpoints saved.
- [ ] MLflow contains all runs, parameters, metrics, and artifacts.
- [ ] Final report compares baselines, SFT runs, ablation, and DPO.
- [ ] README includes limitations and a clear statement that benchmark performance is not clinical validation.

A task is not complete just because its notebook cell ran. The expected files must exist, be readable, and be linked to an MLflow run.

---

## 14. Final report structure

Create `reports/experiment_results.md` with:

1. **Executive summary:** what ran, what did not, and key measured results.
2. **Research question and hypotheses.**
3. **Model:** Qwen3.5-2B model ID, license, revision, architecture notes, quantization, and actual LoRA targets.
4. **Datasets:** sources, licenses, official split policy, sample sizes, manifests, and leakage checks.
5. **Methodology:** prompt templates, baseline protocol, SFT settings, ablation, DPO pair construction, fallback.
6. **Environment:** Colab GPU, VRAM, software versions, session constraints.
7. **Results:** task-separated tables for MedQA and PubMedQA, plus per-class metrics and JSON validity.
8. **Ablation analysis:** data-volume impact and rank comparison.
9. **Alignment analysis:** DPO reward/preference metrics and downstream benchmark changes.
10. **Error analysis:** representative error categories and invalid outputs.
11. **Limitations:** small model, sampled MedQA test set, limited PQA-L data, synthetic DPO pairs, possible data contamination, model/dataset benchmark limitations, and no clinical validation.
12. **Reproducibility:** commands, configs, Git SHA, dataset manifests, MLflow run IDs, adapter artifact locations.
13. **Conclusion and next steps.**

Every table in the report must be generated from saved evaluation outputs, not manually typed values.

---

## 15. First commands the implementation should support

The exact CLI can be adapted, but support equivalent operations:

```bash
# 1. Validate environment and model compatibility
python -m medqa_project.model.load --smoke-test

# 2. Prepare the sampled datasets and audit leakage
python scripts/prepare_data.py --config configs/data.yaml

# 3. Run local and OpenAI baselines
python scripts/run_baselines.py --config configs/baseline.yaml

# 4. Run the two core SFT configurations
python scripts/run_sft.py --config configs/sft_rank8.yaml
python scripts/run_sft.py --config configs/sft_rank16.yaml

# 5. Run the data-size ablation
python scripts/run_sft.py --config configs/sft_data_ablation.yaml

# 6. Build/validate DPO pairs and train DPO
python scripts/run_dpo.py --config configs/dpo.yaml

# 7. Evaluate all saved model states on fixed test manifests
python scripts/evaluate.py --config configs/baseline.yaml --split test

# 8. Export metrics and report tables
python scripts/export_results.py --output reports/experiment_results.md
```

Also provide `--dry-run` for all stages that can be validated without a GPU or paid API request.

---

## 16. References to use during implementation

Prefer primary documentation. Re-check these pages at implementation time because model libraries and APIs evolve.

### Model and training

- Qwen3.5-2B model card: <https://huggingface.co/Qwen/Qwen3.5-2B>
- Qwen3.5-2B-Base model card (reference only; not the selected checkpoint): <https://huggingface.co/Qwen/Qwen3.5-2B-Base>
- Qwen3.5 Transformers documentation: <https://huggingface.co/docs/transformers/main/model_doc/qwen3_5>
- Axolotl Qwen3.5 fine-tuning notes, including Gated DeltaNet LoRA target modules: <https://github.com/axolotl-ai-cloud/axolotl/tree/main/examples/qwen3.5>
- PEFT documentation: <https://huggingface.co/docs/peft/index>
- TRL documentation: <https://huggingface.co/docs/trl/index>
- Bitsandbytes quantization documentation: <https://huggingface.co/docs/transformers/quantization/bitsandbytes>

### Datasets

- MedQA dataset card: <https://huggingface.co/datasets/awinml/medqa>
- Original MedQA repository: <https://github.com/jind11/MedQA>
- PubMedQA homepage and paper links: <https://pubmedqa.github.io/>
- Official PubMedQA repository and split/evaluation code: <https://github.com/pubmedqa/pubmedqa>
- PubMedQA Hugging Face mirror: <https://huggingface.co/datasets/bigbio/pubmed_qa>

### Experiment tracking and external baseline

- MLflow Tracking: <https://mlflow.org/docs/latest/ml/tracking/>
- OpenAI current API models: <https://developers.openai.com/api/docs/models>
- OpenAI GPT-6.3 Astra model page (model ID and limits must be rechecked before use): <https://developers.openai.com/api/docs/models/gpt-6.3-astra>

---

## 17. Codex execution checklist

Before implementation:

- [ ] Read this complete plan.
- [ ] Confirm repository path and whether the user has a GitHub remote; do not assume credentials.
- [ ] Inspect current Qwen3.5-2B model card and Transformers support.
- [ ] Confirm the selected library stack supports loading, QLoRA injection, SFT, and DPO for this exact model architecture.
- [ ] Add a short architecture compatibility note to `MODEL_CARD_NOTES.md`.

Before GPU training:

- [ ] Confirm T4 GPU and available VRAM.
- [ ] Confirm FP16 path; avoid BF16 on T4.
- [ ] Confirm 4-bit model load and one forward/backward step.
- [ ] Confirm all intended LoRA module suffixes matched.
- [ ] Confirm visual modules are frozen/not adapted.
- [ ] Confirm Drive paths and artifact round-trip.
- [ ] Confirm data split counts, pair counts, and zero leakage.
- [ ] Confirm MLflow can log a test run and artifact.

Before final delivery:

- [ ] Verify every model checkpoint and prediction artifact can be reopened.
- [ ] Verify MLflow run IDs link to actual files.
- [ ] Verify all results tables are generated from prediction files.
- [ ] Verify no API key, data dump, or model checkpoint is committed.
- [ ] Verify limitations and medical safety statement are present.
- [ ] Provide the user with exact run commands and artifact locations.

**End of plan.**
