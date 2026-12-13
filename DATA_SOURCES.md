# Dataset Sources and Split Strategy

## 1. MedQA

- Hugging Face: https://huggingface.co/datasets/awinml/medqa
- Original repository: https://github.com/jind11/MedQA
- Configuration: `questions`
- Language: English (USMLE)

### Official Splits

| Split | Official Size | Planned Sample |
|---|---:|---:|
| Train | 10,178 | 2,000 |
| Validation | 1,272 | 300 |
| Test | 1,273 | 500 |

### Usage

- Train: Supervised Fine-Tuning (SFT)
- Validation: Model selection and tuning
- Test: Final benchmark evaluation

Sampling will use seed 42 and stratification by correct answer label.

## 2. PubMedQA

- Official website: https://pubmedqa.github.io/
- Official repository: https://github.com/pubmedqa/pubmedqa
- Research paper: https://aclanthology.org/D19-1259/
- Hugging Face mirror: https://huggingface.co/datasets/bigbio/pubmed_qa

### Dataset Subsets

| Subset | Approximate Size | Usage |
|---|---:|---|
| PQA-L | 1,000 | Core experiment |
| PQA-A | 211.3K | Excluded |
| PQA-U | 61.2K | Excluded |

Only the expert-labeled PQA-L subset will be used.

### Official Split Strategy

- 500 examples: Held-out test set.
- 500 examples: Cross-validation pool.
- Fold 0: Approximately 450 training and 50 development examples.

### Planned Usage

| Partition | Planned Size | Purpose |
|---|---:|---|
| Fold-0 train | ~450 | Training pool |
| PubMedQA SFT | 200 | Supervised fine-tuning |
| PubMedQA DPO | 250 | Preference optimization |
| Fold-0 dev | ~50 | Validation |
| Official test | 500 | Final evaluation |

The SFT and DPO subsets must be disjoint.

## 3. Data Integrity Rules

1. Preserve official train, validation, and test boundaries.
2. Never use test examples during training or model selection.
3. Use deterministic sampling with seed 42.
4. Save dataset IDs and hashes in manifests.
5. Check duplicate questions and PMID overlap.
6. Verify dataset schemas and sample counts after downloading.
7. Record dataset revisions and source Git commits.

## 4. Important Research Limitation

DPO preference pairs will be synthetically constructed from expert gold labels.

They are not clinician-ranked or human preference annotations.

All experiments are intended for research and benchmark evaluation only.
