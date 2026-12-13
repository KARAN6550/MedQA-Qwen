# Medical QA Fine-Tuning with Qwen3.5-2B

## Overview

A reproducible medical-domain question-answering research project
focused on fine-tuning Qwen3.5-2B using QLoRA.

The project evaluates whether supervised fine-tuning (SFT), followed
by a preference-optimization stage (DPO), improves performance on
medical and biomedical QA benchmarks.

## Base Model

- Model: Qwen/Qwen3.5-2B
- Fine-tuning: 4-bit QLoRA
- Target hardware: Google Colab NVIDIA T4
- Precision: FP16

## Datasets

- MedQA
- PubMedQA (expert-labeled subset)

## Experiment Stages

1. Engineering foundation
2. Dataset preparation and validation
3. Baseline evaluation
4. QLoRA supervised fine-tuning
5. DPO alignment experiment
6. Final evaluation and reporting

## Project Plan

See [plan.md](plan.md) for the complete implementation
plan, technical decisions, milestones, and acceptance criteria.

## Disclaimer

This is an academic research and benchmark project.
It is not clinically validated and is not intended for
diagnosis, treatment recommendations, or patient care.
