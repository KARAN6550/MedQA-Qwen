"""Medical QA fine-tuning research project using Qwen3.5-2B."""

import os

# Use the tested PyTorch fallback kernels for Qwen3.5 on the Colab T4.
# Set this before package submodules import Transformers.
os.environ["USE_HUB_KERNELS"] = "0"

__version__ = "0.1.0"
