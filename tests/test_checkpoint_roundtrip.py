
"""CPU-friendly test for saving and reloading a PEFT LoRA adapter."""

import torch
from torch import nn

from peft import LoraConfig, PeftModel, get_peft_model


class TinyTextModel(nn.Module):
    """A minimal model used to test adapter persistence."""

    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(4, 4, bias=False)

    def forward(self, features):
        return self.q_proj(features)


def test_lora_adapter_save_and_reload(tmp_path):
    torch.manual_seed(42)

    # Create a small base model and preserve its original weights.
    base_model = TinyTextModel()
    original_state = {
        key: value.detach().clone()
        for key, value in base_model.state_dict().items()
    }

    # Attach a LoRA adapter.
    config = LoraConfig(
        r=2,
        lora_alpha=4,
        target_modules=["q_proj"],
        lora_dropout=0.0,
        bias="none",
    )

    adapted_model = get_peft_model(base_model, config)
    adapted_model.eval()

    # Set non-zero adapter weights so the round-trip checks
    # actual adapter parameters rather than an untouched adapter.
    with torch.no_grad():
        for name, parameter in adapted_model.named_parameters():
            if "lora_A" in name:
                parameter.fill_(0.1)
            elif "lora_B" in name:
                parameter.fill_(0.2)

    test_input = torch.randn(2, 4)

    with torch.no_grad():
        expected_output = adapted_model(test_input)

    # Save the adapter.
    adapter_path = tmp_path / "saved_adapter"
    adapted_model.save_pretrained(adapter_path)

    assert (adapter_path / "adapter_config.json").exists()

    weight_files = [
        "adapter_model.safetensors",
        "adapter_model.bin",
    ]
    assert any(
        (adapter_path / filename).exists()
        for filename in weight_files
    )

    # Recreate the original base model with identical base weights.
    restored_base = TinyTextModel()
    restored_base.load_state_dict(original_state)

    # Reload the saved adapter.
    restored_model = PeftModel.from_pretrained(
        restored_base,
        adapter_path,
        is_trainable=False,
    )
    restored_model.eval()

    # Verify inference output is preserved.
    with torch.no_grad():
        actual_output = restored_model(test_input)

    torch.testing.assert_close(
        actual_output,
        expected_output,
        rtol=1e-5,
        atol=1e-6,
    )

    # Verify reloaded adapter parameters are frozen for inference.
    assert all(
        not parameter.requires_grad
        for parameter in restored_model.parameters()
    )
