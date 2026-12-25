"""INT8 must skip the layers whose compression damages output quality."""
import torch
import torch.nn as nn

from neurograph.model import quantize_base_lm


class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.up_proj = nn.Linear(8, 16)
        self.down_proj = nn.Linear(16, 8)

    def forward(self, x):
        return self.down_proj(torch.relu(self.up_proj(x)))


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(8, 8)
        self.mlp = TinyMLP()
        self.lm_head = nn.Linear(8, 32)

    def forward(self, x):
        return self.lm_head(self.mlp(self.q_proj(x)))


def test_sensitive_layers_stay_float():
    model = quantize_base_lm(TinyLM().eval())
    assert type(model.mlp.down_proj) is nn.Linear
    assert type(model.lm_head) is nn.Linear


def test_other_linear_layers_are_quantized():
    model = quantize_base_lm(TinyLM().eval())
    assert type(model.q_proj) is not nn.Linear
    assert type(model.mlp.up_proj) is not nn.Linear
    assert model(torch.randn(2, 8)).shape == (2, 32)
