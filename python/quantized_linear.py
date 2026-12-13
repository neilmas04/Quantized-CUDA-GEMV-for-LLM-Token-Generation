"""One explicit FP32 prefill path and one INT8 batch-one decode path."""
import torch
from torch import nn
import native


class QuantizedLinear(nn.Module):
    def __init__(self, original):
        super().__init__()
        if not isinstance(original, nn.Linear) or original.weight.device != torch.device("cuda:0"):
            raise ValueError("Expected a CUDA:0 linear layer")
        self.original = original
        self.in_features = original.in_features
        self.out_features = original.out_features
        codes, scales = native.pack(original.weight)
        self.register_buffer("codes", codes)
        self.register_buffer("scales", scales)
        self.decode = False
        self.prefill_calls = self.decode_calls = 0

    @property
    def weight(self):
        return self.original.weight

    @property
    def bias(self):
        return self.original.bias

    def forward(self, x):
        if not self.decode:
            self.prefill_calls += 1
            return self.original(x)
        y = native.gemv(self.codes, self.scales, x)
        self.decode_calls += 1
        if self.bias is not None:
            y.add_(self.bias)
        return y
