import torch
import native
from quantized_linear import QuantizedLinear


@torch.inference_mode()
def test():
    torch.manual_seed(304)
    for bias in (False, True):
        layer = torch.nn.Linear(576, 1536, bias=bias, device="cuda").eval()
        wrapped = QuantizedLinear(layer).eval()
        pointers = wrapped.codes.data_ptr(), wrapped.scales.data_ptr()
        start = native.calls()
        for length in (1, 4):
            x = torch.randn(1,length,576,device="cuda")
            torch.testing.assert_close(wrapped(x), layer(x), rtol=0, atol=0)
        assert native.calls() == start and wrapped.prefill_calls == 2
        wrapped.decode = True
        rebuilt = (wrapped.codes.cpu().float()*wrapped.scales.cpu()[:,None]).double()
        for _ in range(3):
            x = torch.randn(1,1,576,device="cuda")
            ref = x.cpu().double() @ rebuilt.T
            if bias:
                ref += layer.bias.cpu().double()
            y = wrapped(x)
            assert y.dtype == x.dtype and y.shape == (1,1,1536)
            torch.testing.assert_close(y.cpu().double(),ref,atol=2e-4,rtol=2e-5)
        assert native.calls() - start == wrapped.decode_calls == 3
        assert pointers == (wrapped.codes.data_ptr(), wrapped.scales.data_ptr())
    print("Linear PASS | bias on/off | 4 FP32 prefills | 6 native INT8 decodes | buffers reused")


if __name__ == "__main__":
    test()
