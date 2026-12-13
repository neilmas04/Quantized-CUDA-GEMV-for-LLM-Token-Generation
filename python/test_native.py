import torch
import native


def rejects(fn, kind):
    try:
        fn()
    except kind:
        return
    raise AssertionError("Expected a validation error")


@torch.inference_mode()
def test():
    torch.manual_seed(304)
    start = native.calls()
    for stream in (torch.cuda.default_stream(), torch.cuda.Stream()):
        with torch.cuda.stream(stream):
            for m, n in [(7, 3), (513, 1025), (1536, 576), (576, 1536)]:
                w = torch.randn(m, n, device="cuda")
                w[0].zero_()
                q, s = native.pack(w)
                x = torch.randn(1, 1, n, device="cuda")
                y = native.gemv(q, s, x)
                stream.synchronize()
                assert y.shape == (1, 1, m) and y.dtype == torch.float32
                ref = (q.cpu().float() * s.cpu()[:, None]).double() @ x.cpu().double().flatten()
                torch.testing.assert_close(y.cpu().double().flatten(), ref, atol=2e-4, rtol=2e-5)
            rejects(lambda: native.gemv(q, s, x.half()), TypeError)
            rejects(lambda: native.gemv(q, s.cpu(), x), ValueError)
            rejects(lambda: native.gemv(q, s, x.expand(1, 2, n)), ValueError)
            rejects(lambda: native.gemv(q, s[:-1], x), ValueError)
            rejects(lambda: native.gemv(q, s, torch.zeros(2*n, device="cuda")[::2]), ValueError)
            rejects(lambda: native.pack(torch.tensor([[float("nan")]])), RuntimeError)
    assert native.calls() - start == 8
    print("Native CUDA PASS | 8 launches | default + nondefault stream | 12 rejection checks")


if __name__ == "__main__":
    test()
