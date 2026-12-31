import pytest
import torch
import torch.nn as nn

DTYPES = [torch.float32, torch.float16, torch.bfloat16]
HIDDEN = [1, 7, 31, 33, 64, 128, 896, 1024, 2048, 4096, 5120, 8192]
SHAPES = [(1, 1), (8, 1), (3, 5), (2, 255), (1, 257), (4, 512)]


class Eager(nn.Module):
    """transformers' LlamaRMSNorm / Qwen3RMSNorm."""

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


def tol(dtype):
    # One or two units of rounding in the storage dtype.
    return {torch.float32: 3e-6, torch.float16: 2.1e-3, torch.bfloat16: 1.6e-2}[dtype]


def close(a, b, rtol, what):
    assert a.dtype == b.dtype and a.shape == b.shape, what
    a, b = a.double().cpu() if a.device.type == "cpu" else a.cpu().double(), b.cpu().double()
    scale = b.abs().max().clamp_min(1e-30)
    err = ((a - b).abs() / (b.abs() + 1e-2 * scale)).max().item()
    assert err <= rtol, f"{what}: {err:.2e} > {rtol:.0e}"


def reference(x, w, g, eps):
    """Exact gradients in fp64 on the CPU, for the fp32-accumulated parts."""
    x, w, g = (t.detach().cpu().double() for t in (x, w, g))
    x.requires_grad_(), w.requires_grad_()
    y = w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))
    return y.detach(), *torch.autograd.grad(y, (x, w), g)


def inputs(shape, dtype, wdtype=None, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(shape, dtype=torch.float32) * 3
    w = torch.randn(shape[-1]) * 0.3 + 1
    g = torch.randn(shape)
    out = torch.promote_types(dtype, wdtype or dtype)
    return x.to("mps", dtype), w.to("mps", wdtype or dtype), g.to("mps", out)


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("hidden", HIDDEN)
@pytest.mark.parametrize("lead", SHAPES, ids=str)
def test_fwd_bwd(rmsn, lead, hidden, dtype):
    eps = 1e-6
    x, w, g = inputs((*lead, hidden), dtype)
    x.requires_grad_(), w.requires_grad_()
    y = rmsn.rms_norm(x, w, eps)
    dx, dw = torch.autograd.grad(y, (x, w), g)

    m = Eager(hidden, eps).to("mps", dtype)
    m.weight.data.copy_(w)
    close(y, m(x), tol(dtype), "forward vs eager")

    y64, dx64, dw64 = reference(x, w, g, eps)
    close(y, y64.to(dtype), tol(dtype), "forward")
    # hidden == 1: dx is ~eps * g, a cancellation that the storage dtype cannot resolve.
    if hidden > 1:
        close(dx, dx64.to(dtype), 40 * tol(dtype), "dx")
    close(dw, dw64.to(dtype), 40 * tol(dtype), "dweight")


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_not_worse_than_eager(rmsn, dtype):
    """Mean error against fp64 matches the eager path's (fp32 dweight, a sum over 2048
    rows, is allowed 25% more; both are around one fp32 ulp)."""
    x, w, g = inputs((4, 512, 1024), dtype)
    x.requires_grad_(), w.requires_grad_()
    m = Eager(1024).to("mps", dtype)
    m.weight.data.copy_(w)
    ref = reference(x, w, g, 1e-6)
    y, e = rmsn.rms_norm(x, w, 1e-6), m(x)
    ours = (y, *torch.autograd.grad(y, (x, w), g))
    eager = (e, *torch.autograd.grad(e, (x, m.weight), g))
    for name, a, b, r in zip(("y", "dx", "dweight"), ours, eager, ref):
        ea, eb = ((t.detach().cpu().double() - r).abs().mean().item() for t in (a, b))
        assert ea <= 1.25 * eb, (name, ea, eb)


@pytest.mark.parametrize("wdtype", DTYPES, ids=str)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_mixed_dtypes(rmsn, dtype, wdtype):
    x, w, g = inputs((3, 40, 96), dtype, wdtype)
    x.requires_grad_(), w.requires_grad_()
    m = Eager(96).to("mps", wdtype)
    m.weight.data.copy_(w)
    y, e = rmsn.rms_norm(x, w, 1e-6), m(x)
    assert y.dtype == torch.promote_types(dtype, wdtype)
    t = max(tol(dtype), tol(wdtype))
    close(y, e, t, "forward")
    for a, b in zip(torch.autograd.grad(y, (x, w), g), torch.autograd.grad(e, (x, m.weight), g)):
        close(a, b, 40 * t, "grad")


@pytest.mark.parametrize("how", ["transpose", "slice", "step", "offset", "expand"])
def test_noncontiguous(rmsn, how):
    b = torch.randn(6, 48, 64, device="mps")
    x = {
        "transpose": lambda: b.transpose(1, 2),
        "slice": lambda: b[:, :, 5:53],
        "step": lambda: b[:, ::2, ::2],
        "offset": lambda: b[2:],
        "expand": lambda: b[:1].expand(4, -1, -1),
    }[how]()
    h = x.shape[-1]
    wb = torch.randn(2 * h, device="mps")
    for w in (wb[:h], wb[h:], wb[::2]):
        g = torch.randn(x.shape[0], h, x.shape[1], device="mps").transpose(1, 2)
        a = [t.detach().requires_grad_() for t in (x, w)]
        c = [t.detach().clone().contiguous().requires_grad_() for t in (x, w)]
        ya, yc = rmsn.rms_norm(*a, 1e-6), rmsn.rms_norm(*c, 1e-6)
        assert torch.equal(ya, yc)
        for p, q in zip(torch.autograd.grad(ya, a, g), torch.autograd.grad(yc, c, g.contiguous())):
            assert torch.equal(p, q)


def test_leading_dims_and_empty(rmsn):
    w = torch.ones(16, device="mps", requires_grad=True)
    for shape in [(16,), (5, 16), (2, 3, 4, 5, 16), (0, 16), (2, 0, 16)]:
        x = torch.randn(shape, device="mps", requires_grad=True)
        y = rmsn.rms_norm(x, w, 1e-6)
        assert y.shape == x.shape
        dx, dw = torch.autograd.grad(y.sum(), (x, w))
        assert dx.shape == x.shape and torch.isfinite(dw).all()
        if x.numel() == 0:
            assert dw.abs().sum() == 0


def test_large_and_zero_inputs(rmsn):
    # Squares overflow fp16; a zero row has only eps in the denominator.
    x = torch.full((2, 8), 3e4, dtype=torch.float16, device="mps")
    x[1] = 0
    y = rmsn.rms_norm(x, torch.ones(8, dtype=torch.float16, device="mps"), 1e-6)
    assert torch.allclose(y[0], torch.ones_like(y[0]), atol=1e-3) and (y[1] == 0).all()


def test_nan_propagates_per_row(rmsn):
    x = torch.randn(3, 64, device="mps")
    x[1, 5] = float("nan")
    y = rmsn.rms_norm(x, torch.ones(64, device="mps"), 1e-6).cpu()
    assert y[1].isnan().all() and y[[0, 2]].isfinite().all()


def test_deterministic(rmsn):
    x, w, g = inputs((4, 1000, 1024), torch.bfloat16)
    a = rmsn.rms_norm_backward(g, x, w, 1e-6)
    for _ in range(5):
        b = rmsn.rms_norm_backward(g, x, w, 1e-6)
        assert all(torch.equal(p, q) for p, q in zip(a, b))


def test_partial_requires_grad(rmsn):
    x, w, g = inputs((2, 9, 32), torch.float32)
    full = rmsn.rms_norm_backward(g, x, w, 1e-6)
    for i in (0, 1):
        t = [x.clone(), w.clone()]
        t[i].requires_grad_()
        rmsn.rms_norm(*t, 1e-6).backward(g)
        assert torch.equal(t[i].grad, full[i]) and t[1 - i].grad is None
    assert not rmsn.rms_norm(x, w, 1e-6).requires_grad
    with torch.no_grad():
        assert not rmsn.rms_norm(x.clone().requires_grad_(), w, 1e-6).requires_grad


def test_double_backward_raises(rmsn):
    x, w, _ = inputs((2, 3, 32), torch.float32)
    x.requires_grad_()
    (dx,) = torch.autograd.grad(rmsn.rms_norm(x, w, 1e-6).sum(), x, create_graph=True)
    with pytest.raises(RuntimeError):
        dx.sum().backward()


def test_bad_inputs_raise(rmsn):
    x = torch.randn(2, 8, device="mps")
    with pytest.raises(RuntimeError):
        rmsn.rms_norm(x, torch.ones(7, device="mps"), 1e-6)
    with pytest.raises(RuntimeError):
        rmsn.rms_norm(x.int(), torch.ones(8, device="mps"), 1e-6)
    with pytest.raises((RuntimeError, NotImplementedError)):
        rmsn.rms_norm(x.cpu(), torch.ones(8), 1e-6)


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_opcheck(rmsn, dtype):
    x, w, g = inputs((2, 5, 64), dtype)
    ops = rmsn.functions.ops
    # test_autograd_registration is not implemented for mps in torch 2.16.
    utils = ("test_schema", "test_faketensor", "test_aot_dispatch_dynamic")
    torch.library.opcheck(ops.rms_norm.default, (x.requires_grad_(), w.requires_grad_(), 1e-6), test_utils=utils)
    torch.library.opcheck(ops.rms_norm_backward.default, (g, x.detach(), w.detach(), 1e-6), test_utils=utils)


class Block(nn.Module):
    def __init__(self, norm, h):
        super().__init__()
        self.a, self.b = nn.Linear(h, h), nn.Linear(h, h)
        self.weight = nn.Parameter(torch.ones(h))
        self.norm = norm

    def forward(self, x):
        return self.b(torch.tanh(self.norm(self.a(x), self.weight, 1e-6)))


@pytest.mark.parametrize("backend", ["inductor", "aot_eager"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_compile_fullgraph(rmsn, backend, dynamic):
    torch.compiler.reset()
    torch.manual_seed(0)
    m = Block(rmsn.rms_norm, 64).to("mps")
    c = torch.compile(m, fullgraph=True, backend=backend, dynamic=dynamic)
    for t in (7, 19):
        x = torch.randn(2, t, 64, device="mps")
        grads = []
        for f in (m, c):
            m.zero_grad()
            y = f(x)
            y.square().sum().backward()
            grads.append([y.detach(), *(p.grad.clone() for p in m.parameters())])
        for a, b in zip(*grads):
            assert torch.allclose(a, b, rtol=1e-4, atol=1e-4)
        with torch.no_grad():
            assert torch.allclose(m(x), c(x), rtol=1e-4, atol=1e-5)
    ex = torch._dynamo.explain(m)(x)
    assert ex.graph_break_count == 0


def test_kernelize_transformers_layer(rmsn):
    """The layer passes `kernels` validation and replaces a real transformers RMSNorm."""
    from pathlib import Path

    from kernels import LocalLayerRepository, Mode, kernelize, use_kernel_mapping
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    repo = LocalLayerRepository(Path(__file__).resolve().parent.parent, layer_name="RMSNorm")
    x = torch.randn(2, 5, 128, device="mps")
    for mode in (Mode.INFERENCE, Mode.TRAINING, Mode.INFERENCE | Mode.TORCH_COMPILE, Mode.TRAINING | Mode.TORCH_COMPILE):
        stock, m = Qwen3RMSNorm(128).to("mps"), nn.Sequential(Qwen3RMSNorm(128)).to("mps")
        m.train(Mode.TRAINING in mode)
        with use_kernel_mapping({"RMSNorm": {"mps": {mode: repo}}}, inherit_mapping=False):
            m = kernelize(m, mode=mode, device="mps", use_fallback=False)
        assert "rms_norm" in str(torch.export.export(m, (x,)).graph) or Mode.TORCH_COMPILE not in mode
        f = torch.compile(m, fullgraph=True) if Mode.TORCH_COMPILE in mode else m
        y = f(x)
        assert torch.allclose(y, stock(x), rtol=1e-5, atol=1e-6)
        if Mode.TRAINING in mode:
            y.sum().backward()
            stock(x).sum().backward()
            assert torch.allclose(m[0].weight.grad, stock.weight.grad, rtol=1e-4, atol=1e-4)
