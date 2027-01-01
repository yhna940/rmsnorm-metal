"""Micro benchmark: this kernel vs transformers' eager RMSNorm, torch.compile of it, and
kernels-community/mlx-rmsnorm (forward only). Variants alternate within every round.

    python dev/bench_micro.py --json bench/micro_torch216.json
"""
import argparse, json, statistics as st, sys, time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "dev"), str(ROOT / "tests")]
import build_local  # noqa: E402
from test_rmsnorm import Eager  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--json"), ap.add_argument("--rounds", type=int, default=9), ap.add_argument("--dtypes", nargs="+", default=["bfloat16", "float32"])
args = ap.parse_args()
k = build_local.load_kernel()
try:
    from kernels import get_kernel
    mlx = get_kernel("kernels-community/mlx-rmsnorm", version=1)
except Exception as e:
    mlx = None; print("mlx-rmsnorm not available:", e)
sync, out = torch.mps.synchronize, []


def ms(f, n):
    sync(); t = time.perf_counter()
    for _ in range(n): f()
    sync(); return (time.perf_counter() - t) / n * 1e3


for dt in (getattr(torch, d) for d in args.dtypes):
    for B, T, H in [(1, 1, 1024), (8, 1, 2048), (1, 1024, 1024), (1, 1024, 2048), (2, 512, 1024), (2, 512, 2048), (4, 512, 1024), (4, 512, 2048), (2, 512, 4096), (1, 512, 8192)]:
        torch.compiler.reset()  # else dynamo hits its recompile limit and silently runs eager
        x = torch.randn(B, T, H, device="mps", dtype=dt)
        m = Eager(H).to("mps", dt); c = torch.compile(m); g = torch.randn_like(x); w = m.weight.detach()
        xg = x.clone().requires_grad_()

        def fb(f):
            def run(): torch.autograd.grad(f(xg), (xg, m.weight), g)
            return run

        def fwd(f):
            def run():
                with torch.no_grad(): f(x)
            return run

        ours = lambda t: k.rms_norm(t, m.weight, 1e-6)
        V = {"fwd": dict(ours=fwd(ours), eager=fwd(m), compile=fwd(c)), "fwd+bwd": dict(ours=fb(ours), eager=fb(m), compile=fb(c))}
        if mlx: V["fwd"]["mlx"] = fwd(lambda t: mlx.rmsnorm_forward(t, w, 1e-6))
        for kind, fs in V.items():
            for f in fs.values(): ms(f, 5)
            # Many calls per sample, so that the synchronize cost does not dominate.
            r = {a: [] for a in fs}
            for i in range(args.rounds):
                for a in (list(fs) if i % 2 else list(fs)[::-1]): r[a].append(ms(fs[a], 50 if T == 1 else 10))
            r = {a: st.median(v) for a, v in r.items()}
            out.append(dict(dtype=str(dt)[6:], shape=[B, T, H], kind=kind, ms=r))
            print(f"{str(dt)[6:]:8s} {str((B, T, H)):15s} {kind:7s} " + "  ".join(f"{a} {v:.4f}" for a, v in r.items())
                  + "  | speedup vs " + "  ".join(f"{a} {v / r['ours']:.2f}x" for a, v in r.items() if a != "ours"), flush=True)
if args.json: Path(args.json).write_text(json.dumps(out, indent=1))
