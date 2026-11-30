"""Regression check of the generic chunk_gated_delta_rule_fwd on gfx1100
after upstream #426: the 2667764 version against the 738aced version,
bitwise outputs on the benchmark shapes and variants, and timings."""

import importlib
import importlib.util
import os
import sys

import torch
from triton.testing import do_bench

W = open("/tmp/fgs-m738.path").read().strip()
sys.path[:0] = [W, os.path.join(W, "src")]
import flaggems_sglang  # noqa: E402
from flaggems_sglang.ops.chunk_gated_delta_rule_fwd import chunk_gated_delta_rule_fwd as new  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "gdn_old", "/tmp/fgs-b.UUl8/src/flaggems_sglang/ops/chunk_gated_delta_rule_fwd.py")
old_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old_mod)
old = old_mod.chunk_gated_delta_rule_fwd
workload = importlib.import_module("baseline.chunk_gated_delta_rule_fwd")
print("resolved on this GPU:", flaggems_sglang.get_op("chunk_gated_delta_rule_fwd").__module__, flush=True)


def call(fn, case):
    *args, kwargs = case
    return fn(*args, **kwargs)


def same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def variant(shape, dtype=torch.bfloat16, l2norm=True, state=False, seqlens=None):
    B, T, H, K, V = shape
    q, k, v, gate, beta, scale, _, _, _, kw = workload.build_case(shape, dtype, "cuda")
    init = None
    if state:
        g = torch.Generator(device="cuda").manual_seed(3)
        n = B if seqlens is None else len(seqlens) - 1
        init = 0.1 * torch.randn(n, H, K, V, device="cuda", generator=g)
    cu = None if seqlens is None else torch.tensor(seqlens, dtype=torch.int32, device="cuda")
    return (q, k, v, gate, beta, scale, init, state, cu, dict(kw, use_qk_l2norm_in_kernel=l2norm))


cases = [(f"bench {s}", workload.build_case(s, torch.bfloat16, "cuda")) for s in workload.SHAPES + workload.MORE_SHAPES]
cases += [
    ("no l2norm (1,2048,16,128,128)", variant((1, 2048, 16, 128, 128), l2norm=False)),
    ("initial + final state (2,1024,16,128,128)", variant((2, 1024, 16, 128, 128), state=True)),
    ("varlen 3 seqs, state (1,2048,16,128,128)", variant((1, 2048, 16, 128, 128), state=True, seqlens=[0, 300, 1100, 2048])),
    ("varlen no state (1,1500,8,128,128)", variant((1, 1500, 8, 128, 128), seqlens=[0, 7, 700, 1500])),
    ("fp16 (1,1024,16,128,128)", variant((1, 1024, 16, 128, 128), dtype=torch.float16)),
    ("K=V=64 (2,777,4,64,64)", variant((2, 777, 4, 64, 64))),
]
bad = 0
for name, case in cases:
    o1, s1 = call(old, case)
    o2, s2 = call(new, case)
    ok = same(o1, o2) and same(s1, s2)
    bad += not ok
    print(f"{'same' if ok else 'DIFF'} {name}", flush=True)
print(f"{len(cases) - bad}/{len(cases)} bitwise identical", flush=True)


def warm(fn, n=50):
    for _ in range(3):
        fn()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n * 1e3


print("== timings (us): before #426 vs after", flush=True)
for name, case in cases[:5]:
    fo, fn_ = (lambda c=case: call(old, c)), (lambda c=case: call(new, c))
    to, tn, wo, wn = [], [], [], []
    for _ in range(3):
        to.append(do_bench(fo, warmup=25, rep=200, return_mode="median") * 1e3)
        tn.append(do_bench(fn_, warmup=25, rep=200, return_mode="median") * 1e3)
    for _ in range(5):
        wo.append(warm(fo))
        wn.append(warm(fn_))
    to, tn, wo, wn = sorted(to)[1], sorted(tn)[1], sorted(wo)[2], sorted(wn)[2]
    print(f"{name:34s} cold {to:9.1f} -> {tn:9.1f} ({to / tn:4.2f}x) | warm {wo:9.1f} -> {wn:9.1f} ({wo / wn:4.2f}x)", flush=True)
