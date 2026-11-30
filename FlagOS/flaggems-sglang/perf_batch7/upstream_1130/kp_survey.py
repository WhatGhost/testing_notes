"""Survey of kpool_assemble_softmax_rotate_write_cache (upstream #430) on
gfx1100: cold (do_bench) / warm time, kernels per call, a copy moving the
bytes the op touches, the ratio, and the written cache bytes against the
reference."""

import importlib
import os
import sys

import torch
from torch.profiler import ProfilerActivity, profile
from triton.testing import do_bench

W = open("/tmp/fgs-m738.path").read().strip()
sys.path[:0] = [W, os.path.join(W, "src")]
import flaggems_sglang  # noqa: E402
from flaggems_sglang.ops.kpool_assemble_softmax_rotate_write_cache import (  # noqa: E402
    kpool_assemble_softmax_rotate_write_cache as op,
)
from flaggems_sglang.reference.kpool_assemble_softmax_rotate_write_cache import reference  # noqa: E402

bm = importlib.import_module("benchmark.test_kpool_assemble_softmax_rotate_write_cache")
print("resolved on this GPU:", flaggems_sglang.get_op("kpool_assemble_softmax_rotate_write_cache").__module__, flush=True)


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


def kernels_per_call(fn):
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sum(1 for e in prof.events() if e.device_type.name == "CUDA")


print(f"{'dtype':8s} {'shape':58s} {'rows':>5s} {'cold':>7s} {'warm':>7s} {'copy':>7s} {'ratio':>5s} k  cache")
mismatch = 0
for i, shape in enumerate(list(bm.SHAPES) + list(bm.MORE_SHAPES)):
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        (inputs,) = next(iter(bm._input_fn(shape, dtype, "cuda")))
        rows = inputs["req_pool_idx"].numel()
        s = torch.empty((), dtype=dtype).element_size()
        # 4 slots x 128 channels of keys (bf16) and scores per row, the shared
        # positional bias, the per-row indices, and 128 int8 + one fp32 out.
        touched = rows * 4 * 128 * (2 + s) + 4 * 128 * 4 + rows * (8 * 3 + 4 * 2) + rows * 132
        ref = reference(**inputs)
        mine = dict(inputs, buf=inputs["buf"].clone())
        op(**mine)
        diff = (mine["buf"] != ref).sum().item()
        mismatch += diff != 0

        def fn(kw=inputs):
            op(**kw)

        cold = sorted(do_bench(fn, warmup=25, rep=100, return_mode="median") * 1e3 for _ in range(3))[1]
        wt = sorted(warm(fn) for _ in range(5))[2]
        src = torch.empty(max(touched // 4, 1), dtype=torch.bfloat16, device="cuda")
        dst = torch.empty_like(src)
        cp = do_bench(lambda: dst.copy_(src), warmup=25, rep=100, return_mode="median") * 1e3
        k = kernels_per_call(fn)
        tag = ("core " if i < len(bm.SHAPES) else "more ") + str(tuple(shape))
        print(f"{str(dtype).split('.')[-1]:8s} {tag[:58]:58s} {rows:5d} {cold:7.1f} {wt:7.1f} {cp:7.1f} {cold / cp:5.2f} {k}  "
              f"{'same' if diff == 0 else f'{diff} bytes differ'}", flush=True)
print(f"cases whose cache bytes differ from the reference: {mismatch}")
