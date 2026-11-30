"""Where the ~72 us back-to-back cost of kpool_assemble_softmax_rotate_write_cache
goes on the host: the whole wrapper against its pieces, smallest benchmark
shape, CPU time per call (perf_counter around many calls, GPU kept busy
enough not to stall)."""

import importlib
import os
import sys
import time

import torch

W = open("/tmp/fgs-m738.path").read().strip()
sys.path[:0] = [W, os.path.join(W, "src")]
m = importlib.import_module("flaggems_sglang.ops.kpool_assemble_softmax_rotate_write_cache")
bm = importlib.import_module("benchmark.test_kpool_assemble_softmax_rotate_write_cache")
(kw,) = next(iter(bm._input_fn(bm.SHAPES[0], torch.bfloat16, "cuda")))


def per_call(fn, n=2000):
    for _ in range(50):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    return (t1 - t0) / n * 1e6


buf_i8, buf_f32 = kw["buf"].view(torch.int8), kw["buf"].view(torch.float32)
wm = torch.empty((1,), dtype=torch.bool, device="cuda")
args = (buf_i8, buf_f32, kw["chunk_k"], kw["chunk_score"], kw["tail_k"], kw["tail_score"], kw["req_pool_idx"],
        kw["n_from_tail"], kw["chunk_src_start"], kw["tail_logical_base"], kw["ape"], kw["loc"], wm,
        kw["chunk_k"].stride(0), kw["tail_k"].stride(0), kw["tail_k"].stride(1), kw["ape"].stride(0))
consts = dict(BUF_NUMEL_PER_PAGE=kw["buf"].shape[1], POOL_SIZE=4, TAIL_SIZE=kw["tail_k"].shape[1], HEAD_DIM=128,
              S_OFFSET_NBYTES_IN_PAGE=16 * 128, ROUND_SCALE=True, HAS_WRITE_MASK=False, BLOCK_D=128, SLOTS_PER_PAGE=16)
n = kw["req_pool_idx"].shape[0]
kernel = m._kpool_assemble_softmax_rotate_write_cache_kernel

print(f"whole wrapper                         {per_call(lambda: m.kpool_assemble_softmax_rotate_write_cache(**kw)):7.1f} us")
print(f"call-log check only                   {per_call(lambda: m._log_kpool_wrapper_call('x', **kw)):7.1f} us")
print(f"torch.empty((1,), bool)               {per_call(lambda: torch.empty((1,), dtype=torch.bool, device='cuda')):7.1f} us")
print(f"4 x .contiguous() + 2 x view          {per_call(lambda: (kw['chunk_k'].contiguous(), kw['chunk_score'].contiguous(), kw['ape'].contiguous(), kw['loc'].contiguous(), kw['buf'].view(torch.int8), kw['buf'].view(torch.float32))):7.1f} us")
print(f"kernel[grid](...) launch alone        {per_call(lambda: kernel[(n,)](*args, **consts)):7.1f} us")
