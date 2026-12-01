# FlagGems-sglang 算子测试说明（AMD Instinct MI355X，20261201_card3_numa0）

测试结果见 [MI355_report.md](MI355_report.md)。方法沿用 W7900D 的测试（[W7900D_testing.md](W7900D_testing.md)），本文只写和它不同的地方，以及这台机器上遇到的情况。原始数据、诊断输出和脚本都保存在 MI355X 机器的工作目录里，不在本仓库：测试数据在 `formal/` 下（下文不带前缀的相对路径以它为准），诊断输出在 `diag/`，脚本在 `scripts/`。

## 测试方法

- **被测代码**：flagos-ai/FlagGems-sglang @ `738aced`（2026-11-30 合入 #430 后的 master），检出目录没有任何修改（`git status` 干净）。232 个算子同时有单测和 benchmark。
- **算子解析**：gfx950 不在 `_amd/__init__.py` 的 `ARCH_MAP` 里（只有 gfx1100 → rdna3、gfx1201 → rdna4），所以本机没有架构层，日志里有 `Unsupported GPU arch gfx950 specialization`。220 个算子解析到通用实现 `flaggems_sglang.ops`，11 个解析到 AMD 厂商层 `runtime/backend/_amd/ops`（`assign_draft_cache_locs_contiguous`、`dsv3_router_gemm`、`fused_qk_complex_rope`、`gemma4_fused_routing`、`gemma_dual_rmsnorm_residual_scalar`、`gemma_rmsnorm_residual_scalar`、`kda_gate_chunk_cumsum`、`silu_and_mul_masked_post_quant`、`step_a_q`、`store_cache_4d`、`wide_row_softmax`），`act_and_mul` 没有注册（`op_resolution.txt`）。
- **单卡、顺序**：所有阶段都在同一张卡上，一个算子一个 pytest 进程，依次执行，每个进程时限 1800 秒（`scripts/formal_perf.sh`、`scripts/run_formal.sh`）。
- **正确性**：`tests/test_<算子>.py`，与仓库自带的 PyTorch 参考实现对比。
- **性能**：`benchmark/test_<算子>.py --level comprehensive`，225 个算子、1803 个形状有结果。
  - kernel 模式：`--mode kernel --warmup 1000 --iter 100`（`triton.testing.do_bench`，每次测量前清缓存，取中位数），跑两遍；两遍不一致的点所在的算子再跑第 3 遍，替换规则与 W7900D 相同，见「稳定性说明」。
  - operator 模式：`--mode operator`，连续调用的墙钟时间，只跑一遍。参考实现最大延迟 ≥ 5 ms 的 33 个算子用 `--warmup 5 --iter 20`，其余用 `--warmup 100 --iter 1000`（分组依据是本机的探索性测试，见下方「operator 模式参数」）。
- **加速比** = 参考实现延迟 / 算子延迟，每个算子取所有形状的几何平均。† 表示参考实现带 Python 循环或主机同步，加速比被放大，判定方法见「† 的判定」。
- **§：harness 补丁**：有 46 个算子的 benchmark 在原版 harness 上跑不起来，用一个只多两行的工作树单独测，见「benchmark harness 的 dict 输入问题」。
- **计时下限**（`calib_timer.json`，本机实测）：kernel 模式下单元素 Triton kernel 6.36 µs、PyTorch 单元素加法 6.34 µs（W7900D 约 10 µs）；operator 模式下单次调用的墙钟下限是 Triton 7.47 µs、PyTorch 3.89 µs（W7900D 为 7.33 µs 和 3.45 µs）。HIP event 的刻度约 0.04 µs。
- **环境变量**：`HIP_VISIBLE_DEVICES` 选卡，并清除 `CUDA_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES`；所有阶段共用一个 Triton 缓存（`TRITON_CACHE_DIR`）。
- **绑核**：每个 pytest 进程用 `numactl --cpunodebind=<节点> --membind=<节点>` 绑到 GPU 所在的 NUMA 节点，节点由 torch 报告的 PCI 地址查 `/sys/bus/pci/devices/<地址>/numa_node` 得到。正确性测试也绑了（W7900D 没绑），不影响数值结果。

### 选卡：HIP 编号和 rocm-smi 编号不同

本机容器里 HIP / torch 的设备编号和宿主机 rocm-smi 的编号不一致（按 PCI 地址核对）：

| HIP / torch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| PCI 地址 | 75:00.0 | 05:00.0 | 65:00.0 | 15:00.0 | f5:00.0 | 85:00.0 | e5:00.0 | 95:00.0 |
| rocm-smi | card3 | card0 | card2 | card1 | card7 | card4 | card6 | card5 |

本次用 `HIP_VISIBLE_DEVICES=0`，即 PCI `0000:75:00.0`、rocm-smi card3、KFD `gpu_id` 17010，所在 NUMA 节点 0（CPU 0–63、128–191，`numactl --show` 记录在各阶段的 `pinning_gpu0.txt`）。

调度脚本最初按 rocm-smi 的 card0 判断空闲，kernel 第 1、2 遍和 operator 模式开始前检查的其实是另一张卡。事后按监控数据核对：card3 在 05:08:34 被上一个用户释放，05:09:11 kernel 第 1 遍开始时是空闲的。从 kernel 第 3 遍起，脚本改为按 PCI 地址找到对应的 rocm-smi 卡再判断。

### 共享机器：其他用户的进程

这台机器是多人共用的（测试期间 53 个登录会话，宿主机负载约 25）。为了确认测试卡上没有别人的进程，记录了三类监控（都在 `formal/` 下）：

- `gpu_monitor.csv`：rocm-smi 每秒一次的频率、功耗、温度、使用率、显存占用（全部 8 张卡）。
- `pid_monitor.log`：06:11 起每 2 秒记录每个 KFD 进程用哪张卡（`rocm-smi --showpidgpus`）。
- `foreign_check.log`：07:08 起每 2 秒把 card3 上的进程和测试容器里的进程（`docker top`）比对，不属于容器的记为 `FOREIGN`。

核对结果：

| 阶段 | 依据 | card3 上的其他用户进程 |
|---|---|---|
| kernel 第 1、2 遍 | 显存占用 + 进程记录（06:11 起） | 显存占用超过 5% 的采样都对应本测试正在跑的算子（`fused_moe`、`apply_token_bitmask` 等分配大张量的算子）；06:30、07:03、07:06 各有一两个采样同时出现两个进程，都在单个算子运行期间或两个算子交替处，进程号相邻，判断为测试进程自身（交替处是上一个进程退出后 KFD 还没注销）。当时还没有和容器进程比对，无法完全确认 |
| operator 模式 | 07:08 起逐进程比对 | 没有 |
| kernel 第 3 遍 | 逐进程比对 | 两次：08:14:07–08:14:32、08:17:08–08:17:32，都是 root 用户运行的 `pytest tests/runtime tests/eval`。与这两段时间重叠的 5 个算子（`awq_gemm`、`dequantize_k_cache_fast`、`quantize_k_cache_fast`、`quantize_k_cache_fast_separate`、`reshape_and_cache_flash`，都在 § 工作树里）在 08:21–08:22 重跑，重跑期间没有其他进程，结果用重跑的；受影响的原日志移到 `kernel3_fix/logs_contaminated/` |
| 正确性 | 逐进程比对 | 一次：08:25:18–08:25:23，root 用户的 `pytest tests/eval tests/runtime tests/qgemm`，与 `causal_conv1d_update`、`causal_conv3d_cat_pad`、`chain_speculative_sampling`、`chunk_cumsum` 4 个算子重叠。正确性只比较数值，不受影响，没有重跑；这 4 个算子报告中的耗时可能偏长 |

### operator 模式参数

```
operator mode: warmup/iter are call counts; groups by reference max latency (exploratory run on this machine)
slow (ref max >= 5 ms): --warmup 5 --iter 20: apply_token_bitmask chain_speculative_sampling chunk_gated_delta_rule_fwd chunk_kda_scaled_dot_kkt chunk_state_varlen compute_position context_attention create_chunked_prefix_cache_kv_indices create_flashinfer_kv_indices decode_attention decode_grouped_attention ep_scatter extend_attention fixup_zero_kv fused_moe fused_moe_gemm fused_recurrent_gated_delta_rule fused_recurrent_gated_delta_rule_packed_decode fused_recurrent_kda linear_decode_forward moe_align_block_size pad_draft_extend_query ple_short_conv_ qsa_compress_norm_mrope_store_groups qwen4_qsa_topk recompute_w_u step_a_q step_a_v step_b_q step_b_v unpad_draft_extend_output w8a8_block_fp8_matmul w8a8_block_int8_matmul
fast: --warmup 100 --iter 1000: all other ops
```

分组依据是正式测试之前在本机做的一次探索性测试（多卡并行，其中部分算子落在了一张被别人占用的卡上），只用来决定调用次数，不影响正式数据。

### benchmark harness 的 dict 输入问题（§）

有 46 个算子的 benchmark 在原版 harness 上全部报 `TypeError: reference() missing N required positional arguments`。原因是这些 benchmark 的 `_input_fn` 直接 `yield dict(...)`，而 `benchmark/performance_utils.py` 的 `unpack_to_args_kwargs` 会遍历输入，遍历 dict 得到的是键名（字符串），全部被丢掉，参考实现和算子都拿不到参数。这和硬件无关，任何平台都会遇到。

这 46 个算子用另一个工作树 `FlagGems-sglang-harnessfix/` 测，它与 `738aced` 唯一的差别是：

```diff
         args = []
         kwargs = {}
+        if isinstance(input_tuple, dict):  # LOCAL PATCH: bare-dict inputs
+            input_tuple = (input_tuple,)
         for item in input_tuple:
```

被测的算子代码和参考实现都没有改。报告中这些算子标 §。干净检出里这 46 个算子的失败日志也保留着（`kernel1/logs/` 等）。

46 个算子：`absorbed_bmm_concat_cast_q_fp8` `act_quant` `apply_rotary_emb` `assign_extend_cache_locs_uniform` `awq_gemm` `bias_gelu_tanh` `cat_pad_channels_last_3d` `dequantize_k_cache_fast` `dequantize_k_cache_paged` `dsv3_router_gemm` `fp8_per_token_to_per_tensor_quant` `fp8_quantize` `fused_norm_rope_inplace` `fused_qk_complex_rope` `fused_recurrent_kda` `gather_dequant_requant_fp8_paged` `gemma4_fused_routing` `grouped_gemma_rmsnorm` `mla_kv_pack_quantize_fp8` `murmur_hash32` `mxfp8_block_scaled_matmul` `per_tensor_absmax_fp8` `per_tensor_quant_fp8` `per_tensor_quant_mla_fp8` `per_token_group_quant_8bit_v2` `per_token_group_quant_fp8_moe_mn_major` `per_token_group_quant_mla_masked_fp8` `per_token_quant_int8_sum` `quantize_fp4_indexer` `quantize_k_cache_fast` `quantize_k_cache_fast_separate` `reshape_and_cache_flash` `set_mla_kv_buffer_fp8_quant` `silu_and_mul_masked_post_per_tensor_quant` `silu_mul_dynamic_tensorwise_quant` `silu_mul_static_tensorwise_quant` `store_sf_interleaved` `swiglu_oai_mxfp8_quant` `timestep_embedding` `to_mxfp8` `top_k_renorm` `triton_scaled_mm` `triton_sparse_mla_fwd` `w8a8_block_fp8_matmul` `wan_rmsnorm_silu` `zimage_qk_rmsnorm`

### 没有性能数据的 7 个算子

| 算子 | 原因 |
|---|---|
| `act_and_mul` | 库里没有这个算子（`flaggems_sglang` 没有 `act_and_mul`），单测 9 个用例全部跳过 |
| `fill_padded_rows`、`fused_gate_sigmoid_mul_add`、`pad_sequence_with_mask` | 部分形状 `OutOfResources: threads, Required: 2048, Hardware limit: 1024`，与正确性失败同因（见下文），pytest 在第一个失败处中止 |
| `awq_dequantize`、`quant_store_kv_mxfp8` | benchmark 自身的问题：`ValueError: too many values to unpack (expected 2)`（加了 § 补丁后仍然失败） |
| `silu_and_mul_masked_post_quant` | benchmark 自身的问题：`RuntimeError: shape '[256, 0, 128]' is invalid for input of size 8192` |

### † 的判定

W7900D 的 † 是读参考实现的源码判断的。本次有 232 个算子，改为实测：每个 benchmark 形状把参考实现预热一次，再在 `torch.profiler` 下跑一次，统计 GPU kernel 数和主机同步次数（`hipMemcpy*`、`hip*Synchronize` 的调用次数，基线是 profiler 自己的 2 次）。满足任一条件标 †：

- 主机同步：最大同步次数 ≥ 5，即至少有 3 次额外的 `.item()` / `.tolist()` 一类的同步；
- Python 循环：kernel 数随形状明显增长，最多 / 最少 ≥ 2.5 且最多 ≥ 30。

结果 57 个算子标 †，W7900D 的 21 个全部在内。各算子的数据见 [MI355_report.md](MI355_report.md)「附录：† 的判定数据」（脚本 `scripts/refprof_plugin.py`，原始数据 `diag/refprof*/`、`diag/refprof_summary.csv`）。这项测量不计时，在另一张空闲卡（HIP 5，rocm-smi card4）上进行。

## 运行情况

| 项目 | 版本 / 配置 |
|---|---|
| 被测仓库 | flagos-ai/FlagGems-sglang @ 738aced |
| GPU | AMD Instinct MI355X（HIP 0 / rocm-smi card3，PCI 0000:75:00.0，288 GB，gfx950，功耗上限 1400 W） |
| 驱动 | amdgpu 6.16.13 |
| ROCm | 7.2.3（HIP 7.2.53211） |
| PyTorch | 2.10.0+rocm7.2.3.git1a270074 |
| Triton | 3.6.0+rocm7.2.3.git4ed88892 |
| Python | 3.12.3 |
| pytest | 9.0.3 |
| 容器 | Docker 容器，镜像 `rocm/pytorch:rocm7.2.3_ubuntu24.04_py3.12_pytorch_release_2.10.0`（与 W7900D 相同），PyTorch / Triton 为镜像自带的 ROCm 版 wheel（`/opt/venv`） |
| fp32 矩阵乘 | 进程中 `torch.backends.cuda.matmul.allow_tf32` 默认为 False，性能测试框架导入时也会设为 False |
| CPU | AMD EPYC 9575F 64-Core Processor（2 路 × 64 核 × 2 线程，2 个 NUMA 节点） |
| 内存 | 3 TB |
| 系统 | 宿主机内核 5.15.0-70-generic；容器 Ubuntu 24.04.4 LTS |

- 容器里没有安装 sgl_kernel、aiter、flashinfer、vllm。
- 时间（2026-12-01，UTC）：

| 阶段 | 开始 | 结束 | 算子数 | 备注 |
|---|---|---|---:|---|
| kernel 第 1 遍 | 05:09 | 06:09 | 232 + 46 § | |
| kernel 第 2 遍 | 06:09 | 07:07 | 232 + 46 § | |
| operator 模式 | 07:07 | 07:50 | 232 + 46 § | |
| kernel 第 3 遍 | 07:51 | 08:20 | 75 + 25 § | 08:21–08:22 重跑 5 个 § 算子 |
| 正确性 | 08:24 | 08:41 | 232 | |

- 正确性阶段 232 个算子共用 1051 秒。性能阶段已经编译过的 Triton kernel 留在缓存里，所以这里的耗时比冷缓存时短（探索性测试里正确性共用 4124 秒，最慢的 `fused_moe_router_tensorcore` 280 秒）。
- 没有算子超时。kernel 模式里最慢的是 `chunk_gated_delta_rule_fwd`（每遍约 225 秒），operator 模式里也是它（763 秒）。
- 频率、功耗和温度（card3，`gpu_monitor.csv`）。「GPU 忙」指使用率 ≥ 50% 的采样；功耗为 rocm-smi 的 `Current Socket Graphics Package Power`，1 秒采样，最高值是瞬时峰值。

| 阶段 | 时间 (UTC) | GPU 忙时 sclk 中位数 | sclk 最高 | GPU 忙时功耗中位数 | 功耗最高 | 结温最高 | 显存温度最高 | 显存占用最高 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| kernel 第 1 遍 | 05:09–06:09 | 2396 MHz | 2405 MHz | 427 W | 1400 W | 58°C | 61°C | 36% |
| kernel 第 2 遍 | 06:09–07:07 | 2396 MHz | 2406 MHz | 412 W | 1400 W | 58°C | 60°C | 36% |
| operator | 07:07–07:50 | 2395 MHz | 2404 MHz | 338 W | 1369 W | 58°C | 61°C | 36% |
| kernel 第 3 遍 | 07:51–08:20 | 2396 MHz | 2406 MHz | 376 W | 1397 W | 58°C | 58°C | 5% |
| 正确性 | 08:24–08:41 | 2396 MHz | 2402 MHz | 666 W | 1176 W | 50°C | 56°C | 7% |

- kernel 第 3 遍的时间段里有两段约 25 秒有其他用户的进程在这张卡上（见上文），监控统计包含这两段。正确性阶段 GPU 忙的采样只有 126 / 577 个，忙时的统计样本少。

## 正确性：失败用例的原因

正式测试（单卡顺序）与此前的探索性测试结果完全相同：同样 7 个算子、12 个用例失败。下面是在本机诊断的结论，诊断在另外的空闲卡（HIP 6，rocm-smi card6）上进行，只看数值，不涉及计时。

### `fill_padded_rows`、`fused_gate_sigmoid_mul_add`、`pad_sequence_with_mask`：线程数超过上限

- 报错：`triton.runtime.errors.OutOfResources: out of resource: threads, Required: 2048, Hardware limit: 1024`。
- 三个通用实现都在部分尺寸区间写死了 `num_warps=32`：`fill_padded_rows` 的 `_CFG_SMALL`、`_CFG_WAVE`、`_CFG_BIG` 都是 32 个 warp；`fused_gate_sigmoid_mul_add` 在 `n >= 2048 or d > 4096` 时用 32；`pad_sequence_with_mask` 在 `16000000 <= b * max_len * hidden < 33554432` 时用 32。
- gfx950 的 wavefront 是 64 线程，32 个 warp 就是 2048 线程，超过每个 workgroup 1024 线程的上限，kernel 无法启动。wave32 的 GPU 上 32 个 warp 正好 1024 线程，所以在 NVIDIA 和 RDNA 上没有问题。

### `fused_moe_dispatch_index` 用例 8：Triton 在 wave64 下带返回值的原子操作出错

- 用例：4096 个 token × topk 8 = 32768 个元素，32 个专家，`m_max` 8192。元素数超过 `_RANK_SORT_MIN`（4096）时走 `_moe_dispatch_sort_kernel`，其余用例走 scan kernel，都通过。
- 现象：`masked_m` 正确，每个元素的专家号（`src2dst // m_max`）也正确，错在专家内的 rank：32768 个 `src2dst` 只有 14478 个不同的值（参考实现 32768 个）。
- 定位（`diag/diag_moe_dispatch.txt`）：`tl.sort`、`tl.histogram`、`tl.gather(tl.cumsum(...))` 在 BLOCK=128、num_warps 1/2/4/8 下单独测试都正确；整个算子只在 `num_warps=1` 时正确，2/4/8 都错（默认 `_SORT_WARPS=2`）。
- 用一个只做向量 `tl.atomic_add`、再把返回的旧值广播到整个 program 的探针验证（`diag/diag_atomic_ret.txt`）：向量长度 N 小于 num_warps × 64 时（向量要在多个 wave 之间复制），计数器的最终值正确，但各 program 拿到的旧值是错的（不是 0..P−1 的排列）。

| 向量长度 N | num_warps=1 | num_warps=2 | num_warps=4 |
|---:|---|---|---|
| 32 | 正确 | 旧值错误 | 旧值错误 |
| 64 | 正确 | 旧值错误 | 旧值错误 |
| 128 | 正确 | 正确 | 旧值错误 |

- 算子里 `tl.atomic_add(masked_m_ptr + e_range, hist, ...)` 的向量长度是 EPOW2=64，`num_warps=2` 在 wave64 下是 128 个线程，正好落在出错的区间；在 wave32 下是 64 个线程，没有复制，所以 W7900D 上这个用例通过。这是 Triton 3.6 AMD 后端在 wave64 下的问题，算子逻辑本身没有错。

### `ple_prefill_short_conv_`：原地更新的竞争

- 失败的是 `test_ple_prefill_conv_boundaries_state_and_determinism[lengths0-dtype1]`（lengths=[1]，fp32），属于偶发失败：整个测试文件连续跑 20 次失败 5 次。失败的断言是"重复调用 10 次，`conv_state` 必须和第一次逐位相同"，输出本身一致。
- `_ple_prefill_state_update_kernel` 原地改写 `conv_state`：同一个 program 读取 `state_len + source_position` 处的旧 state，写回 0..state_len 处，读和写之间没有同步。tile 分布在多个 wave 上时，一个 wave 可能已经写了某个位置，另一个 wave 才去读它。
- 验证（`diag/diag_ple_race.txt`）：直接调用该测试函数 100 次，只改 state 更新 kernel 的 `num_warps`：

| state 更新 kernel 的 num_warps | fp32 失败次数 | bf16 失败次数 |
|---|---:|---:|
| 8（默认） | 58–66 / 100 | 0 / 100 |
| 4 | 0 / 100 | 0 / 100 |
| 2 | 0 / 100 | 0 / 100 |
| 1 | 0 / 100 | 0 / 100 |

- 这是通用实现的竞争问题，wave64 下 8 个 warp 是 512 个线程，tile 被分到更多的 wave 上，问题暴露出来。

### `fused_dual_residual_rmsnorm` 用例 15、18：bf16 舍入边界

- 用例 15：512×8192，`mid` 有 1 / 4194304 个元素超出容差；用例 18：4096×8192，`out` 有 1 / 33554432 个元素超出容差。输入为 bf16，容差 atol = rtol = 1.5e-2。
- 用例 18 的第 (2758, 3844) 个元素（`diag/diag_dual_rmsnorm.txt`）：中间量 `rmsnorm(x)` 的 fp64 值为 −2.0546874，这个量级上 bf16 的间隔是 2⁻⁶ = 0.015625，相邻两个 bf16 值 −2.046875 和 −2.0625 的中点正好是 −2.0546875，真值离中点只有 1.1e-7。算子舍入到 −2.0625，参考实现舍入到 −2.046875，相差 1 个 ulp；加上 residual 1.8359 后 `mid` 分别为 −0.2266 和 −0.2109，再经过第二次 rmsnorm，`out` 相差 0.0215，超过容差。
- 以 fp64 为真值，两边的最大误差相同（用例 18：`out` 6.20e-2、`mid` 6.22e-2）。这是舍入边界上的个例，不是算子的错误。

### `chain_speculative_sampling` 用例 8：参考实现本身不确定

- 用例 8：B=4096，候选长度 4，词表 32000，fp32。只有 `predicts` 不一致（6 / 16384），`accept_index`、`accept_token_num` 完全一致。
- 参考实现自己连续跑两次，结果就不相同（`diag/diag_chain_spec.txt`）；它用 `torch.cumsum` 做最后一步采样。
- 6 个不一致的位置，采样阈值离 CDF 边界只有总概率质量的 9.6e-9 到 8.8e-8，小于 fp32 的相对精度。用 fp64 重新计算，4 个与算子一致、2 个与参考实现一致。W7900D 上是同样的情况。

| 行 | 算子 token | 参考实现 token | fp64 token | 与 CDF 边界的距离（占总概率质量） |
|---:|---:|---:|---|---:|
| 659 | 21019 | 21018 | 21019（同算子） | 1.25e-8 |
| 1335 | 29961 | 29962 | 29961（同算子） | 4.63e-8 |
| 2394 | 25978 | 25977 | 25977（同参考实现） | 2.16e-8 |
| 2396 | 24146 | 24140 | 24140（同参考实现） | 8.81e-8 |
| 2767 | 4488 | 4489 | 4488（同算子） | 9.62e-9 |
| 3260 | 23242 | 23244 | 23242（同算子） | 1.71e-8 |

## 性能数据的解读

- 基线是仓库自带的 PyTorch 参考实现（ROCm 版 PyTorch），不是 SGLang 线上使用的 kernel（本机没有安装 sgl_kernel / aiter）。
- 标 † 的 57 个算子，参考实现带 Python 循环或主机同步，加速比被放大（例如 `fused_recurrent_gated_delta_rule` 几何平均 1737 倍、单个形状最高 7413 倍，`w8a8_block_int8_matmul` 几何平均 315 倍），不代表相对生产实现的收益。概要里的几何平均只统计其余 168 个算子。
- 计时下限：本机 kernel 模式下限约 6.3 µs。1803 个点中，算子延迟小于 7 µs 的有 1038 个，参考实现小于 7 µs 的有 50 个；这些点的加速比主要反映两边的启动和计时开销。
- 本机 HBM 带宽高（官方 8 TB/s），很多访存型算子在 benchmark 的形状下只要几 µs，所以落在计时下限附近的点比 W7900D 多得多，加速比被压向 1。
- kernel 模式每次测量前清缓存，operator 模式连续调用、缓存是热的。MI355X 的末级缓存有 256 MB，而 `do_bench` 清缓存用的是 256 MB 的缓冲区，kernel 模式的"冷数据"可能没有完全清掉。同一形状 kernel 模式的 GPU 时间比 operator 模式的墙钟时间还长的点有 371 / 1803 个。
- operator 模式下加速比小于 1 的点有 127 个，其中 121 个在 kernel 模式下比参考实现快，端到端变慢来自 Python 封装和 Triton 启动的 CPU 开销（单次 Triton 调用的墙钟下限 7.47 µs，PyTorch 单元素加法 3.89 µs）。其中 `kpool_assemble_softmax_rotate_write_cache` 一个算子占 44 个。
- operator 模式只跑了一遍，几十 µs 量级、以 CPU 开销为主的点可能有较大的单次偏差；本机宿主机负载较高（见上文），这一点比 W7900D 更明显。
- 仓库的通用实现兼顾多个厂商平台的竞赛评分，本机上的数字不等同于竞赛成绩。

## 稳定性说明

判定规则与 W7900D 相同：只看第 1 遍延迟 ≥ 10 µs 的点，第 1、2 遍的算子延迟或参考实现延迟相差超过 5%、且超过 2.048 µs 的，记为不稳定。替换规则也相同：看第 3 遍的不稳定项更接近哪一遍，保留接近的一遍，另一遍整条换成第 3 遍；第 3 遍离两遍的距离都比两遍之间的距离大，就不替换。

第 1、2 遍共有 279 个不稳定的点，分布在 100 个算子上：参考实现延迟不稳定 257 个，算子延迟不稳定 8 个，两者都不稳定 14 个（W7900D 共 20 个点、6 个算子）。

结果：269 个点做了替换（替换第 1 遍 148 个、第 2 遍 121 个），其中 42 个替换后两遍仍相差超过 5%；10 个点的第 3 遍与两遍都不接近，没有替换。这 52 个点列在 [MI355_report.md](MI355_report.md)「附录：替换后仍不稳定的点」，全部 279 个点的三遍数据在 `report/replacements.csv`。

替换后两遍的相对差异（|第 1 遍 − 第 2 遍| / 两遍均值），按第 1 遍的延迟分档，每格依次为点数 / 中位数 / P90 / 最大：

| 延迟档 | 算子延迟 | 参考实现延迟 |
|---|---:|---:|
| <10 µs | 1249 / 0.6% / 2.1% / 30.5% | 100 / 0.6% / 1.9% / 15.4% |
| 10–50 µs | 388 / 0.9% / 4.6% / 15.5% | 788 / 1.0% / 4.1% / 19.0% |
| 50–500 µs | 147 / 0.4% / 1.8% / 7.7% | 694 / 0.7% / 4.0% / 18.0% |
| ≥0.5 ms | 19 / 0.2% / 3.0% / 4.4% | 221 / 0.7% / 4.6% / 13.2% |

替换前，两遍几何平均加速比相差超过 10% 的算子有 6 个：`build_trtllm_mha_page_table`（21.58 / 18.30）、`quantize_fp4_indexer`（39.66 / 35.58）、`silu_and_mul_masked_post_per_tensor_quant`（42.33 / 36.03）、`state_passing`（8.27 / 7.39）、`step_a_v`（760.09 / 660.75）、`step_b_v`（1199.08 / 1446.95）。

替换后：没有。

作为对照，跑了第 3 遍的算子里前两遍一致的点（≥ 10 µs），第 3 遍相对前两遍均值的偏差：算子延迟 191 个点，中位偏差 0.6%，3 个点与两遍都相差超过 5%（+9% 到 +11%）；参考实现延迟 441 个点，中位偏差 1.3%，84 个点与两遍都相差超过 5%（−22% 到 +40%）。这些点仍使用前两遍的数据。

补充说明：

- 不稳定的点绝大多数在参考实现上（279 个中 271 个涉及参考实现延迟），其中 116 个属于 † 算子。参考实现多是一串小 kernel 或带 Python 循环，耗时取决于 CPU 发射 kernel 的速度。
- 对照组里参考实现延迟有约 19% 的点在第 3 遍与前两遍都相差超过 5%，说明参考实现的耗时在不同进程之间本身就有波动。本机是多人共用的服务器，测试期间宿主机负载约 25，测试进程虽然绑在 NUMA 节点 0 上，但同一节点上也有其他用户的进程。算子延迟受影响小得多（对照组 191 个点中只有 3 个）。
- 因此本机参考实现延迟的精度不如 W7900D，加速比的个位数百分比差异不宜解读。
