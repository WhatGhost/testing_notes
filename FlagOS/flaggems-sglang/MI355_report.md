# FlagGems-sglang 算子测试结果（AMD Instinct MI355X，20261201_card3_numa0）

测试方法、运行情况、失败原因、数据解读和稳定性说明见 [MI355_testing.md](MI355_testing.md)。

## 测试环境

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
| 容器 | Docker 容器，镜像 `rocm/pytorch:rocm7.2.3_ubuntu24.04_py3.12_pytorch_release_2.10.0`，PyTorch / Triton 为 ROCm 版 wheel（`/opt/venv`） |
| fp32 矩阵乘 | 进程中 `torch.backends.cuda.matmul.allow_tf32` 默认为 False，性能测试框架导入时也会设为 False |
| CPU | AMD EPYC 9575F 64-Core Processor（2 路 × 64 核 × 2 线程，2 个 NUMA 节点） |
| 系统 | 宿主机内核 5.15.0-70-generic；容器 Ubuntu 24.04.4 LTS |

### GPU 硬件参数

官方规格出自 [AMD 官网的 MI355X 规格页](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html)，算力为不含结构化稀疏的稠密峰值。「本机」一列是驱动报告的值（KFD 拓扑、rocm-smi、rocminfo）、本机实测，以及测试期间的监控数据。

| 项目 | 官方规格 | 本机 |
|---|---|---|
| 架构 | CDNA 4 | gfx950（`gfx950:sramecc+:xnack-`），8 个 XCD |
| 计算单元 | 256 CU（16384 个流处理器，1024 个矩阵核心） | 256 CU |
| wavefront、LDS | - | wave64，每个 workgroup 的 LDS 为 160 KiB，每个 workgroup 最多 1024 线程 |
| 频率 | 峰值 2400 MHz | sclk 范围 500–2400 MHz；性能测试中 GPU 忙时 sclk 中位数约 2396 MHz |
| 显存 | 288 GB HBM3E | 288 GB（torch 报告 287 GiB） |
| 峰值显存带宽 | 8 TB/s | 设备内拷贝（`torch` copy_，1–4 GB）实测约 4.6 TB/s（读 + 写），未做专门的带宽测试 |
| 缓存 | 末级缓存（Infinity Cache）256 MB | L2 每个 XCD 4 MB |
| FP32 向量 / 矩阵 | 157.3 TFLOPS / 157.3 TFLOPS | - |
| FP16 / BF16 矩阵 | 2.5 PFLOPS | - |
| FP8（OCP E4M3 / E5M2）、MXFP8 矩阵 | 5 PFLOPS | - |
| MXFP6 / MXFP4 矩阵 | 10.1 PFLOPS | - |
| INT8 矩阵 | 5 POPS | - |
| FP64 向量 / 矩阵 | 78.6 TFLOPS | - |
| 功耗 | TBP 1400 W | 驱动功耗上限 1400 W；性能测试中 GPU 忙时功耗中位数 338–427 W |

- 型号依据：PCI 设备号 `1002:75a3`，rocm-smi 的 Card Series 为 "AMD Instinct MI355X"，VBIOS 113-M355-01-1K1-010C。

## 概要

- 正确性：232 个算子、2002 个用例，通过 1979 个、失败 12 个、跳过 11 个、错误 0 个。未全部通过的算子 7 个：`chain_speculative_sampling`、`fill_padded_rows`、`fused_dual_residual_rmsnorm`、`fused_gate_sigmoid_mul_add`、`fused_moe_dispatch_index`、`pad_sequence_with_mask`、`ple_prefill_short_conv_`。其中 5 个是 gfx950 上真实的问题（3 个线程数超限、1 个 Triton 原子操作返回值错误、1 个原地更新的竞争），2 个是数值边界或参考实现本身不确定，见 MI355_testing.md。
- 性能：225 个算子、1803 个形状（其中 46 个算子用了 harness 补丁，标 §）。参考实现不带 Python 循环或主机同步的 168 个算子，kernel 模式加速比的几何平均为 5.48×，operator 模式为 3.79×。
- 加速比小于 1 的测量点：kernel 模式 8 / 1803，operator 模式 127 / 1803。
- 7 个算子没有性能数据：`act_and_mul`（库里没有这个算子）、`fill_padded_rows`、`fused_gate_sigmoid_mul_add`、`pad_sequence_with_mask`（线程数超限）、`awq_dequantize`、`quant_store_kv_mxfp8`、`silu_and_mul_masked_post_quant`（benchmark 自身的错误）。

## 正确性

共 232 个算子、2002 个用例：通过 1979，失败 12，跳过 11，错误 0。有问题的算子排在表格最前面。`act_and_mul` 的 9 个用例因为库里没有这个算子而全部跳过；`chunk_gated_delta_rule_fwd` 有 2 个用例被单测自身跳过。

| 算子 | 用例 | 通过 | 失败 | 跳过 | 错误 | 状态 | 耗时 | 首条原因 |
|---|---:|---:|---:|---:|---:|---|---:|---|
| `chain_speculative_sampling` | 9 | 8 | 1 | 0 | 0 | 有失败 | 4s | AssertionError: predicts mismatch |
| `fill_padded_rows` | 9 | 4 | 5 | 0 | 0 | 有失败 | 3s | triton.runtime.errors.OutOfResources: out of resource: threads, Required: 2048, Hardware l |
| `fused_dual_residual_rmsnorm` | 19 | 17 | 2 | 0 | 0 | 有失败 | 3s | AssertionError: Tensor-likes are not close! |
| `fused_gate_sigmoid_mul_add` | 4 | 3 | 1 | 0 | 0 | 有失败 | 3s | triton.runtime.errors.OutOfResources: out of resource: threads, Required: 2048, Hardware l |
| `fused_moe_dispatch_index` | 9 | 8 | 1 | 0 | 0 | 有失败 | 3s | AssertionError: Tensor-likes are not equal! |
| `pad_sequence_with_mask` | 8 | 7 | 1 | 0 | 0 | 有失败 | 3s | triton.runtime.errors.OutOfResources: out of resource: threads, Required: 2048, Hardware l |
| `ple_prefill_short_conv_` | 6 | 5 | 1 | 0 | 0 | 有失败 | 3s | AssertionError: assert False |
| `absorbed_bmm_concat_cast_q_fp8` | 7 | 7 | 0 | 0 | 0 | ok | 4s |  |
| `act_and_mul` | 9 | 0 | 0 | 9 | 0 | ok | 2s |  |
| `act_quant` | 8 | 8 | 0 | 0 | 0 | ok | 3s |  |
| `add3` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `add_constant` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `apply_rotary_emb` | 11 | 11 | 0 | 0 | 0 | ok | 3s |  |
| `apply_token_bitmask` | 8 | 8 | 0 | 0 | 0 | ok | 4s |  |
| `assign_draft_cache_locs_contiguous` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `assign_extend_cache_locs_uniform` | 9 | 9 | 0 | 0 | 0 | ok | 2s |  |
| `awq_dequantize` | 8 | 8 | 0 | 0 | 0 | ok | 4s |  |
| `awq_gemm` | 11 | 11 | 0 | 0 | 0 | ok | 4s |  |
| `bias_gelu_tanh` | 10 | 10 | 0 | 0 | 0 | ok | 3s |  |
| `bmm_chunk` | 5 | 5 | 0 | 0 | 0 | ok | 5s |  |
| `build_trtllm_mha_page_table` | 8 | 8 | 0 | 0 | 0 | ok | 3s |  |
| `cat_pad_channels_last_3d` | 8 | 8 | 0 | 0 | 0 | ok | 3s |  |
| `causal_conv1d_fn` | 3 | 3 | 0 | 0 | 0 | ok | 3s |  |
| `causal_conv1d_update` | 5 | 5 | 0 | 0 | 0 | ok | 3s |  |
| `causal_conv3d_cat_pad` | 6 | 6 | 0 | 0 | 0 | ok | 3s |  |
| `chunk_cumsum` | 5 | 5 | 0 | 0 | 0 | ok | 3s |  |
| `chunk_gated_delta_rule_fwd` | 6 | 4 | 0 | 2 | 0 | ok | 4s |  |
| `chunk_kda_scaled_dot_kkt` | 7 | 7 | 0 | 0 | 0 | ok | 5s |  |
| `chunk_local_cumsum_scalar` | 3 | 3 | 0 | 0 | 0 | ok | 3s |  |
| `chunk_local_cumsum_vector` | 5 | 5 | 0 | 0 | 0 | ok | 3s |  |
| `chunk_scaled_dot_kkt` | 5 | 5 | 0 | 0 | 0 | ok | 5s |  |
| `chunk_state` | 5 | 5 | 0 | 0 | 0 | ok | 5s |  |
| `chunk_state_varlen` | 5 | 5 | 0 | 0 | 0 | ok | 4s |  |
| `chunked_embedding_lora_a` | 5 | 5 | 0 | 0 | 0 | ok | 3s |  |
| `chunked_sgmv_expand` | 5 | 5 | 0 | 0 | 0 | ok | 4s |  |
| `chunked_sgmv_shrink` | 5 | 5 | 0 | 0 | 0 | ok | 4s |  |
| `clamp_position` | 10 | 10 | 0 | 0 | 0 | ok | 3s |  |
| `compute_position` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `compute_src2dst` | 9 | 9 | 0 | 0 | 0 | ok | 3s |  |
| `concat_and_cast_mha_k` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `concat_mla_absorb_q` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `concat_mla_k` | 9 | 9 | 0 | 0 | 0 | ok | 3s |  |
| `context_attention` | 11 | 11 | 0 | 0 | 0 | ok | 5s |  |
| `conv_window_scatter_with_mask` | 3 | 3 | 0 | 0 | 0 | ok | 4s |  |
| `create_chunked_prefix_cache_kv_indices` | 4 | 4 | 0 | 0 | 0 | ok | 2s |  |
| `create_flashinfer_kv_indices` | 8 | 8 | 0 | 0 | 0 | ok | 3s |  |
| `create_flashmla_kv_indices` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `dcp_lse_combine` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `decode_attention` | 9 | 9 | 0 | 0 | 0 | ok | 6s |  |
| `decode_grouped_attention` | 9 | 9 | 0 | 0 | 0 | ok | 5s |  |
| `deepep_permute` | 9 | 9 | 0 | 0 | 0 | ok | 3s |  |
| `deepep_post_reorder` | 9 | 9 | 0 | 0 | 0 | ok | 9s |  |
| `dequantize_k_cache_fast` | 7 | 7 | 0 | 0 | 0 | ok | 3s |  |
| `dequantize_k_cache_paged` | 7 | 7 | 0 | 0 | 0 | ok | 3s |  |
| `draft_topk1` | 8 | 8 | 0 | 0 | 0 | ok | 3s |  |
| `dsv3_fused_a_gemm` | 9 | 9 | 0 | 0 | 0 | ok | 3s |  |
| `dsv3_router_gemm` | 14 | 14 | 0 | 0 | 0 | ok | 4s |  |
| `embedding_lora_a` | 5 | 5 | 0 | 0 | 0 | ok | 3s |  |
| `ep_gather` | 8 | 8 | 0 | 0 | 0 | ok | 3s |  |
| `ep_scatter` | 6 | 6 | 0 | 0 | 0 | ok | 6s |  |
| `ernie45_rope_fused` | 7 | 7 | 0 | 0 | 0 | ok | 3s |  |
| `extend_attention` | 7 | 7 | 0 | 0 | 0 | ok | 5s |  |
| `fill_accept_out_cache_loc` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `fill_bonus_tokens` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `fixup_zero_kv` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `fla_layernorm_gated` | 8 | 8 | 0 | 0 | 0 | ok | 3s |  |
| `fp8_per_token_to_per_tensor_quant` | 5 | 5 | 0 | 0 | 0 | ok | 3s |  |
| `fp8_quantize` | 21 | 21 | 0 | 0 | 0 | ok | 3s |  |
| `fused_append_shared_experts` | 9 | 9 | 0 | 0 | 0 | ok | 3s |  |
| `fused_eh_norm` | 19 | 19 | 0 | 0 | 0 | ok | 3s |  |
| `fused_gdn_gating` | 8 | 8 | 0 | 0 | 0 | ok | 3s |  |
| `fused_moe` | 4 | 4 | 0 | 0 | 0 | ok | 4s |  |
| `fused_moe_gemm` | 3 | 3 | 0 | 0 | 0 | ok | 6s |  |
| `fused_moe_router_cudacore` | 8 | 8 | 0 | 0 | 0 | ok | 3s |  |
| `fused_moe_router_tensorcore` | 8 | 8 | 0 | 0 | 0 | ok | 93s |  |
| `fused_norm_rope_inplace` | 11 | 11 | 0 | 0 | 0 | ok | 4s |  |
| `fused_norm_rope_stacked` | 7 | 7 | 0 | 0 | 0 | ok | 2s |  |
| `fused_pack_qkv` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `fused_qk_complex_rope` | 10 | 10 | 0 | 0 | 0 | ok | 3s |  |
| `fused_qk_gemma_rmsnorm_rope_gate` | 10 | 10 | 0 | 0 | 0 | ok | 3s |  |
| `fused_qk_inv_rms` | 7 | 7 | 0 | 0 | 0 | ok | 3s |  |
| `fused_qkvzba_split_reshape_cat` | 3 | 3 | 0 | 0 | 0 | ok | 3s |  |
| `fused_recurrent_gated_delta_rule` | 4 | 4 | 0 | 0 | 0 | ok | 4s |  |
| `fused_recurrent_gated_delta_rule_packed_decode` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `fused_recurrent_kda` | 8 | 8 | 0 | 0 | 0 | ok | 8s |  |
| `fused_rmsnorm` | 19 | 19 | 0 | 0 | 0 | ok | 3s |  |
| `fused_sigmoid_mul` | 4 | 4 | 0 | 0 | 0 | ok | 2s |  |
| `fused_softmax_pool` | 4 | 4 | 0 | 0 | 0 | ok | 4s |  |
| `gate_topk` | 14 | 14 | 0 | 0 | 0 | ok | 3s |  |
| `gate_up_lora_b` | 5 | 5 | 0 | 0 | 0 | ok | 4s |  |
| `gather_dequant_requant_fp8_paged` | 8 | 8 | 0 | 0 | 0 | ok | 2s |  |
| `gather_spec_extras` | 4 | 4 | 0 | 0 | 0 | ok | 4s |  |
| `gelu_and_mul` | 19 | 19 | 0 | 0 | 0 | ok | 2s |  |
| `gelu_tanh_and_mul` | 19 | 19 | 0 | 0 | 0 | ok | 3s |  |
| `gemma4_fused_routing` | 19 | 19 | 0 | 0 | 0 | ok | 3s |  |
| `gemma_dual_rmsnorm_residual_scalar` | 19 | 19 | 0 | 0 | 0 | ok | 3s |  |
| `gemma_fused_add_rmsnorm` | 19 | 19 | 0 | 0 | 0 | ok | 3s |  |
| `gemma_qkv_rmsnorm` | 10 | 10 | 0 | 0 | 0 | ok | 4s |  |
| `gemma_rmsnorm` | 20 | 20 | 0 | 0 | 0 | ok | 3s |  |
| `gemma_rmsnorm_residual_scalar` | 19 | 19 | 0 | 0 | 0 | ok | 3s |  |
| `get_mla_kv_buffer` | 4 | 4 | 0 | 0 | 0 | ok | 4s |  |
| `get_target_cache_loc` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `group_norm_silu` | 10 | 10 | 0 | 0 | 0 | ok | 23s |  |
| `grouped_gemm` | 9 | 9 | 0 | 0 | 0 | ok | 4s |  |
| `grouped_gemma_rmsnorm` | 13 | 13 | 0 | 0 | 0 | ok | 3s |  |
| `hadamard_transform` | 19 | 19 | 0 | 0 | 0 | ok | 4s |  |
| `hash_topk` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `hc_head` | 7 | 7 | 0 | 0 | 0 | ok | 4s |  |
| `indexed_scale_shift` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `interleaved_rope` | 7 | 7 | 0 | 0 | 0 | ok | 3s |  |
| `kda_gate_chunk_cumsum` | 9 | 9 | 0 | 0 | 0 | ok | 3s |  |
| `kda_prologue` | 7 | 7 | 0 | 0 | 0 | ok | 4s |  |
| `kpool_assemble_softmax_rotate_write_cache` | 38 | 38 | 0 | 0 | 0 | ok | 6s |  |
| `l2norm` | 16 | 16 | 0 | 0 | 0 | ok | 3s |  |
| `layernorm_modulate` | 13 | 13 | 0 | 0 | 0 | ok | 3s |  |
| `layernorm_scale_shift_gate_select01` | 12 | 12 | 0 | 0 | 0 | ok | 3s |  |
| `linear_decode_forward` | 3 | 3 | 0 | 0 | 0 | ok | 3s |  |
| `log_scaling_tau` | 7 | 7 | 0 | 0 | 0 | ok | 3s |  |
| `ltx2_split_rotary` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `mamba_layernorm_gated` | 9 | 9 | 0 | 0 | 0 | ok | 3s |  |
| `memcpy_triton` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `merge_state` | 3 | 3 | 0 | 0 | 0 | ok | 3s |  |
| `mla_kv_pack_quantize_fp8` | 15 | 15 | 0 | 0 | 0 | ok | 3s |  |
| `moe_align_block_size` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `moe_align_single_token` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `moe_fused_gate` | 10 | 10 | 0 | 0 | 0 | ok | 3s |  |
| `moe_fused_mul_sum` | 9 | 9 | 0 | 0 | 0 | ok | 3s |  |
| `moe_sum_reduce` | 8 | 8 | 0 | 0 | 0 | ok | 2s |  |
| `moe_topk_sum` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `mrope_fused` | 7 | 7 | 0 | 0 | 0 | ok | 3s |  |
| `murmur_hash32` | 9 | 9 | 0 | 0 | 0 | ok | 3s |  |
| `mxfp8_block_scaled_matmul` | 9 | 9 | 0 | 0 | 0 | ok | 5s |  |
| `normalize_and_patchify` | 7 | 7 | 0 | 0 | 0 | ok | 3s |  |
| `one_pass_rms_norm` | 12 | 12 | 0 | 0 | 0 | ok | 3s |  |
| `pack_qkv_destination_major` | 7 | 7 | 0 | 0 | 0 | ok | 3s |  |
| `pack_topk_ids` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `pad_draft_extend_query` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `per_group_transpose` | 3 | 3 | 0 | 0 | 0 | ok | 3s |  |
| `per_tensor_absmax_fp8` | 19 | 19 | 0 | 0 | 0 | ok | 3s |  |
| `per_tensor_quant_fp8` | 19 | 19 | 0 | 0 | 0 | ok | 3s |  |
| `per_tensor_quant_mla_fp8` | 16 | 16 | 0 | 0 | 0 | ok | 3s |  |
| `per_token_group_quant_8bit_v2` | 19 | 19 | 0 | 0 | 0 | ok | 3s |  |
| `per_token_group_quant_fp8` | 19 | 19 | 0 | 0 | 0 | ok | 3s |  |
| `per_token_group_quant_fp8_moe_mn_major` | 9 | 9 | 0 | 0 | 0 | ok | 3s |  |
| `per_token_group_quant_int8` | 19 | 19 | 0 | 0 | 0 | ok | 3s |  |
| `per_token_group_quant_mla_masked_fp8` | 12 | 12 | 0 | 0 | 0 | ok | 3s |  |
| `per_token_quant_int8` | 19 | 19 | 0 | 0 | 0 | ok | 3s |  |
| `per_token_quant_int8_sum` | 19 | 19 | 0 | 0 | 0 | ok | 3s |  |
| `ple_gate_norm` | 23 | 23 | 0 | 0 | 0 | ok | 4s |  |
| `ple_short_conv_` | 19 | 19 | 0 | 0 | 0 | ok | 5s |  |
| `post_reorder_cutlass` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `post_reorder_deepgemm` | 4 | 4 | 0 | 0 | 0 | ok | 25s |  |
| `pre_reorder_cutlass` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `qk_gemma_rmsnorm_rope` | 10 | 10 | 0 | 0 | 0 | ok | 4s |  |
| `qk_head_layernorm` | 10 | 10 | 0 | 0 | 0 | ok | 3s |  |
| `qkv_lora_b` | 5 | 5 | 0 | 0 | 0 | ok | 3s |  |
| `qsa_compress_norm_mrope_store_groups` | 7 | 7 | 0 | 0 | 0 | ok | 3s |  |
| `qsa_mqa_paged` | 4 | 4 | 0 | 0 | 0 | ok | 5s |  |
| `qsa_sparse_paged_attention` | 16 | 16 | 0 | 0 | 0 | ok | 12s |  |
| `qsa_store_kv_cache_rows` | 4 | 4 | 0 | 0 | 0 | ok | 2s |  |
| `quant_store_kv_mxfp8` | 11 | 11 | 0 | 0 | 0 | ok | 4s |  |
| `quantize_fp4_indexer` | 10 | 10 | 0 | 0 | 0 | ok | 3s |  |
| `quantize_k_cache_fast` | 7 | 7 | 0 | 0 | 0 | ok | 3s |  |
| `quantize_k_cache_fast_separate` | 7 | 7 | 0 | 0 | 0 | ok | 3s |  |
| `qwen4_grouped_gemma_rmsnorm` | 7 | 7 | 0 | 0 | 0 | ok | 4s |  |
| `qwen4_hc_combine_norm` | 7 | 7 | 0 | 0 | 0 | ok | 6s |  |
| `qwen4_hc_gate_reduce` | 7 | 7 | 0 | 0 | 0 | ok | 3s |  |
| `qwen4_hc_inject_combine` | 7 | 7 | 0 | 0 | 0 | ok | 4s |  |
| `qwen4_hc_scale_silu` | 7 | 7 | 0 | 0 | 0 | ok | 2s |  |
| `qwen4_qsa_all_blocks` | 3 | 3 | 0 | 0 | 0 | ok | 3s |  |
| `qwen4_qsa_partial_rope` | 3 | 3 | 0 | 0 | 0 | ok | 2s |  |
| `qwen4_qsa_topk` | 3 | 3 | 0 | 0 | 0 | ok | 3s |  |
| `recompute_w_u` | 4 | 4 | 0 | 0 | 0 | ok | 4s |  |
| `relu2` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `reshape_and_cache_flash` | 8 | 8 | 0 | 0 | 0 | ok | 3s |  |
| `residual_gate_add` | 12 | 12 | 0 | 0 | 0 | ok | 3s |  |
| `rmsnorm_hf` | 4 | 4 | 0 | 0 | 0 | ok | 6s |  |
| `rmsnorm_scale` | 12 | 12 | 0 | 0 | 0 | ok | 4s |  |
| `rmsnorm_scale_shift` | 16 | 16 | 0 | 0 | 0 | ok | 3s |  |
| `rmsnorm_tanh_residual` | 12 | 12 | 0 | 0 | 0 | ok | 3s |  |
| `rotary_embedding` | 9 | 9 | 0 | 0 | 0 | ok | 10s |  |
| `scale_residual_rmsnorm_scale_shift` | 12 | 12 | 0 | 0 | 0 | ok | 3s |  |
| `scatter_to_padded` | 7 | 7 | 0 | 0 | 0 | ok | 3s |  |
| `selective_state_update` | 6 | 6 | 0 | 0 | 0 | ok | 15s |  |
| `seqlens_expand` | 9 | 9 | 0 | 0 | 0 | ok | 7s |  |
| `set_mla_kv_buffer` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `set_mla_kv_buffer_fp8_quant` | 8 | 8 | 0 | 0 | 0 | ok | 3s |  |
| `set_token_filter` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `sgemm_lora_a` | 5 | 5 | 0 | 0 | 0 | ok | 4s |  |
| `sgemm_lora_b` | 5 | 5 | 0 | 0 | 0 | ok | 4s |  |
| `sglang_fl_rotary_embedding` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `sigmoid_gate_mul` | 19 | 19 | 0 | 0 | 0 | ok | 3s |  |
| `sigmoid_gate_mul_broadcast` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `sigmoid_gate_topk_renorm` | 9 | 9 | 0 | 0 | 0 | ok | 3s |  |
| `silu_and_mul` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `silu_and_mul_masked` | 7 | 7 | 0 | 0 | 0 | ok | 91s |  |
| `silu_and_mul_masked_post_per_tensor_quant` | 5 | 5 | 0 | 0 | 0 | ok | 3s |  |
| `silu_and_mul_masked_post_quant` | 5 | 5 | 0 | 0 | 0 | ok | 3s |  |
| `silu_and_mul_routed` | 15 | 15 | 0 | 0 | 0 | ok | 16s |  |
| `silu_mul_dynamic_tensorwise_quant` | 6 | 6 | 0 | 0 | 0 | ok | 3s |  |
| `silu_mul_static_tensorwise_quant` | 9 | 9 | 0 | 0 | 0 | ok | 3s |  |
| `softcap_inplace_logits` | 15 | 15 | 0 | 0 | 0 | ok | 3s |  |
| `softcap_out` | 15 | 15 | 0 | 0 | 0 | ok | 3s |  |
| `state_passing` | 5 | 5 | 0 | 0 | 0 | ok | 8s |  |
| `state_scatter_with_mask` | 3 | 3 | 0 | 0 | 0 | ok | 3s |  |
| `step_a_q` | 5 | 5 | 0 | 0 | 0 | ok | 4s |  |
| `step_a_v` | 5 | 5 | 0 | 0 | 0 | ok | 4s |  |
| `step_b_q` | 5 | 5 | 0 | 0 | 0 | ok | 4s |  |
| `step_b_v` | 5 | 5 | 0 | 0 | 0 | ok | 4s |  |
| `store_cache_4d` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `store_sf_interleaved` | 10 | 10 | 0 | 0 | 0 | ok | 4s |  |
| `swiglu_oai_mxfp8_quant` | 19 | 19 | 0 | 0 | 0 | ok | 3s |  |
| `swiglu_oai_split` | 19 | 19 | 0 | 0 | 0 | ok | 3s |  |
| `timestep_embedding` | 12 | 12 | 0 | 0 | 0 | ok | 3s |  |
| `tiny_k_gemm` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `tiny_n_gemm` | 7 | 7 | 0 | 0 | 0 | ok | 5s |  |
| `tma_align_input_scale` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `to_mxfp8` | 19 | 19 | 0 | 0 | 0 | ok | 3s |  |
| `top_k_renorm` | 9 | 9 | 0 | 0 | 0 | ok | 3s |  |
| `top_p_renorm` | 4 | 4 | 0 | 0 | 0 | ok | 4s |  |
| `topk_sigmoid` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `topk_softmax` | 4 | 4 | 0 | 0 | 0 | ok | 5s |  |
| `triton_scaled_mm` | 18 | 18 | 0 | 0 | 0 | ok | 4s |  |
| `triton_sparse_mla_fwd` | 12 | 12 | 0 | 0 | 0 | ok | 5s |  |
| `unpad_draft_extend_output` | 4 | 4 | 0 | 0 | 0 | ok | 2s |  |
| `vocab_parallel_embedding` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `w8a8_block_fp8_matmul` | 24 | 24 | 0 | 0 | 0 | ok | 6s |  |
| `w8a8_block_int8_matmul` | 18 | 18 | 0 | 0 | 0 | ok | 4s |  |
| `wan_rmsnorm_silu` | 10 | 10 | 0 | 0 | 0 | ok | 3s |  |
| `wide_row_softmax` | 4 | 4 | 0 | 0 | 0 | ok | 2s |  |
| `zero_experts_identity` | 4 | 4 | 0 | 0 | 0 | ok | 3s |  |
| `zimage_qk_rmsnorm` | 7 | 7 | 0 | 0 | 0 | ok | 3s |  |

## 性能

### 各算子汇总

kernel 模式取第 1 遍，不稳定的点按规则换成了第 3 遍的结果（耗时和加速比整条替换，见 MI355_testing.md「稳定性说明」）。延迟为该算子各形状延迟的几何平均（µs），加速比为各形状加速比的几何平均，两者满足「加速比 = 参考实现 / 算子」；最小 – 最大为单个形状的加速比范围。† 表示参考实现带 Python 循环或主机同步，加速比偏大；§ 表示用了 harness 补丁（只修 benchmark 对 dict 输入的处理，算子和参考实现都没有改）。每个形状的明细见文末附录。

| 算子 | 正确性 | 形状数 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | 最小 – 最大 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `absorbed_bmm_concat_cast_q_fp8` § | 7/7 | 7 | 55.18 | 11.56 | 4.77 | 4.47 – 5.24 | 68.85 | 9.98 | 6.90 |
| `act_quant` § | 8/8 | 8 | 31.20 | 7.20 | 4.33 | 3.39 – 6.34 | 45.31 | 10.60 | 4.28 |
| `add3` | 4/4 | 15 | 12.51 | 9.30 | 1.35 | 1.06 – 1.57 | 10.21 | 12.78 | 0.80 |
| `add_constant` | 4/4 | 4 | 9.76 | 9.62 | 1.01 | 1.00 – 1.05 | 5.99 | 11.25 | 0.53 |
| `apply_rotary_emb` § | 11/11 | 9 | 49.63 | 7.82 | 6.35 | 5.17 – 8.22 | 64.05 | 9.12 | 7.03 |
| `apply_token_bitmask` | 8/8 | 8 | 129.6 | 21.04 | 6.16 | 4.37 – 8.58 | 139.3 | 29.56 | 4.71 |
| `assign_draft_cache_locs_contiguous` | 4/4 | 5 | 25.84 | 6.15 | 4.20 | 3.17 – 4.79 | 32.43 | 11.11 | 2.92 |
| `assign_extend_cache_locs_uniform` § | 9/9 | 8 | 26.08 | 6.21 | 4.20 | 3.35 – 5.16 | 36.10 | 12.58 | 2.87 |
| `awq_gemm` § | 11/11 | 11 | 236.1 | 22.16 | 10.66 | 2.40 – 23.41 | 217.6 | 29.93 | 7.27 |
| `bias_gelu_tanh` § | 10/10 | 7 | 23.40 | 7.29 | 3.21 | 2.24 – 4.14 | 23.56 | 10.04 | 2.35 |
| `bmm_chunk` | 5/5 | 5 | 48.62 | 19.44 | 2.50 | 1.41 – 3.13 | 81.86 | 27.81 | 2.94 |
| `build_trtllm_mha_page_table` | 8/8 | 4 | 114.0 | 6.19 | 18.42 | 17.93 – 18.83 | 144.1 | 10.01 | 14.39 |
| `cat_pad_channels_last_3d` § | 8/8 | 6 | 19.69 | 6.94 | 2.84 | 2.29 – 3.60 | 18.48 | 12.59 | 1.47 |
| `causal_conv1d_fn` † | 3/3 | 4 | 775.6 | 25.47 | 30.46 | 13.20 – 66.56 | 754.1 | 31.03 | 24.30 |
| `causal_conv1d_update` † | 5/5 | 5 | 61.54 | 6.83 | 9.01 | 6.12 – 17.34 | 84.74 | 19.67 | 4.31 |
| `causal_conv3d_cat_pad` | 6/6 | 3 | 18.65 | 6.70 | 2.78 | 2.70 – 2.83 | 18.04 | 11.52 | 1.57 |
| `chain_speculative_sampling` † | 8/9 | 8 | 6633.5 | 260.1 | 25.50 | 2.07 – 408.95 | 6306.3 | 277.5 | 22.72 |
| `chunk_cumsum` | 5/5 | 5 | 38.47 | 7.41 | 5.19 | 3.62 – 7.58 | 47.96 | 18.85 | 2.54 |
| `chunk_gated_delta_rule_fwd` † | 4/6 | 5 | 3271693 | 507.8 | 6443.34 | 4405.45 – 7837.16 | 3423982 | 494.4 | 6925.50 |
| `chunk_kda_scaled_dot_kkt` † | 7/7 | 4 | 2226.0 | 13.02 | 170.92 | 31.23 – 821.00 | 2190.7 | 17.97 | 121.91 |
| `chunk_local_cumsum_scalar` | 3/3 | 8 | 20.88 | 6.22 | 3.35 | 1.67 – 5.58 | 16.50 | 10.43 | 1.58 |
| `chunk_local_cumsum_vector` | 5/5 | 10 | 24.32 | 7.60 | 3.20 | 2.11 – 5.72 | 20.48 | 9.50 | 2.16 |
| `chunk_scaled_dot_kkt` | 5/5 | 5 | 170.1 | 10.85 | 15.67 | 8.18 – 28.18 | 199.4 | 14.69 | 13.57 |
| `chunk_state` | 5/5 | 5 | 190.6 | 21.49 | 8.87 | 6.36 – 12.83 | 267.4 | 45.15 | 5.92 |
| `chunk_state_varlen` † | 5/5 | 5 | 5532.9 | 11.32 | 488.93 | 77.00 – 1842.11 | 6712.9 | 24.01 | 279.62 |
| `chunked_embedding_lora_a` † | 5/5 | 5 | 212.8 | 9.68 | 21.99 | 9.88 – 48.64 | 219.5 | 17.53 | 12.52 |
| `chunked_sgmv_expand` † | 5/5 | 5 | 669.8 | 18.63 | 35.94 | 14.09 – 65.66 | 690.9 | 26.92 | 25.66 |
| `chunked_sgmv_shrink` † | 5/5 | 5 | 249.2 | 13.17 | 18.92 | 8.53 – 41.01 | 242.9 | 35.44 | 6.85 |
| `clamp_position` | 10/10 | 6 | 8.25 | 6.19 | 1.33 | 1.32 – 1.35 | 8.20 | 9.65 | 0.85 |
| `compute_position` † | 4/4 | 5 | 2034.8 | 6.25 | 325.70 | 9.40 – 7268.42 | 2128.4 | 14.90 | 142.86 |
| `compute_src2dst` | 9/9 | 5 | 16.46 | 7.98 | 2.06 | 1.35 – 2.48 | 14.70 | 11.17 | 1.32 |
| `concat_and_cast_mha_k` | 4/4 | 5 | 14.34 | 8.10 | 1.77 | 1.46 – 2.70 | 9.92 | 13.36 | 0.74 |
| `concat_mla_absorb_q` | 4/4 | 5 | 31.91 | 19.21 | 1.66 | 1.40 – 2.04 | 19.58 | 22.58 | 0.87 |
| `concat_mla_k` | 9/9 | 5 | 22.80 | 11.58 | 1.97 | 1.52 – 2.73 | 15.99 | 20.55 | 0.78 |
| `context_attention` † | 11/11 | 10 | 1067.9 | 240.9 | 4.43 | 1.43 – 21.85 | 1077.4 | 234.6 | 4.59 |
| `conv_window_scatter_with_mask` | 3/3 | 3 | 88.26 | 6.38 | 13.83 | 13.56 – 14.17 | 86.78 | 14.06 | 6.17 |
| `create_chunked_prefix_cache_kv_indices` † | 4/4 | 4 | 746.2 | 6.21 | 120.17 | 10.10 – 1087.14 | 762.0 | 17.49 | 43.56 |
| `create_flashinfer_kv_indices` † | 8/8 | 4 | 594.7 | 6.19 | 96.08 | 8.00 – 876.80 | 740.0 | 16.23 | 45.58 |
| `create_flashmla_kv_indices` † | 4/4 | 4 | 480.2 | 6.21 | 77.33 | 6.91 – 683.18 | 500.2 | 13.22 | 37.84 |
| `dcp_lse_combine` | 4/4 | 9 | 70.38 | 7.45 | 9.45 | 8.10 – 10.33 | 80.75 | 17.29 | 4.67 |
| `decode_attention` † | 9/9 | 9 | 1770.2 | 37.13 | 47.68 | 2.62 – 1005.90 | 1771.7 | 39.06 | 45.36 |
| `decode_grouped_attention` † | 9/9 | 9 | 2178.5 | 38.45 | 56.65 | 2.63 – 2298.03 | 2160.6 | 39.05 | 55.33 |
| `deepep_permute` | 9/9 | 5 | 170.9 | 12.04 | 14.20 | 13.05 – 15.80 | 165.3 | 15.06 | 10.97 |
| `deepep_post_reorder` | 9/9 | 5 | 473.9 | 12.45 | 38.07 | 9.78 – 70.37 | 518.1 | 18.12 | 28.59 |
| `dequantize_k_cache_fast` § | 7/7 | 7 | 54.22 | 6.78 | 7.99 | 7.05 – 8.89 | 78.06 | 10.64 | 7.34 |
| `dequantize_k_cache_paged` § | 7/7 | 7 | 65.26 | 6.58 | 9.92 | 9.29 – 10.77 | 76.28 | 8.99 | 8.48 |
| `draft_topk1` | 8/8 | 7 | 37.78 | 16.12 | 2.34 | 1.19 – 5.00 | 29.27 | 31.26 | 0.94 |
| `dsv3_fused_a_gemm` | 9/9 | 5 | 48.12 | 16.00 | 3.01 | 2.48 – 4.95 | 38.53 | 13.30 | 2.90 |
| `dsv3_router_gemm` § | 14/14 | 13 | 22.96 | 8.60 | 2.67 | 1.96 – 4.01 | 25.36 | 12.39 | 2.05 |
| `embedding_lora_a` † | 5/5 | 5 | 208.8 | 7.15 | 29.19 | 11.57 – 76.11 | 206.4 | 16.53 | 12.48 |
| `ep_gather` | 8/8 | 5 | 119.0 | 10.54 | 11.29 | 7.43 – 19.22 | 150.0 | 14.80 | 10.14 |
| `ep_scatter` † | 6/6 | 3 | 211407 | 59.94 | 3527.27 | 2615.53 – 4543.99 | 219246 | 82.10 | 2670.42 |
| `ernie45_rope_fused` | 7/7 | 7 | 155.0 | 7.56 | 20.49 | 10.96 – 24.58 | 167.4 | 17.78 | 9.42 |
| `extend_attention` † | 7/7 | 7 | 2142.1 | 105.4 | 20.33 | 4.46 – 86.26 | 2434.4 | 146.6 | 16.61 |
| `fill_accept_out_cache_loc` | 4/4 | 4 | 69.66 | 6.17 | 11.29 | 10.66 – 11.84 | 72.77 | 8.88 | 8.19 |
| `fill_bonus_tokens` | 4/4 | 5 | 16.02 | 6.20 | 2.58 | 2.37 – 2.99 | 23.18 | 10.94 | 2.12 |
| `fixup_zero_kv` † | 4/4 | 5 | 749.7 | 6.36 | 117.80 | 6.53 – 2911.33 | 750.5 | 14.60 | 51.42 |
| `fla_layernorm_gated` | 8/8 | 8 | 47.97 | 7.44 | 6.45 | 5.44 – 7.57 | 63.55 | 15.51 | 4.10 |
| `fp8_per_token_to_per_tensor_quant` † § | 5/5 | 6 | 363.9 | 10.03 | 36.28 | 23.04 – 56.40 | 356.5 | 11.35 | 31.42 |
| `fp8_quantize` § | 21/21 | 18 | 19.17 | 7.70 | 2.49 | 2.04 – 3.72 | 22.74 | 8.21 | 2.77 |
| `fused_append_shared_experts` | 9/9 | 6 | 16.74 | 6.15 | 2.72 | 2.19 – 3.33 | 20.56 | 12.12 | 1.70 |
| `fused_dual_residual_rmsnorm` | 17/19 | 18 | 74.98 | 9.27 | 8.09 | 6.62 – 9.47 | 102.4 | 17.39 | 5.88 |
| `fused_eh_norm` | 19/19 | 15 | 87.47 | 8.75 | 10.00 | 7.85 – 12.30 | 104.7 | 14.84 | 7.05 |
| `fused_gdn_gating` | 8/8 | 8 | 24.26 | 6.20 | 3.91 | 3.43 – 4.36 | 38.54 | 17.17 | 2.24 |
| `fused_moe` † | 4/4 | 5 | 14935 | 352.5 | 42.37 | 8.55 – 243.37 | 15010 | 345.5 | 43.45 |
| `fused_moe_dispatch_index` † | 8/9 | 5 | 191.3 | 7.13 | 26.84 | 8.93 – 221.53 | 197.2 | 13.76 | 14.33 |
| `fused_moe_gemm` † | 3/3 | 8 | 2965.8 | 97.93 | 30.28 | 5.09 – 220.56 | 3003.8 | 150.0 | 20.02 |
| `fused_moe_router_cudacore` | 8/8 | 8 | 52.35 | 22.78 | 2.30 | 0.47 – 4.44 | 60.21 | 33.15 | 1.82 |
| `fused_moe_router_tensorcore` | 8/8 | 8 | 51.42 | 24.59 | 2.09 | 1.27 – 4.57 | 59.70 | 49.53 | 1.21 |
| `fused_norm_rope_inplace` § | 11/11 | 9 | 71.38 | 6.89 | 10.37 | 9.53 – 11.68 | 120.2 | 12.29 | 9.78 |
| `fused_norm_rope_stacked` | 7/7 | 7 | 147.8 | 12.83 | 11.52 | 8.30 – 13.53 | 185.3 | 28.62 | 6.47 |
| `fused_pack_qkv` | 4/4 | 4 | 15.73 | 11.43 | 1.38 | 0.94 – 1.74 | 18.25 | 20.85 | 0.88 |
| `fused_qk_complex_rope` § | 10/10 | 8 | 35.96 | 9.45 | 3.81 | 2.87 – 5.57 | 48.59 | 27.74 | 1.75 |
| `fused_qk_gemma_rmsnorm_rope_gate` | 10/10 | 5 | 207.4 | 9.21 | 22.53 | 13.34 – 28.39 | 241.9 | 27.00 | 8.96 |
| `fused_qk_inv_rms` | 7/7 | 4 | 70.95 | 9.57 | 7.41 | 4.96 – 11.13 | 75.11 | 13.50 | 5.56 |
| `fused_qkvzba_split_reshape_cat` | 3/3 | 5 | 38.17 | 10.26 | 3.72 | 2.28 – 4.52 | 47.27 | 23.94 | 1.97 |
| `fused_recurrent_gated_delta_rule` † | 4/4 | 5 | 107363 | 61.79 | 1737.49 | 285.37 – 7413.29 | 106663 | 104.0 | 1025.85 |
| `fused_recurrent_gated_delta_rule_packed_decode` † | 4/4 | 5 | 166012 | 50.65 | 3277.39 | 715.83 – 5838.96 | 177916 | 69.12 | 2574.15 |
| `fused_recurrent_kda` † § | 8/8 | 7 | 9435.8 | 82.43 | 114.48 | 33.29 – 284.95 | 9595.5 | 85.65 | 112.04 |
| `fused_rmsnorm` | 19/19 | 18 | 37.73 | 7.54 | 5.01 | 3.71 – 7.05 | 45.77 | 11.49 | 3.98 |
| `fused_sigmoid_mul` | 4/4 | 6 | 26.55 | 9.03 | 2.94 | 2.24 – 4.05 | 29.67 | 12.84 | 2.31 |
| `fused_softmax_pool` | 4/4 | 12 | 48.83 | 8.89 | 5.49 | 3.26 – 9.75 | 46.52 | 10.47 | 4.44 |
| `gate_topk` | 14/14 | 10 | 32.33 | 6.99 | 4.62 | 3.36 – 10.54 | 28.49 | 14.63 | 1.95 |
| `gate_up_lora_b` † | 5/5 | 5 | 471.1 | 7.92 | 59.48 | 27.42 – 142.83 | 524.9 | 18.89 | 27.79 |
| `gather_dequant_requant_fp8_paged` § | 8/8 | 8 | 46.19 | 6.84 | 6.75 | 5.56 – 8.44 | 62.06 | 11.15 | 5.57 |
| `gather_spec_extras` | 4/4 | 5 | 16.73 | 9.09 | 1.84 | 1.09 – 2.54 | 19.77 | 24.74 | 0.80 |
| `gelu_and_mul` | 19/19 | 18 | 23.64 | 9.11 | 2.60 | 2.16 – 3.54 | 30.12 | 13.39 | 2.25 |
| `gelu_tanh_and_mul` | 19/19 | 15 | 25.79 | 7.95 | 3.25 | 2.29 – 6.71 | 31.53 | 13.76 | 2.29 |
| `gemma4_fused_routing` § | 19/19 | 18 | 43.22 | 6.36 | 6.80 | 5.51 – 12.34 | 49.39 | 13.29 | 3.72 |
| `gemma_dual_rmsnorm_residual_scalar` | 19/19 | 15 | 122.2 | 9.36 | 13.05 | 9.09 – 17.17 | 154.2 | 18.36 | 8.40 |
| `gemma_fused_add_rmsnorm` | 19/19 | 15 | 53.41 | 8.59 | 6.22 | 5.05 – 8.53 | 70.48 | 14.82 | 4.76 |
| `gemma_qkv_rmsnorm` | 10/10 | 5 | 126.8 | 8.32 | 15.23 | 10.59 – 17.52 | 154.9 | 12.69 | 12.20 |
| `gemma_rmsnorm` | 20/20 | 15 | 42.39 | 7.59 | 5.59 | 4.36 – 8.99 | 52.78 | 11.46 | 4.60 |
| `gemma_rmsnorm_residual_scalar` | 19/19 | 15 | 53.39 | 8.21 | 6.50 | 5.05 – 9.85 | 62.02 | 17.35 | 3.58 |
| `get_mla_kv_buffer` | 4/4 | 6 | 7.37 | 6.90 | 1.07 | 1.00 – 1.33 | 8.55 | 19.12 | 0.45 |
| `get_target_cache_loc` | 4/4 | 5 | 92.06 | 27.24 | 3.38 | 3.16 – 3.54 | 101.7 | 33.23 | 3.06 |
| `group_norm_silu` | 10/10 | 6 | 31.35 | 6.42 | 4.88 | 4.39 – 5.49 | 47.45 | 14.23 | 3.34 |
| `grouped_gemm` † | 9/9 | 6 | 502.1 | 37.84 | 13.27 | 7.46 – 23.24 | 489.8 | 32.08 | 15.27 |
| `grouped_gemma_rmsnorm` § | 13/13 | 7 | 35.37 | 6.41 | 5.52 | 4.56 – 7.26 | 46.74 | 9.91 | 4.72 |
| `hadamard_transform` | 19/19 | 15 | 159.4 | 6.51 | 24.47 | 18.70 – 36.20 | 242.5 | 8.60 | 28.18 |
| `hash_topk` | 4/4 | 5 | 48.91 | 6.25 | 7.82 | 6.49 – 9.23 | 76.43 | 17.26 | 4.43 |
| `hc_head` | 7/7 | 7 | 113.4 | 22.21 | 5.11 | 2.79 – 8.51 | 149.3 | 27.71 | 5.39 |
| `indexed_scale_shift` | 4/4 | 5 | 141.1 | 16.48 | 8.56 | 5.51 – 12.99 | 166.3 | 20.91 | 7.95 |
| `interleaved_rope` † | 7/7 | 7 | 152.8 | 6.23 | 24.51 | 23.22 – 25.01 | 180.8 | 11.51 | 15.71 |
| `kda_gate_chunk_cumsum` | 9/9 | 4 | 64.96 | 10.83 | 6.00 | 5.66 – 6.41 | 59.22 | 14.04 | 4.22 |
| `kda_prologue` † | 7/7 | 4 | 710.4 | 18.76 | 37.86 | 18.46 – 77.88 | 745.7 | 23.81 | 31.31 |
| `kpool_assemble_softmax_rotate_write_cache` | 38/38 | 66 | 7.73 | 7.72 | 1.00 | 0.99 – 1.05 | 25.41 | 25.47 | 1.00 |
| `l2norm` | 16/16 | 15 | 21.16 | 6.20 | 3.41 | 3.03 – 4.25 | 31.31 | 14.34 | 2.18 |
| `layernorm_modulate` | 13/13 | 9 | 71.31 | 12.76 | 5.59 | 4.07 – 6.56 | 71.48 | 16.24 | 4.40 |
| `layernorm_scale_shift_gate_select01` | 12/12 | 9 | 169.6 | 15.32 | 11.07 | 10.19 – 12.23 | 185.3 | 24.17 | 7.67 |
| `linear_decode_forward` † | 3/3 | 4 | 1098.3 | 34.59 | 31.75 | 6.71 – 235.68 | 1133.5 | 56.89 | 19.93 |
| `log_scaling_tau` | 7/7 | 7 | 16.12 | 7.18 | 2.25 | 1.63 – 4.43 | 18.28 | 11.29 | 1.62 |
| `ltx2_split_rotary` | 4/4 | 4 | 71.07 | 9.56 | 7.44 | 6.21 – 10.44 | 89.06 | 11.96 | 7.45 |
| `mamba_layernorm_gated` | 9/9 | 9 | 54.88 | 7.56 | 7.26 | 6.01 – 9.19 | 77.12 | 13.77 | 5.60 |
| `memcpy_triton` | 4/4 | 5 | 48.49 | 9.91 | 4.89 | 2.96 – 5.73 | 42.13 | 14.52 | 2.90 |
| `merge_state` | 3/3 | 8 | 75.12 | 7.75 | 9.69 | 5.26 – 11.49 | 103.1 | 15.85 | 6.50 |
| `mla_kv_pack_quantize_fp8` § | 15/15 | 13 | 41.67 | 7.60 | 5.48 | 4.10 – 9.45 | 53.52 | 14.45 | 3.70 |
| `moe_align_block_size` † | 4/4 | 6 | 9868.7 | 10.03 | 984.20 | 564.74 – 1497.91 | 10826 | 27.96 | 387.23 |
| `moe_align_single_token` † | 4/4 | 9 | 116.6 | 6.11 | 19.09 | 8.23 – 38.97 | 127.7 | 16.18 | 7.89 |
| `moe_fused_gate` | 10/10 | 10 | 98.32 | 6.82 | 14.42 | 7.64 – 27.33 | 126.5 | 20.22 | 6.26 |
| `moe_fused_mul_sum` | 9/9 | 9 | 37.73 | 15.10 | 2.50 | 1.59 – 4.58 | 45.00 | 20.82 | 2.16 |
| `moe_sum_reduce` | 8/8 | 8 | 29.62 | 10.86 | 2.73 | 2.28 – 3.91 | 31.45 | 16.84 | 1.87 |
| `moe_topk_sum` | 4/4 | 10 | 35.16 | 11.57 | 3.04 | 1.97 – 5.56 | 32.48 | 13.10 | 2.48 |
| `mrope_fused` | 7/7 | 4 | 180.3 | 8.15 | 22.12 | 13.09 – 28.99 | 194.8 | 16.68 | 11.68 |
| `murmur_hash32` § | 9/9 | 8 | 443.3 | 6.51 | 68.13 | 59.31 – 99.56 | 491.2 | 11.20 | 43.84 |
| `mxfp8_block_scaled_matmul` § | 9/9 | 8 | 299.1 | 86.01 | 3.48 | 2.11 – 5.04 | 311.0 | 86.42 | 3.60 |
| `normalize_and_patchify` | 7/7 | 3 | 24.01 | 10.16 | 2.36 | 2.03 – 2.63 | 20.14 | 27.83 | 0.72 |
| `one_pass_rms_norm` | 12/12 | 8 | 56.44 | 9.80 | 5.76 | 4.32 – 9.47 | 61.73 | 14.71 | 4.20 |
| `pack_qkv_destination_major` | 7/7 | 4 | 73.84 | 29.18 | 2.53 | 1.72 – 3.66 | 65.42 | 29.78 | 2.20 |
| `pack_topk_ids` | 4/4 | 6 | 14.56 | 6.18 | 2.36 | 2.23 – 2.49 | 20.64 | 10.41 | 1.98 |
| `pad_draft_extend_query` † | 4/4 | 5 | 1306.9 | 7.61 | 171.71 | 5.79 – 2046.37 | 1260.7 | 13.20 | 95.50 |
| `per_group_transpose` † | 3/3 | 9 | 283.2 | 10.68 | 26.52 | 8.71 – 43.42 | 296.0 | 12.09 | 24.48 |
| `per_tensor_absmax_fp8` § | 19/19 | 17 | 25.57 | 10.34 | 2.47 | 1.17 – 3.99 | 25.19 | 10.40 | 2.42 |
| `per_tensor_quant_fp8` § | 19/19 | 17 | 42.01 | 9.75 | 4.31 | 3.50 – 6.16 | 49.11 | 19.00 | 2.58 |
| `per_tensor_quant_mla_fp8` § | 16/16 | 15 | 58.97 | 12.77 | 4.62 | 3.78 – 6.58 | 65.62 | 22.09 | 2.97 |
| `per_token_group_quant_8bit_v2` § | 19/19 | 17 | 35.26 | 7.65 | 4.61 | 3.63 – 7.22 | 51.27 | 8.60 | 5.96 |
| `per_token_group_quant_fp8` | 19/19 | 18 | 34.70 | 7.44 | 4.67 | 3.69 – 8.25 | 47.37 | 9.58 | 4.94 |
| `per_token_group_quant_fp8_moe_mn_major` § | 9/9 | 8 | 271.1 | 11.43 | 23.72 | 17.36 – 33.44 | 276.3 | 17.46 | 15.82 |
| `per_token_group_quant_int8` | 19/19 | 19 | 36.67 | 7.49 | 4.89 | 4.01 – 7.32 | 45.14 | 15.36 | 2.94 |
| `per_token_group_quant_mla_masked_fp8` § | 12/12 | 12 | 46.85 | 7.11 | 6.59 | 5.11 – 10.01 | 67.99 | 15.66 | 4.34 |
| `per_token_quant_int8` | 19/19 | 19 | 40.31 | 7.84 | 5.14 | 3.66 – 9.12 | 49.22 | 12.90 | 3.82 |
| `per_token_quant_int8_sum` § | 19/19 | 17 | 68.10 | 7.36 | 9.26 | 6.98 – 22.03 | 91.77 | 11.65 | 7.87 |
| `ple_gate_norm` | 23/23 | 4 | 176.5 | 10.73 | 16.45 | 8.95 – 21.45 | 203.3 | 21.50 | 9.45 |
| `ple_prefill_short_conv_` | 5/6 | 2 | 768.3 | 103.2 | 7.44 | 7.30 – 7.59 | 752.2 | 100.7 | 7.47 |
| `ple_short_conv_` | 19/19 | 4 | 1044.6 | 68.53 | 15.24 | 1.36 – 161.81 | 1109.2 | 67.62 | 16.40 |
| `post_reorder_cutlass` | 4/4 | 5 | 354.1 | 11.34 | 31.23 | 14.27 – 45.64 | 380.6 | 18.02 | 21.11 |
| `post_reorder_deepgemm` | 4/4 | 5 | 366.4 | 12.50 | 29.31 | 9.40 – 46.24 | 443.9 | 19.67 | 22.56 |
| `pre_reorder_cutlass` † | 4/4 | 5 | 205.3 | 12.06 | 17.02 | 13.97 – 19.42 | 204.9 | 16.86 | 12.16 |
| `qk_gemma_rmsnorm_rope` | 10/10 | 5 | 214.8 | 8.22 | 26.14 | 18.56 – 31.02 | 262.0 | 17.81 | 14.71 |
| `qk_head_layernorm` | 10/10 | 4 | 190.9 | 29.79 | 6.41 | 4.44 – 8.01 | 183.2 | 34.19 | 5.36 |
| `qkv_lora_b` † | 5/5 | 5 | 809.5 | 49.55 | 16.34 | 7.04 – 38.68 | 762.9 | 48.07 | 15.87 |
| `qsa_compress_norm_mrope_store_groups` † | 7/7 | 4 | 7318.0 | 6.30 | 1161.91 | 48.80 – 42811.55 | 7678.8 | 26.39 | 290.95 |
| `qsa_mqa_paged` | 4/4 | 3 | 213.9 | 8.75 | 24.44 | 14.61 – 32.03 | 228.6 | 25.19 | 9.07 |
| `qsa_sparse_paged_attention` | 16/16 | 3 | 455.0 | 383.1 | 1.19 | 0.50 – 2.38 | 436.3 | 361.0 | 1.21 |
| `qsa_store_kv_cache_rows` † | 4/4 | 4 | 121.5 | 6.22 | 19.53 | 19.40 – 19.68 | 136.5 | 17.49 | 7.80 |
| `quantize_fp4_indexer` § | 10/10 | 8 | 248.0 | 6.76 | 36.68 | 31.16 – 43.47 | 278.4 | 11.90 | 23.40 |
| `quantize_k_cache_fast` § | 7/7 | 7 | 136.5 | 6.68 | 20.43 | 16.68 – 23.31 | 179.2 | 9.66 | 18.55 |
| `quantize_k_cache_fast_separate` § | 7/7 | 7 | 145.3 | 6.51 | 22.32 | 18.35 – 24.34 | 180.8 | 15.05 | 12.01 |
| `qwen4_grouped_gemma_rmsnorm` | 7/7 | 5 | 78.08 | 13.84 | 5.64 | 4.50 – 7.71 | 88.63 | 19.91 | 4.45 |
| `qwen4_hc_combine_norm` | 7/7 | 5 | 113.5 | 17.20 | 6.60 | 5.48 – 7.74 | 141.5 | 33.38 | 4.24 |
| `qwen4_hc_gate_reduce` | 7/7 | 5 | 31.25 | 14.60 | 2.14 | 2.03 – 2.43 | 29.59 | 22.83 | 1.30 |
| `qwen4_hc_inject_combine` | 7/7 | 5 | 38.52 | 20.65 | 1.87 | 0.82 – 2.87 | 44.40 | 31.51 | 1.41 |
| `qwen4_hc_scale_silu` | 7/7 | 5 | 10.43 | 7.41 | 1.41 | 1.35 – 1.44 | 9.16 | 10.89 | 0.84 |
| `qwen4_qsa_all_blocks` | 3/3 | 3 | 15.03 | 6.20 | 2.42 | 2.33 – 2.49 | 18.96 | 10.64 | 1.78 |
| `qwen4_qsa_partial_rope` | 3/3 | 3 | 65.48 | 6.17 | 10.61 | 8.76 – 11.72 | 95.15 | 14.56 | 6.53 |
| `qwen4_qsa_topk` † | 3/3 | 3 | 42525 | 90.20 | 471.45 | 91.57 – 3234.57 | 43383 | 93.29 | 465.04 |
| `recompute_w_u` † | 4/4 | 4 | 812.5 | 10.36 | 78.44 | 14.90 – 201.86 | 943.3 | 24.73 | 38.14 |
| `relu2` | 4/4 | 15 | 20.00 | 7.96 | 2.51 | 1.89 – 4.38 | 22.79 | 11.48 | 1.99 |
| `reshape_and_cache_flash` † § | 8/8 | 6 | 142.4 | 6.91 | 20.63 | 15.49 – 22.50 | 133.7 | 14.71 | 9.09 |
| `residual_gate_add` | 12/12 | 8 | 59.63 | 12.85 | 4.64 | 3.52 – 6.56 | 84.10 | 19.85 | 4.24 |
| `rmsnorm_hf` | 4/4 | 15 | 35.84 | 7.48 | 4.79 | 3.34 – 7.52 | 43.17 | 15.24 | 2.83 |
| `rmsnorm_scale` | 12/12 | 8 | 57.25 | 9.79 | 5.85 | 4.91 – 7.37 | 66.37 | 10.64 | 6.24 |
| `rmsnorm_scale_shift` | 16/16 | 9 | 95.88 | 12.63 | 7.59 | 6.15 – 10.09 | 97.41 | 17.99 | 5.41 |
| `rmsnorm_tanh_residual` | 12/12 | 8 | 77.93 | 11.48 | 6.79 | 6.19 – 7.34 | 95.66 | 17.37 | 5.51 |
| `rotary_embedding` | 9/9 | 8 | 75.82 | 10.29 | 7.37 | 4.85 – 11.77 | 93.70 | 15.68 | 5.97 |
| `scale_residual_rmsnorm_scale_shift` | 12/12 | 9 | 111.4 | 15.58 | 7.15 | 6.08 – 9.08 | 116.5 | 22.63 | 5.15 |
| `scatter_to_padded` | 7/7 | 4 | 133.7 | 18.75 | 7.13 | 4.02 – 12.99 | 134.2 | 20.93 | 6.41 |
| `selective_state_update` | 6/6 | 6 | 215.3 | 26.91 | 8.00 | 5.58 – 16.24 | 252.1 | 47.16 | 5.35 |
| `seqlens_expand` | 9/9 | 5 | 96.14 | 7.02 | 13.70 | 8.39 – 15.88 | 108.7 | 12.54 | 8.66 |
| `set_mla_kv_buffer` | 4/4 | 6 | 57.09 | 7.37 | 7.75 | 5.37 – 8.58 | 31.17 | 15.73 | 1.98 |
| `set_mla_kv_buffer_fp8_quant` § | 8/8 | 8 | 27.13 | 7.33 | 3.70 | 3.11 – 4.96 | 23.77 | 10.09 | 2.35 |
| `set_token_filter` | 4/4 | 4 | 74.21 | 6.32 | 11.74 | 11.26 – 12.87 | 89.42 | 15.61 | 5.73 |
| `sgemm_lora_a` † | 5/5 | 5 | 242.2 | 9.65 | 25.08 | 10.96 – 52.32 | 239.5 | 24.62 | 9.73 |
| `sgemm_lora_b` † | 5/5 | 5 | 347.4 | 7.10 | 48.95 | 20.56 – 127.65 | 325.9 | 18.58 | 17.54 |
| `sglang_fl_rotary_embedding` | 4/4 | 5 | 98.47 | 7.73 | 12.73 | 11.90 – 14.39 | 136.4 | 13.60 | 10.03 |
| `sigmoid_gate_mul` | 19/19 | 15 | 24.05 | 8.13 | 2.96 | 2.24 – 6.05 | 28.65 | 13.10 | 2.19 |
| `sigmoid_gate_mul_broadcast` | 4/4 | 15 | 22.71 | 7.95 | 2.86 | 2.43 – 4.06 | 26.67 | 13.17 | 2.03 |
| `sigmoid_gate_topk_renorm` | 9/9 | 8 | 61.94 | 6.74 | 9.19 | 7.57 – 11.29 | 79.53 | 22.01 | 3.61 |
| `silu_and_mul` | 4/4 | 15 | 25.86 | 8.78 | 2.94 | 2.27 – 4.60 | 31.84 | 11.23 | 2.83 |
| `silu_and_mul_masked` † | 7/7 | 5 | 342.3 | 9.06 | 37.79 | 24.27 – 57.58 | 368.1 | 16.41 | 22.43 |
| `silu_and_mul_masked_post_per_tensor_quant` † § | 5/5 | 6 | 490.1 | 12.14 | 40.39 | 18.94 – 83.94 | 450.7 | 16.30 | 27.65 |
| `silu_and_mul_routed` | 15/15 | 10 | 32.61 | 7.87 | 4.14 | 3.41 – 6.26 | 41.59 | 22.36 | 1.86 |
| `silu_mul_dynamic_tensorwise_quant` § | 6/6 | 6 | 79.86 | 10.60 | 7.54 | 6.09 – 8.74 | 78.58 | 22.27 | 3.53 |
| `silu_mul_static_tensorwise_quant` § | 9/9 | 8 | 68.70 | 7.76 | 8.86 | 7.18 – 10.08 | 67.16 | 12.79 | 5.25 |
| `softcap_inplace_logits` | 15/15 | 15 | 17.07 | 9.14 | 1.87 | 1.61 – 2.53 | 17.73 | 10.28 | 1.72 |
| `softcap_out` | 15/15 | 15 | 20.86 | 9.38 | 2.22 | 1.91 – 3.56 | 23.69 | 12.51 | 1.89 |
| `state_passing` † | 5/5 | 5 | 115.0 | 14.51 | 7.93 | 2.92 – 14.25 | 159.4 | 31.55 | 5.05 |
| `state_scatter_with_mask` | 3/3 | 3 | 106.1 | 7.52 | 14.11 | 11.95 – 15.50 | 99.15 | 14.07 | 7.05 |
| `step_a_q` † | 5/5 | 2 | 18781 | 11.28 | 1665.08 | 1179.41 – 2350.74 | 20846 | 19.92 | 1046.69 |
| `step_a_v` † | 5/5 | 2 | 16006 | 22.26 | 719.12 | 383.88 – 1347.11 | 16703 | 19.31 | 865.11 |
| `step_b_q` † | 5/5 | 2 | 20925 | 58.52 | 357.56 | 153.98 – 830.28 | 30408 | 56.05 | 542.52 |
| `step_b_v` † | 5/5 | 2 | 27391 | 21.87 | 1252.21 | 713.48 – 2197.74 | 29563 | 22.70 | 1302.09 |
| `store_cache_4d` | 4/4 | 5 | 444.7 | 7.12 | 62.50 | 39.45 – 71.60 | 423.5 | 16.90 | 25.06 |
| `store_sf_interleaved` § | 10/10 | 7 | 21.61 | 6.54 | 3.30 | 2.86 – 3.57 | 28.89 | 7.39 | 3.91 |
| `swiglu_oai_mxfp8_quant` § | 19/19 | 18 | 97.11 | 8.59 | 11.30 | 9.68 – 14.49 | 122.1 | 12.53 | 9.74 |
| `swiglu_oai_split` | 19/19 | 15 | 37.43 | 8.48 | 4.41 | 2.78 – 10.09 | 48.09 | 11.46 | 4.19 |
| `timestep_embedding` § | 12/12 | 11 | 25.50 | 6.21 | 4.11 | 3.42 – 4.64 | 35.92 | 9.01 | 3.98 |
| `tiny_k_gemm` | 4/4 | 10 | 14.85 | 6.19 | 2.40 | 2.34 – 2.44 | 24.48 | 13.23 | 1.85 |
| `tiny_n_gemm` | 7/7 | 10 | 35.77 | 13.22 | 2.71 | 2.15 – 3.69 | 33.72 | 24.39 | 1.38 |
| `tma_align_input_scale` | 4/4 | 6 | 4.85 | 4.85 | 1.00 | 1.00 – 1.00 | 0.05 | 0.08 | 0.62 |
| `to_mxfp8` § | 19/19 | 17 | 60.50 | 7.74 | 7.82 | 5.78 – 10.21 | 82.11 | 14.10 | 5.83 |
| `top_k_renorm` † § | 9/9 | 8 | 94.21 | 9.45 | 9.96 | 5.28 – 19.90 | 108.1 | 16.10 | 6.72 |
| `top_p_renorm` † | 4/4 | 8 | 493.3 | 120.7 | 4.09 | 0.68 – 13.85 | 470.2 | 113.0 | 4.16 |
| `topk_sigmoid` | 4/4 | 5 | 46.97 | 6.42 | 7.31 | 5.58 – 12.80 | 44.63 | 11.92 | 3.74 |
| `topk_softmax` | 4/4 | 5 | 43.36 | 9.23 | 4.70 | 3.94 – 7.58 | 39.91 | 13.20 | 3.02 |
| `triton_scaled_mm` § | 18/18 | 12 | 141.8 | 63.76 | 2.22 | 1.12 – 4.98 | 131.2 | 68.90 | 1.90 |
| `triton_sparse_mla_fwd` § | 12/12 | 12 | 122.2 | 34.02 | 3.59 | 2.69 – 6.97 | 153.7 | 57.19 | 2.69 |
| `unpad_draft_extend_output` † | 4/4 | 5 | 1289.1 | 7.47 | 172.54 | 5.29 – 2235.96 | 1252.0 | 14.06 | 89.03 |
| `vocab_parallel_embedding` | 4/4 | 10 | 50.81 | 7.53 | 6.75 | 3.36 – 8.21 | 71.69 | 14.68 | 4.88 |
| `w8a8_block_fp8_matmul` † § | 24/24 | 18 | 13465 | 54.04 | 249.14 | 22.96 – 898.58 | 12633 | 63.88 | 197.76 |
| `w8a8_block_int8_matmul` † | 18/18 | 18 | 13370 | 42.41 | 315.25 | 34.32 – 1374.80 | 12758 | 36.32 | 351.24 |
| `wan_rmsnorm_silu` § | 10/10 | 9 | 38.91 | 7.02 | 5.54 | 4.18 – 6.70 | 45.50 | 8.54 | 5.33 |
| `wide_row_softmax` | 4/4 | 6 | 39.76 | 10.07 | 3.95 | 2.58 – 6.95 | 28.59 | 30.17 | 0.95 |
| `zero_experts_identity` | 4/4 | 5 | 34.34 | 8.74 | 3.93 | 3.46 – 5.43 | 39.01 | 13.34 | 2.93 |
| `zimage_qk_rmsnorm` § | 7/7 | 6 | 73.94 | 15.71 | 4.71 | 4.08 – 5.55 | 77.67 | 17.54 | 4.43 |

### 加速比小于 1 的测量点

kernel 模式取替换后的第 1 遍；operator 模式的行另列出同一形状在 kernel 模式下的加速比。

| 模式 | 算子 | dtype | 形状参数 | 参考实现 (µs) | 算子 (µs) | 加速比 | 同形状 kernel 模式加速比 |
|---|---|---|---|---:|---:|---:|---:|
| kernel | `fused_moe_router_cudacore` | bf16 | `[torch.Size([4096, 4096]), torch.Size([256, 4096]), 8, 0.0, None]` | 179.8 | 379.1 | 0.47 | - |
| kernel | `fused_pack_qkv` | bf16 | `[torch.Size([1, 8192, 16, 128]), torch.Size([1, 8192, 16, 128]), torch.Size([1, 8192, 16, 128]), torch.Size([4915])]` | 42.36 | 45.24 | 0.94 | - |
| kernel | `kpool_assemble_softmax_rotate_write_cache` | bf16 | `{'pool': None, 'buf': torch.Size([513, 2112]), 'chunk_k': torch.Size([4096, 128]), 'chunk_score': torch.Size([4096, 128]), 'tail_k': torch.Size([17, 4, 128]), 'tail_score': torch.Size([17, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1024]), 'chunk_src_start': torch.Size([1024]), 'n_from_tail': torch.Size([1024]), 'tail_logical_base': torch.Size([1024]), 'loc': torch.Size([1024]), 'write_mask': None}` | 7.64 | 7.68 | 0.99 | - |
| kernel | `kpool_assemble_softmax_rotate_write_cache` | bf16 | `{'pool': None, 'buf': torch.Size([3, 2112]), 'chunk_k': torch.Size([68, 128]), 'chunk_score': torch.Size([68, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([17]), 'chunk_src_start': torch.Size([17]), 'n_from_tail': torch.Size([17]), 'tail_logical_base': torch.Size([17]), 'loc': torch.Size([17]), 'write_mask': None}` | 6.36 | 6.40 | 0.99 | - |
| kernel | `kpool_assemble_softmax_rotate_write_cache` | bf16 | `{'pool': None, 'buf': torch.Size([3, 2112]), 'chunk_k': torch.Size([128, 128]), 'chunk_score': torch.Size([128, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([32]), 'chunk_src_start': torch.Size([32]), 'n_from_tail': torch.Size([32]), 'tail_logical_base': torch.Size([32]), 'loc': torch.Size([32]), 'write_mask': None}` | 6.40 | 6.44 | 0.99 | - |
| kernel | `qsa_sparse_paged_attention` | bf16 | `[torch.Size([7, 3, 256]), torch.Size([14336, 1, 1, 256]), torch.Size([14336, 1, 1, 256]), torch.Size([7, 2048]), torch.Size([7, 2048]), torch.Size([7]), 0.0625, None, torch.Size([7, 3, 256])]` | 302.0 | 610.1 | 0.50 | - |
| kernel | `qwen4_hc_inject_combine` | bf16 | `[torch.Size([16384, 4]), torch.Size([16384, 2560]), torch.Size([16384, 10240]), 4]` | 398.2 | 488.1 | 0.82 | - |
| kernel | `top_p_renorm` | fp32 | `[torch.Size([1, 131072]), 0.9]` | 112.0 | 165.3 | 0.68 | - |
| operator | `add3` | bf16 | `[torch.Size([1, 2048]), torch.Size([1, 2048]), torch.Size([1, 2048])]` | 7.51 | 11.36 | 0.66 | 1.32 |
| operator | `add3` | bf16 | `[torch.Size([1, 4096]), torch.Size([1, 4096]), torch.Size([1, 4096])]` | 7.75 | 11.58 | 0.67 | 1.32 |
| operator | `add3` | bf16 | `[torch.Size([1, 7168]), torch.Size([1, 7168]), torch.Size([1, 7168])]` | 7.84 | 11.53 | 0.68 | 1.57 |
| operator | `add3` | bf16 | `[torch.Size([8, 2048]), torch.Size([8, 2048]), torch.Size([8, 2048])]` | 7.61 | 11.58 | 0.66 | 1.34 |
| operator | `add3` | bf16 | `[torch.Size([8, 4096]), torch.Size([8, 4096]), torch.Size([8, 4096])]` | 7.71 | 11.73 | 0.66 | 1.34 |
| operator | `add3` | bf16 | `[torch.Size([8, 7168]), torch.Size([8, 7168]), torch.Size([8, 7168])]` | 7.72 | 11.48 | 0.67 | 1.35 |
| operator | `add3` | bf16 | `[torch.Size([64, 2048]), torch.Size([64, 2048]), torch.Size([64, 2048])]` | 8.63 | 11.45 | 0.75 | 1.39 |
| operator | `add3` | bf16 | `[torch.Size([64, 4096]), torch.Size([64, 4096]), torch.Size([64, 4096])]` | 7.81 | 11.57 | 0.68 | 1.36 |
| operator | `add3` | bf16 | `[torch.Size([64, 7168]), torch.Size([64, 7168]), torch.Size([64, 7168])]` | 7.70 | 11.54 | 0.67 | 1.37 |
| operator | `add3` | bf16 | `[torch.Size([512, 2048]), torch.Size([512, 2048]), torch.Size([512, 2048])]` | 7.63 | 11.50 | 0.66 | 1.47 |
| operator | `add3` | bf16 | `[torch.Size([512, 4096]), torch.Size([512, 4096]), torch.Size([512, 4096])]` | 7.57 | 11.46 | 0.66 | 1.49 |
| operator | `add3` | bf16 | `[torch.Size([512, 7168]), torch.Size([512, 7168]), torch.Size([512, 7168])]` | 7.75 | 11.44 | 0.68 | 1.44 |
| operator | `add_constant` | int32 | `[torch.Size([4096]), 42]` | 3.83 | 8.93 | 0.43 | 1.00 |
| operator | `add_constant` | int32 | `[torch.Size([65536]), 42]` | 4.12 | 9.05 | 0.46 | 1.00 |
| operator | `add_constant` | int32 | `[torch.Size([1048576]), 42]` | 4.19 | 9.08 | 0.46 | 1.01 |
| operator | `add_constant` | int32 | `[torch.Size([16777216]), 42]` | 19.51 | 21.83 | 0.89 | 1.05 |
| operator | `chunk_local_cumsum_scalar` | bf16 | `[torch.Size([2, 48, 8]), 16, False, None]` | 9.66 | 10.42 | 0.93 | 1.67 |
| operator | `chunk_local_cumsum_scalar` | bf16 | `[torch.Size([3, 64, 16]), 32, False, None]` | 9.54 | 10.49 | 0.91 | 2.22 |
| operator | `clamp_position` | bf16 | `[torch.Size([1])]` | 8.11 | 9.46 | 0.86 | 1.35 |
| operator | `clamp_position` | bf16 | `[torch.Size([8])]` | 8.20 | 9.65 | 0.85 | 1.32 |
| operator | `clamp_position` | bf16 | `[torch.Size([64])]` | 8.26 | 9.64 | 0.86 | 1.33 |
| operator | `clamp_position` | bf16 | `[torch.Size([512])]` | 8.11 | 9.70 | 0.84 | 1.35 |
| operator | `clamp_position` | bf16 | `[torch.Size([4096])]` | 8.18 | 9.70 | 0.84 | 1.32 |
| operator | `clamp_position` | bf16 | `[torch.Size([16384])]` | 8.33 | 9.72 | 0.86 | 1.32 |
| operator | `concat_and_cast_mha_k` | bf16 | `[torch.Size([1, 32, 192]), torch.Size([1, 32, 128]), torch.Size([1, 1, 64])]` | 6.57 | 13.25 | 0.50 | 1.46 |
| operator | `concat_and_cast_mha_k` | bf16 | `[torch.Size([8, 32, 192]), torch.Size([8, 32, 128]), torch.Size([8, 1, 64])]` | 5.91 | 13.35 | 0.44 | 1.51 |
| operator | `concat_and_cast_mha_k` | bf16 | `[torch.Size([64, 32, 192]), torch.Size([64, 32, 128]), torch.Size([64, 1, 64])]` | 6.03 | 13.35 | 0.45 | 1.61 |
| operator | `concat_and_cast_mha_k` | bf16 | `[torch.Size([512, 32, 192]), torch.Size([512, 32, 128]), torch.Size([512, 1, 64])]` | 8.78 | 13.38 | 0.66 | 1.81 |
| operator | `concat_mla_absorb_q` | bf16 | `[torch.Size([1, 128, 512]), torch.Size([1, 128, 64])]` | 4.89 | 11.02 | 0.44 | 1.40 |
| operator | `concat_mla_absorb_q` | bf16 | `[torch.Size([8, 128, 512]), torch.Size([8, 128, 64])]` | 4.46 | 10.91 | 0.41 | 1.48 |
| operator | `concat_mla_absorb_q` | bf16 | `[torch.Size([64, 128, 512]), torch.Size([64, 128, 64])]` | 7.94 | 10.89 | 0.73 | 1.76 |
| operator | `concat_mla_k` | bf16 | `[torch.Size([1, 128, 192]), torch.Size([1, 128, 128]), torch.Size([1, 1, 64])]` | 6.58 | 15.96 | 0.41 | 1.52 |
| operator | `concat_mla_k` | bf16 | `[torch.Size([8, 128, 192]), torch.Size([8, 128, 128]), torch.Size([8, 1, 64])]` | 5.90 | 16.06 | 0.37 | 1.61 |
| operator | `concat_mla_k` | bf16 | `[torch.Size([64, 128, 192]), torch.Size([64, 128, 128]), torch.Size([64, 1, 64])]` | 6.02 | 16.18 | 0.37 | 1.67 |
| operator | `draft_topk1` | fp32 | `[torch.Size([1, 151936]), torch.Size([1]), torch.Size([1, 4]), 0]` | 25.11 | 37.75 | 0.67 | 1.88 |
| operator | `draft_topk1` | fp32 | `[torch.Size([1, 32000]), torch.Size([1]), None, 0]` | 14.07 | 21.74 | 0.65 | 1.54 |
| operator | `draft_topk1` | fp32 | `[torch.Size([37, 12000]), torch.Size([37]), torch.Size([37, 4]), 2]` | 22.24 | 23.72 | 0.94 | 2.42 |
| operator | `draft_topk1` | fp32 | `[torch.Size([129, 8692]), torch.Size([129]), None, 0]` | 13.55 | 21.85 | 0.62 | 1.88 |
| operator | `fused_moe_router_cudacore` | bf16 | `[torch.Size([4096, 4096]), torch.Size([256, 4096]), 8, 0.0, None]` | 163.5 | 334.2 | 0.49 | 0.47 |
| operator | `fused_moe_router_tensorcore` | bf16 | `[torch.Size([1, 4096]), torch.Size([256, 4096]), 2, 0.0, None]` | 49.03 | 80.53 | 0.61 | 4.01 |
| operator | `fused_pack_qkv` | bf16 | `[torch.Size([1, 8, 16, 128]), torch.Size([1, 8, 16, 128]), torch.Size([1, 8, 16, 128]), torch.Size([4])]` | 17.25 | 26.30 | 0.66 | 1.67 |
| operator | `fused_pack_qkv` | bf16 | `[torch.Size([1, 128, 16, 128]), torch.Size([1, 128, 16, 128]), torch.Size([1, 128, 16, 128]), torch.Size([76])]` | 16.91 | 18.14 | 0.93 | 1.74 |
| operator | `fused_pack_qkv` | bf16 | `[torch.Size([1, 1024, 16, 128]), torch.Size([1, 1024, 16, 128]), torch.Size([1, 1024, 16, 128]), torch.Size([614])]` | 16.94 | 18.34 | 0.92 | 1.32 |
| operator | `gather_spec_extras` | bf16 | `[torch.Size([1]), torch.Size([4096, 8]), torch.Size([4096, 8]), torch.Size([4096]), torch.Size([4096, 7168])]` | 19.18 | 24.89 | 0.77 | 2.54 |
| operator | `gather_spec_extras` | bf16 | `[torch.Size([8]), torch.Size([4096, 8]), torch.Size([4096, 8]), torch.Size([4096]), torch.Size([4096, 7168])]` | 19.75 | 24.58 | 0.80 | 2.11 |
| operator | `gather_spec_extras` | bf16 | `[torch.Size([64]), torch.Size([4096, 8]), torch.Size([4096, 8]), torch.Size([4096]), torch.Size([4096, 7168])]` | 20.75 | 24.82 | 0.84 | 2.09 |
| operator | `gather_spec_extras` | bf16 | `[torch.Size([512]), torch.Size([4096, 8]), torch.Size([4096, 8]), torch.Size([4096]), torch.Size([4096, 7168])]` | 19.54 | 24.73 | 0.79 | 1.72 |
| operator | `gather_spec_extras` | bf16 | `[torch.Size([2048]), torch.Size([4096, 8]), torch.Size([4096, 8]), torch.Size([4096]), torch.Size([4096, 7168])]` | 19.65 | 24.69 | 0.80 | 1.09 |
| operator | `gemma_rmsnorm_residual_scalar` | bf16 | `[torch.Size([1, 1024]), torch.Size([1024]), torch.Size([1, 1024]), torch.Size([1]), 1e-06]` | 46.07 | 91.11 | 0.51 | 5.23 |
| operator | `get_mla_kv_buffer` | bf16 | `[torch.Size([65536, 576]), torch.Size([1]), torch.Size([1, 512]), torch.Size([1, 64])]` | 7.87 | 19.01 | 0.41 | 1.07 |
| operator | `get_mla_kv_buffer` | bf16 | `[torch.Size([65536, 576]), torch.Size([8]), torch.Size([8, 512]), torch.Size([8, 64])]` | 8.33 | 18.85 | 0.44 | 1.00 |
| operator | `get_mla_kv_buffer` | bf16 | `[torch.Size([65536, 576]), torch.Size([64]), torch.Size([64, 512]), torch.Size([64, 64])]` | 8.93 | 19.12 | 0.47 | 1.03 |
| operator | `get_mla_kv_buffer` | bf16 | `[torch.Size([65536, 576]), torch.Size([512]), torch.Size([512, 512]), torch.Size([512, 64])]` | 8.66 | 19.21 | 0.45 | 1.01 |
| operator | `get_mla_kv_buffer` | bf16 | `[torch.Size([65536, 576]), torch.Size([4096]), torch.Size([4096, 512]), torch.Size([4096, 64])]` | 8.37 | 19.18 | 0.44 | 1.01 |
| operator | `get_mla_kv_buffer` | bf16 | `[torch.Size([65536, 576]), torch.Size([16384]), torch.Size([16384, 512]), torch.Size([16384, 64])]` | 9.22 | 19.37 | 0.48 | 1.33 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | bf16 | `{'pool': None, 'buf': torch.Size([2, 2112]), 'chunk_k': torch.Size([4, 128]), 'chunk_score': torch.Size([4, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1]), 'chunk_src_start': torch.Size([1]), 'n_from_tail': torch.Size([1]), 'tail_logical_base': torch.Size([1]), 'loc': torch.Size([1]), 'write_mask': None}` | 24.97 | 25.19 | 0.99 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | bf16 | `{'pool': None, 'buf': torch.Size([5, 2112]), 'chunk_k': torch.Size([256, 128]), 'chunk_score': torch.Size([256, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([64]), 'chunk_src_start': torch.Size([64]), 'n_from_tail': torch.Size([64]), 'tail_logical_base': torch.Size([64]), 'loc': torch.Size([64]), 'write_mask': None}` | 25.35 | 25.46 | 1.00 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | bf16 | `{'pool': None, 'buf': torch.Size([6, 2112]), 'chunk_k': torch.Size([260, 128]), 'chunk_score': torch.Size([260, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([65]), 'chunk_src_start': torch.Size([65]), 'n_from_tail': torch.Size([65]), 'tail_logical_base': torch.Size([65]), 'loc': torch.Size([65]), 'write_mask': None}` | 25.50 | 25.62 | 1.00 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | bf16 | `{'pool': None, 'buf': torch.Size([65, 2112]), 'chunk_k': torch.Size([4096, 128]), 'chunk_score': torch.Size([4096, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1024]), 'chunk_src_start': torch.Size([1024]), 'n_from_tail': torch.Size([1024]), 'tail_logical_base': torch.Size([1024]), 'loc': torch.Size([1024]), 'write_mask': None}` | 25.27 | 25.30 | 1.00 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | bf16 | `{'pool': None, 'buf': torch.Size([513, 2112]), 'chunk_k': torch.Size([4096, 128]), 'chunk_score': torch.Size([4096, 128]), 'tail_k': torch.Size([17, 4, 128]), 'tail_score': torch.Size([17, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1024]), 'chunk_src_start': torch.Size([1024]), 'n_from_tail': torch.Size([1024]), 'tail_logical_base': torch.Size([1024]), 'loc': torch.Size([1024]), 'write_mask': None}` | 25.32 | 25.36 | 1.00 | 0.99 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | bf16 | `{'pool': None, 'buf': torch.Size([65, 2112]), 'chunk_k': torch.Size([4048, 128]), 'chunk_score': torch.Size([4048, 128]), 'tail_k': torch.Size([32, 4, 128]), 'tail_score': torch.Size([32, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1024]), 'chunk_src_start': torch.Size([1024]), 'n_from_tail': torch.Size([1024]), 'tail_logical_base': torch.Size([1024]), 'loc': torch.Size([1024]), 'write_mask': None}` | 25.34 | 25.42 | 1.00 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | bf16 | `{'pool': None, 'buf': torch.Size([97, 2112]), 'chunk_k': torch.Size([6132, 128]), 'chunk_score': torch.Size([6132, 128]), 'tail_k': torch.Size([8, 4, 128]), 'tail_score': torch.Size([8, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1536]), 'chunk_src_start': torch.Size([1536]), 'n_from_tail': torch.Size([1536]), 'tail_logical_base': torch.Size([1536]), 'loc': torch.Size([1536]), 'write_mask': None}` | 25.30 | 25.38 | 1.00 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | bf16 | `{'pool': None, 'buf': torch.Size([1025, 2112]), 'chunk_k': torch.Size([8180, 128]), 'chunk_score': torch.Size([8180, 128]), 'tail_k': torch.Size([129, 4, 128]), 'tail_score': torch.Size([129, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([2048]), 'chunk_src_start': torch.Size([2048]), 'n_from_tail': torch.Size([2048]), 'tail_logical_base': torch.Size([2048]), 'loc': torch.Size([2048]), 'write_mask': None}` | 25.33 | 25.35 | 1.00 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | bf16 | `{'pool': None, 'buf': torch.Size([257, 2112]), 'chunk_k': torch.Size([16384, 128]), 'chunk_score': torch.Size([16384, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([4096]), 'chunk_src_start': torch.Size([4096]), 'n_from_tail': torch.Size([4096]), 'tail_logical_base': torch.Size([4096]), 'loc': torch.Size([4096]), 'write_mask': None}` | 25.21 | 25.43 | 0.99 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | bf16 | `{'pool': None, 'buf': torch.Size([257, 2112]), 'chunk_k': torch.Size([16360, 128]), 'chunk_score': torch.Size([16360, 128]), 'tail_k': torch.Size([16, 4, 128]), 'tail_score': torch.Size([16, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([4096]), 'chunk_src_start': torch.Size([4096]), 'n_from_tail': torch.Size([4096]), 'tail_logical_base': torch.Size([4096]), 'loc': torch.Size([4096]), 'write_mask': None}` | 25.13 | 25.41 | 0.99 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | bf16 | `{'pool': None, 'buf': torch.Size([513, 2112]), 'chunk_k': torch.Size([32768, 128]), 'chunk_score': torch.Size([32768, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([8192]), 'chunk_src_start': torch.Size([8192]), 'n_from_tail': torch.Size([8192]), 'tail_logical_base': torch.Size([8192]), 'loc': torch.Size([8192]), 'write_mask': None}` | 25.16 | 25.50 | 0.99 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | bf16 | `{'pool': None, 'buf': torch.Size([3, 2112]), 'chunk_k': torch.Size([68, 128]), 'chunk_score': torch.Size([68, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([17]), 'chunk_src_start': torch.Size([17]), 'n_from_tail': torch.Size([17]), 'tail_logical_base': torch.Size([17]), 'loc': torch.Size([17]), 'write_mask': None}` | 25.41 | 25.43 | 1.00 | 0.99 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | bf16 | `{'pool': None, 'buf': torch.Size([18, 2112]), 'chunk_k': torch.Size([1016, 128]), 'chunk_score': torch.Size([1016, 128]), 'tail_k': torch.Size([8, 4, 128]), 'tail_score': torch.Size([8, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([257]), 'chunk_src_start': torch.Size([257]), 'n_from_tail': torch.Size([257]), 'tail_logical_base': torch.Size([257]), 'loc': torch.Size([257]), 'write_mask': None}` | 25.34 | 25.40 | 1.00 | 1.02 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp16 | `{'pool': None, 'buf': torch.Size([2, 2112]), 'chunk_k': torch.Size([4, 128]), 'chunk_score': torch.Size([4, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1]), 'chunk_src_start': torch.Size([1]), 'n_from_tail': torch.Size([1]), 'tail_logical_base': torch.Size([1]), 'loc': torch.Size([1]), 'write_mask': None}` | 25.23 | 25.47 | 0.99 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp16 | `{'pool': None, 'buf': torch.Size([2, 2112]), 'chunk_k': torch.Size([1, 128]), 'chunk_score': torch.Size([1, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1]), 'chunk_src_start': torch.Size([1]), 'n_from_tail': torch.Size([1]), 'tail_logical_base': torch.Size([1]), 'loc': torch.Size([1]), 'write_mask': None}` | 25.33 | 25.40 | 1.00 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp16 | `{'pool': None, 'buf': torch.Size([5, 2112]), 'chunk_k': torch.Size([256, 128]), 'chunk_score': torch.Size([256, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([64]), 'chunk_src_start': torch.Size([64]), 'n_from_tail': torch.Size([64]), 'tail_logical_base': torch.Size([64]), 'loc': torch.Size([64]), 'write_mask': None}` | 25.41 | 25.66 | 0.99 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp16 | `{'pool': None, 'buf': torch.Size([66, 2112]), 'chunk_k': torch.Size([161, 128]), 'chunk_score': torch.Size([161, 128]), 'tail_k': torch.Size([65, 4, 128]), 'tail_score': torch.Size([65, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([65]), 'chunk_src_start': torch.Size([65]), 'n_from_tail': torch.Size([65]), 'tail_logical_base': torch.Size([65]), 'loc': torch.Size([65]), 'write_mask': None}` | 25.44 | 25.44 | 1.00 | 1.01 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp16 | `{'pool': None, 'buf': torch.Size([37, 2112]), 'chunk_k': torch.Size([2036, 128]), 'chunk_score': torch.Size([2036, 128]), 'tail_k': torch.Size([8, 4, 128]), 'tail_score': torch.Size([8, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([512]), 'chunk_src_start': torch.Size([512]), 'n_from_tail': torch.Size([512]), 'tail_logical_base': torch.Size([512]), 'loc': torch.Size([512]), 'write_mask': None}` | 25.40 | 25.49 | 1.00 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp16 | `{'pool': None, 'buf': torch.Size([289, 2112]), 'chunk_k': torch.Size([2036, 128]), 'chunk_score': torch.Size([2036, 128]), 'tail_k': torch.Size([129, 4, 128]), 'tail_score': torch.Size([129, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([512]), 'chunk_src_start': torch.Size([512]), 'n_from_tail': torch.Size([512]), 'tail_logical_base': torch.Size([512]), 'loc': torch.Size([512]), 'write_mask': None}` | 25.41 | 25.60 | 0.99 | 1.02 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp16 | `{'pool': None, 'buf': torch.Size([513, 2112]), 'chunk_k': torch.Size([4096, 128]), 'chunk_score': torch.Size([4096, 128]), 'tail_k': torch.Size([17, 4, 128]), 'tail_score': torch.Size([17, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1024]), 'chunk_src_start': torch.Size([1024]), 'n_from_tail': torch.Size([1024]), 'tail_logical_base': torch.Size([1024]), 'loc': torch.Size([1024]), 'write_mask': None}` | 25.57 | 25.72 | 0.99 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp16 | `{'pool': None, 'buf': torch.Size([97, 2112]), 'chunk_k': torch.Size([6132, 128]), 'chunk_score': torch.Size([6132, 128]), 'tail_k': torch.Size([8, 4, 128]), 'tail_score': torch.Size([8, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1536]), 'chunk_src_start': torch.Size([1536]), 'n_from_tail': torch.Size([1536]), 'tail_logical_base': torch.Size([1536]), 'loc': torch.Size([1536]), 'write_mask': None}` | 25.59 | 25.68 | 1.00 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp16 | `{'pool': None, 'buf': torch.Size([1025, 2112]), 'chunk_k': torch.Size([8180, 128]), 'chunk_score': torch.Size([8180, 128]), 'tail_k': torch.Size([129, 4, 128]), 'tail_score': torch.Size([129, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([2048]), 'chunk_src_start': torch.Size([2048]), 'n_from_tail': torch.Size([2048]), 'tail_logical_base': torch.Size([2048]), 'loc': torch.Size([2048]), 'write_mask': None}` | 25.60 | 25.65 | 1.00 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp16 | `{'pool': None, 'buf': torch.Size([257, 2112]), 'chunk_k': torch.Size([16384, 128]), 'chunk_score': torch.Size([16384, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([4096]), 'chunk_src_start': torch.Size([4096]), 'n_from_tail': torch.Size([4096]), 'tail_logical_base': torch.Size([4096]), 'loc': torch.Size([4096]), 'write_mask': None}` | 25.40 | 25.56 | 0.99 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp16 | `{'pool': None, 'buf': torch.Size([257, 2112]), 'chunk_k': torch.Size([16360, 128]), 'chunk_score': torch.Size([16360, 128]), 'tail_k': torch.Size([16, 4, 128]), 'tail_score': torch.Size([16, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([4096]), 'chunk_src_start': torch.Size([4096]), 'n_from_tail': torch.Size([4096]), 'tail_logical_base': torch.Size([4096]), 'loc': torch.Size([4096]), 'write_mask': None}` | 25.38 | 25.51 | 0.99 | 1.05 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp16 | `{'pool': None, 'buf': torch.Size([513, 2112]), 'chunk_k': torch.Size([32768, 128]), 'chunk_score': torch.Size([32768, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([8192]), 'chunk_src_start': torch.Size([8192]), 'n_from_tail': torch.Size([8192]), 'tail_logical_base': torch.Size([8192]), 'loc': torch.Size([8192]), 'write_mask': None}` | 25.23 | 25.54 | 0.99 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp16 | `{'pool': None, 'buf': torch.Size([3, 2112]), 'chunk_k': torch.Size([128, 128]), 'chunk_score': torch.Size([128, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([32]), 'chunk_src_start': torch.Size([32]), 'n_from_tail': torch.Size([32]), 'tail_logical_base': torch.Size([32]), 'loc': torch.Size([32]), 'write_mask': None}` | 25.43 | 25.51 | 1.00 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp16 | `{'pool': None, 'buf': torch.Size([5, 2112]), 'chunk_k': torch.Size([122, 128]), 'chunk_score': torch.Size([122, 128]), 'tail_k': torch.Size([4, 4, 128]), 'tail_score': torch.Size([4, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([32]), 'chunk_src_start': torch.Size([32]), 'n_from_tail': torch.Size([32]), 'tail_logical_base': torch.Size([32]), 'loc': torch.Size([32]), 'write_mask': None}` | 25.49 | 25.51 | 1.00 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp16 | `{'pool': None, 'buf': torch.Size([18, 2112]), 'chunk_k': torch.Size([1016, 128]), 'chunk_score': torch.Size([1016, 128]), 'tail_k': torch.Size([8, 4, 128]), 'tail_score': torch.Size([8, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([257]), 'chunk_src_start': torch.Size([257]), 'n_from_tail': torch.Size([257]), 'tail_logical_base': torch.Size([257]), 'loc': torch.Size([257]), 'write_mask': None}` | 25.39 | 25.48 | 1.00 | 1.01 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp32 | `{'pool': None, 'buf': torch.Size([2, 2112]), 'chunk_k': torch.Size([4, 128]), 'chunk_score': torch.Size([4, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1]), 'chunk_src_start': torch.Size([1]), 'n_from_tail': torch.Size([1]), 'tail_logical_base': torch.Size([1]), 'loc': torch.Size([1]), 'write_mask': None}` | 25.25 | 25.54 | 0.99 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp32 | `{'pool': None, 'buf': torch.Size([2, 2112]), 'chunk_k': torch.Size([1, 128]), 'chunk_score': torch.Size([1, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1]), 'chunk_src_start': torch.Size([1]), 'n_from_tail': torch.Size([1]), 'tail_logical_base': torch.Size([1]), 'loc': torch.Size([1]), 'write_mask': None}` | 25.37 | 25.55 | 0.99 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp32 | `{'pool': None, 'buf': torch.Size([5, 2112]), 'chunk_k': torch.Size([256, 128]), 'chunk_score': torch.Size([256, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([64]), 'chunk_src_start': torch.Size([64]), 'n_from_tail': torch.Size([64]), 'tail_logical_base': torch.Size([64]), 'loc': torch.Size([64]), 'write_mask': None}` | 25.41 | 25.72 | 0.99 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp32 | `{'pool': None, 'buf': torch.Size([6, 2112]), 'chunk_k': torch.Size([260, 128]), 'chunk_score': torch.Size([260, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([65]), 'chunk_src_start': torch.Size([65]), 'n_from_tail': torch.Size([65]), 'tail_logical_base': torch.Size([65]), 'loc': torch.Size([65]), 'write_mask': None}` | 25.62 | 25.79 | 0.99 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp32 | `{'pool': None, 'buf': torch.Size([66, 2112]), 'chunk_k': torch.Size([161, 128]), 'chunk_score': torch.Size([161, 128]), 'tail_k': torch.Size([65, 4, 128]), 'tail_score': torch.Size([65, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([65]), 'chunk_src_start': torch.Size([65]), 'n_from_tail': torch.Size([65]), 'tail_logical_base': torch.Size([65]), 'loc': torch.Size([65]), 'write_mask': None}` | 25.50 | 25.66 | 0.99 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp32 | `{'pool': None, 'buf': torch.Size([289, 2112]), 'chunk_k': torch.Size([2036, 128]), 'chunk_score': torch.Size([2036, 128]), 'tail_k': torch.Size([129, 4, 128]), 'tail_score': torch.Size([129, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([512]), 'chunk_src_start': torch.Size([512]), 'n_from_tail': torch.Size([512]), 'tail_logical_base': torch.Size([512]), 'loc': torch.Size([512]), 'write_mask': None}` | 25.63 | 25.68 | 1.00 | 1.01 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp32 | `{'pool': None, 'buf': torch.Size([65, 2112]), 'chunk_k': torch.Size([4096, 128]), 'chunk_score': torch.Size([4096, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1024]), 'chunk_src_start': torch.Size([1024]), 'n_from_tail': torch.Size([1024]), 'tail_logical_base': torch.Size([1024]), 'loc': torch.Size([1024]), 'write_mask': None}` | 25.43 | 25.45 | 1.00 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp32 | `{'pool': None, 'buf': torch.Size([513, 2112]), 'chunk_k': torch.Size([4096, 128]), 'chunk_score': torch.Size([4096, 128]), 'tail_k': torch.Size([17, 4, 128]), 'tail_score': torch.Size([17, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1024]), 'chunk_src_start': torch.Size([1024]), 'n_from_tail': torch.Size([1024]), 'tail_logical_base': torch.Size([1024]), 'loc': torch.Size([1024]), 'write_mask': None}` | 25.55 | 25.62 | 1.00 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp32 | `{'pool': None, 'buf': torch.Size([65, 2112]), 'chunk_k': torch.Size([4048, 128]), 'chunk_score': torch.Size([4048, 128]), 'tail_k': torch.Size([32, 4, 128]), 'tail_score': torch.Size([32, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1024]), 'chunk_src_start': torch.Size([1024]), 'n_from_tail': torch.Size([1024]), 'tail_logical_base': torch.Size([1024]), 'loc': torch.Size([1024]), 'write_mask': None}` | 25.45 | 25.51 | 1.00 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp32 | `{'pool': None, 'buf': torch.Size([97, 2112]), 'chunk_k': torch.Size([6132, 128]), 'chunk_score': torch.Size([6132, 128]), 'tail_k': torch.Size([8, 4, 128]), 'tail_score': torch.Size([8, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1536]), 'chunk_src_start': torch.Size([1536]), 'n_from_tail': torch.Size([1536]), 'tail_logical_base': torch.Size([1536]), 'loc': torch.Size([1536]), 'write_mask': None}` | 25.58 | 25.60 | 1.00 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp32 | `{'pool': None, 'buf': torch.Size([1025, 2112]), 'chunk_k': torch.Size([8180, 128]), 'chunk_score': torch.Size([8180, 128]), 'tail_k': torch.Size([129, 4, 128]), 'tail_score': torch.Size([129, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([2048]), 'chunk_src_start': torch.Size([2048]), 'n_from_tail': torch.Size([2048]), 'tail_logical_base': torch.Size([2048]), 'loc': torch.Size([2048]), 'write_mask': None}` | 25.48 | 25.55 | 1.00 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp32 | `{'pool': None, 'buf': torch.Size([257, 2112]), 'chunk_k': torch.Size([16384, 128]), 'chunk_score': torch.Size([16384, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([4096]), 'chunk_src_start': torch.Size([4096]), 'n_from_tail': torch.Size([4096]), 'tail_logical_base': torch.Size([4096]), 'loc': torch.Size([4096]), 'write_mask': None}` | 25.37 | 25.60 | 0.99 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp32 | `{'pool': None, 'buf': torch.Size([257, 2112]), 'chunk_k': torch.Size([16360, 128]), 'chunk_score': torch.Size([16360, 128]), 'tail_k': torch.Size([16, 4, 128]), 'tail_score': torch.Size([16, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([4096]), 'chunk_src_start': torch.Size([4096]), 'n_from_tail': torch.Size([4096]), 'tail_logical_base': torch.Size([4096]), 'loc': torch.Size([4096]), 'write_mask': None}` | 25.49 | 25.71 | 0.99 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp32 | `{'pool': None, 'buf': torch.Size([513, 2112]), 'chunk_k': torch.Size([32768, 128]), 'chunk_score': torch.Size([32768, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([8192]), 'chunk_src_start': torch.Size([8192]), 'n_from_tail': torch.Size([8192]), 'tail_logical_base': torch.Size([8192]), 'loc': torch.Size([8192]), 'write_mask': None}` | 25.10 | 25.45 | 0.99 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp32 | `{'pool': None, 'buf': torch.Size([3, 2112]), 'chunk_k': torch.Size([68, 128]), 'chunk_score': torch.Size([68, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([17]), 'chunk_src_start': torch.Size([17]), 'n_from_tail': torch.Size([17]), 'tail_logical_base': torch.Size([17]), 'loc': torch.Size([17]), 'write_mask': None}` | 25.22 | 25.36 | 0.99 | 1.00 |
| operator | `kpool_assemble_softmax_rotate_write_cache` | fp32 | `{'pool': None, 'buf': torch.Size([3, 2112]), 'chunk_k': torch.Size([128, 128]), 'chunk_score': torch.Size([128, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([32]), 'chunk_src_start': torch.Size([32]), 'n_from_tail': torch.Size([32]), 'tail_logical_base': torch.Size([32]), 'loc': torch.Size([32]), 'write_mask': None}` | 25.42 | 25.46 | 1.00 | 1.00 |
| operator | `normalize_and_patchify` | fp32 | `[torch.Size([1, 3, 448, 448]), torch.Size([3, 1, 1]), torch.Size([3, 1, 1]), 14, 448, 448]` | 10.98 | 95.70 | 0.11 | 2.03 |
| operator | `pack_qkv_destination_major` | bf16 | `[torch.Size([64, 32, 128]), torch.Size([64, 32, 128]), torch.Size([64, 32, 128]), 8, None]` | 9.74 | 12.82 | 0.76 | 1.72 |
| operator | `per_tensor_quant_mla_fp8` | bf16 | `{'x': torch.Size([1, 1, 512]), 'eps': 1e-12}` | 35.73 | 91.95 | 0.39 | 3.94 |
| operator | `qsa_sparse_paged_attention` | bf16 | `[torch.Size([7, 3, 256]), torch.Size([14336, 1, 1, 256]), torch.Size([14336, 1, 1, 256]), torch.Size([7, 2048]), torch.Size([7, 2048]), torch.Size([7]), 0.0625, None, torch.Size([7, 3, 256])]` | 269.7 | 564.4 | 0.48 | 0.50 |
| operator | `qwen4_hc_gate_reduce` | bf16 | `[torch.Size([1, 10240]), torch.Size([1, 10240]), 4]` | 13.25 | 14.09 | 0.94 | 2.03 |
| operator | `qwen4_hc_gate_reduce` | bf16 | `[torch.Size([7, 10240]), torch.Size([7, 10240]), 4]` | 12.36 | 13.87 | 0.89 | 2.03 |
| operator | `qwen4_hc_gate_reduce` | bf16 | `[torch.Size([64, 10240]), torch.Size([64, 10240]), 4]` | 12.16 | 13.95 | 0.87 | 2.12 |
| operator | `qwen4_hc_inject_combine` | bf16 | `[torch.Size([16384, 4]), torch.Size([16384, 2560]), torch.Size([16384, 10240]), 4]` | 382.9 | 433.0 | 0.88 | 0.82 |
| operator | `qwen4_hc_scale_silu` | bf16 | `[torch.Size([1, 320]), 4]` | 7.70 | 10.72 | 0.72 | 1.44 |
| operator | `qwen4_hc_scale_silu` | bf16 | `[torch.Size([7, 320]), 4]` | 7.91 | 10.89 | 0.73 | 1.35 |
| operator | `qwen4_hc_scale_silu` | bf16 | `[torch.Size([64, 320]), 4]` | 8.02 | 10.91 | 0.73 | 1.38 |
| operator | `qwen4_hc_scale_silu` | bf16 | `[torch.Size([1024, 320]), 4]` | 8.08 | 10.97 | 0.74 | 1.44 |
| operator | `tiny_n_gemm` | bf16 | `[torch.Size([2, 7168]), torch.Size([512, 7168]), torch.bfloat16]` | 25.71 | 28.88 | 0.89 | 2.26 |
| operator | `tiny_n_gemm` | bf16 | `[torch.Size([4, 7168]), torch.Size([512, 7168]), torch.bfloat16]` | 25.36 | 28.79 | 0.88 | 2.23 |
| operator | `tiny_n_gemm` | bf16 | `[torch.Size([8, 7168]), torch.Size([512, 7168]), torch.bfloat16]` | 25.46 | 28.46 | 0.89 | 2.17 |
| operator | `tiny_n_gemm` | bf16 | `[torch.Size([16, 7168]), torch.Size([512, 7168]), torch.bfloat16]` | 25.40 | 28.82 | 0.88 | 2.15 |
| operator | `tma_align_input_scale` | bf16 | `[torch.Size([1, 56])]` | 0.05 | 0.08 | 0.68 | 1.00 |
| operator | `tma_align_input_scale` | bf16 | `[torch.Size([8, 56])]` | 0.05 | 0.08 | 0.62 | 1.00 |
| operator | `tma_align_input_scale` | bf16 | `[torch.Size([64, 56])]` | 0.05 | 0.08 | 0.62 | 1.00 |
| operator | `tma_align_input_scale` | bf16 | `[torch.Size([512, 56])]` | 0.05 | 0.08 | 0.57 | 1.00 |
| operator | `tma_align_input_scale` | bf16 | `[torch.Size([4096, 56])]` | 0.05 | 0.08 | 0.62 | 1.00 |
| operator | `tma_align_input_scale` | bf16 | `[torch.Size([16384, 56])]` | 0.05 | 0.08 | 0.61 | 1.00 |
| operator | `top_p_renorm` | fp32 | `[torch.Size([1, 131072]), 0.9]` | 101.2 | 159.6 | 0.63 | 0.68 |
| operator | `triton_scaled_mm` | fp8 | `{'input': torch.Size([32, 32]), 'weight': torch.Size([32, 32]), 'scale_a': torch.Size([32, 1]), 'scale_b': torch.Size([32, 1]), 'out_dtype': torch.float16}` | 38.18 | 42.68 | 0.89 | 1.12 |
| operator | `triton_scaled_mm` | fp8 | `{'input': torch.Size([17, 64]), 'weight': torch.Size([64, 96]), 'scale_a': torch.Size([17, 1]), 'scale_b': torch.Size([96, 1]), 'out_dtype': torch.float16}` | 35.95 | 42.51 | 0.85 | 1.21 |
| operator | `wide_row_softmax` | fp32 | `[torch.Size([1, 32000]), None, torch.Size([1, 32000])]` | 26.73 | 32.96 | 0.81 | 2.58 |
| operator | `wide_row_softmax` | fp32 | `[torch.Size([4, 32000]), None, torch.Size([4, 32000])]` | 14.41 | 29.58 | 0.49 | 2.62 |
| operator | `wide_row_softmax` | fp32 | `[torch.Size([32, 32000]), None, torch.Size([32, 32000])]` | 16.85 | 29.99 | 0.56 | 2.68 |

## 附录：† 的判定数据

每个 benchmark 形状在 `torch.profiler` 下跑一次参考实现，统计 GPU kernel 数和主机同步次数（基线 2 次是 profiler 自身的同步）。判定条件见 MI355_testing.md「† 的判定」。

| 算子 | 参考实现 kernel 数（最少 – 最多） | 主机同步次数（最多） | 判定依据 | W7900D 也标 † |
|---|---:|---:|---|---|
| `causal_conv1d_fn` | 22 – 705 | 66 | 主机同步 + Python 循环 | 是 |
| `causal_conv1d_update` | 13 – 38 | 2 | Python 循环 | 是 |
| `chain_speculative_sampling` | 17 – 58764 | 62607 | 主机同步 + Python 循环 | 是 |
| `chunk_gated_delta_rule_fwd` | 98352 – 2307175 | 2 | Python 循环 |  |
| `chunk_kda_scaled_dot_kkt` | 22 – 1093 | 2 | Python 循环 |  |
| `chunk_state_varlen` | 65 – 16385 | 66 | 主机同步 + Python 循环 | 是 |
| `chunked_embedding_lora_a` | 5 – 33 | 34 | 主机同步 + Python 循环 | 是 |
| `chunked_sgmv_expand` | 11 – 122 | 74 | 主机同步 + Python 循环 | 是 |
| `chunked_sgmv_shrink` | 8 – 57 | 26 | 主机同步 + Python 循环 | 是 |
| `compute_position` | 5 – 1028 | 3074 | 主机同步 + Python 循环 |  |
| `context_attention` | 16 – 1024 | 130 | 主机同步 + Python 循环 | 是 |
| `create_chunked_prefix_cache_kv_indices` | 0 – 0 | 514 | 主机同步 |  |
| `create_flashinfer_kv_indices` | 0 – 0 | 386 | 主机同步 |  |
| `create_flashmla_kv_indices` | 1 – 128 | 258 | 主机同步 + Python 循环 |  |
| `decode_attention` | 13 – 53248 | 8194 | 主机同步 + Python 循环 | 是 |
| `decode_grouped_attention` | 13 – 53248 | 8194 | 主机同步 + Python 循环 | 是 |
| `embedding_lora_a` | 5 – 33 | 34 | 主机同步 + Python 循环 | 是 |
| `ep_scatter` | 557 – 32813 | 98330 | 主机同步 + Python 循环 |  |
| `extend_attention` | 23 – 5886 | 1026 | 主机同步 + Python 循环 | 是 |
| `fixup_zero_kv` | 5 – 1307 | 1306 | 主机同步 + Python 循环 |  |
| `fp8_per_token_to_per_tensor_quant` | 23 – 163 | 34 | 主机同步 + Python 循环 |  |
| `fused_moe` | 78 – 830 | 2 | Python 循环 |  |
| `fused_moe_dispatch_index` | 1 – 1 | 5 | 主机同步 |  |
| `fused_moe_gemm` | 10 – 32770 | 8194 | 主机同步 + Python 循环 | 是 |
| `fused_recurrent_gated_delta_rule` | 400 – 786448 | 2 | Python 循环 |  |
| `fused_recurrent_gated_delta_rule_packed_decode` | 993 – 507905 | 514 | 主机同步 + Python 循环 |  |
| `fused_recurrent_kda` | 775 – 3079 | 2 | Python 循环 |  |
| `gate_up_lora_b` | 17 – 122 | 42 | 主机同步 + Python 循环 | 是 |
| `grouped_gemm` | 33 – 129 | 3 | Python 循环 |  |
| `interleaved_rope` | 29 – 29 | 6 | 主机同步 |  |
| `kda_prologue` | 95 – 95 | 9 | 主机同步 |  |
| `linear_decode_forward` | 7 – 1282 | 258 | 主机同步 + Python 循环 |  |
| `moe_align_block_size` | 1298 – 2050 | 258 | 主机同步 |  |
| `moe_align_single_token` | 4 – 6 | 18 | 主机同步 |  |
| `pad_draft_extend_query` | 0 – 0 | 2050 | 主机同步 |  |
| `per_group_transpose` | 8 – 8 | 18 | 主机同步 | 是 |
| `pre_reorder_cutlass` | 17 – 17 | 5 | 主机同步 |  |
| `qkv_lora_b` | 23 – 170 | 90 | 主机同步 + Python 循环 | 是 |
| `qsa_compress_norm_mrope_store_groups` | 42 – 41985 | 7170 | 主机同步 + Python 循环 |  |
| `qsa_store_kv_cache_rows` | 23 – 23 | 5 | 主机同步 |  |
| `qwen4_qsa_topk` | 1 – 1 | 25655 | 主机同步 |  |
| `recompute_w_u` | 18 – 1152 | 2 | Python 循环 |  |
| `reshape_and_cache_flash` | 22 – 22 | 5 | 主机同步 |  |
| `sgemm_lora_a` | 8 – 57 | 26 | 主机同步 + Python 循环 | 是 |
| `sgemm_lora_b` | 11 – 74 | 42 | 主机同步 + Python 循环 | 是 |
| `silu_and_mul_masked` | 19 – 193 | 34 | 主机同步 + Python 循环 | 是 |
| `silu_and_mul_masked_post_per_tensor_quant` | 33 – 257 | 34 | 主机同步 + Python 循环 |  |
| `state_passing` | 6 – 82 | 2 | Python 循环 | 是 |
| `step_a_q` | 2061 – 4121 | 34 | 主机同步 |  |
| `step_a_v` | 1553 – 3105 | 34 | 主机同步 |  |
| `step_b_q` | 2578 – 5154 | 42 | 主机同步 |  |
| `step_b_v` | 3086 – 6170 | 42 | 主机同步 |  |
| `top_k_renorm` | 10 – 44 | 2 | Python 循环 |  |
| `top_p_renorm` | 13 – 55 | 2 | Python 循环 |  |
| `unpad_draft_extend_output` | 0 – 0 | 2050 | 主机同步 |  |
| `w8a8_block_fp8_matmul` | 36 – 7172 | 2 | Python 循环 |  |
| `w8a8_block_int8_matmul` | 36 – 7172 | 2 | Python 循环 | 是 |

## 附录：替换后仍不稳定的点

替换后两遍仍相差超过 5% 的 42 个点，以及第 3 遍与两遍都不接近、没有替换的 10 个点。

| 算子 | dtype | 形状参数 | 不稳定项 | 第 1 遍 (µs) | 第 2 遍 (µs) | 第 3 遍 (µs) | 处理 |
|---|---|---|---|---:|---:|---:|---|
| `absorbed_bmm_concat_cast_q_fp8` | bf16 | `{'q_fp8_pad': torch.Size([16, 8, 576]), 'q_nope': torch.Size([16, 8, 128]), 'w_kc': torch.Size([8, 128, 512]), 'q_rope': torch.Size([16, 8, 64]), 'num_heads': 8}` | 参考实现延迟 | 35.28 | 30.28 | 38.20 | 替换第 2 遍（替换后仍相差超过 5%） |
| `causal_conv1d_fn` | bf16 | `[torch.Size([16, 7]), torch.Size([16, 4]), torch.Size([16]), torch.Size([2]), [7]]` | 参考实现延迟 | 162.2 | 132.8 | 122.0 | 替换第 1 遍（替换后仍相差超过 5%） |
| `causal_conv1d_fn` | bf16 | `[torch.Size([8, 4]), torch.Size([8, 3]), torch.Size([8]), torch.Size([5]), [1, 1, 1, 1]]` | 参考实现延迟 | 475.4 | 438.7 | 412.7 | 替换第 1 遍（替换后仍相差超过 5%） |
| `causal_conv1d_update` | bf16 | `[torch.Size([2, 16]), torch.Size([2, 16, 3]), torch.Size([16, 4]), torch.Size([16])]` | 参考实现延迟 | 37.96 | 42.04 | 48.96 | 未替换（第 3 遍与两遍都不接近） |
| `chain_speculative_sampling` | fp32 | `[torch.Size([64, 4]), torch.Size([64, 4]), torch.Size([64, 3]), torch.Size([64]), torch.Size([64, 4, 32000]), torch.Size([64, 3, 32000]), 256]` | 参考实现延迟 / 算子延迟 | 20749 | 18269 | 19523 | 替换第 2 遍（替换后仍相差超过 5%） |
| `chunk_gated_delta_rule_fwd` | bf16 | `([torch.Size([1, 512, 16, 128]), torch.Size([1, 512, 16, 128]), torch.Size([1, 512, 16, 128]), torch.Size([1, 512, 16]), torch.Size([1, 512, 16]), 0.08838834764831845, None, False, None], {'use_qk_l2norm_in_kernel': True})` | 参考实现延迟 | 623111 | 561200 | 486334 | 未替换（第 3 遍与两遍都不接近） |
| `chunk_gated_delta_rule_fwd` | bf16 | `([torch.Size([2, 2048, 16, 128]), torch.Size([2, 2048, 16, 128]), torch.Size([2, 2048, 16, 128]), torch.Size([2, 2048, 16]), torch.Size([2, 2048, 16]), 0.08838834764831845, None, False, None], {'use_qk_l2norm_in_kernel': True})` | 参考实现延迟 | 3898320 | 4116052 | 4676602 | 未替换（第 3 遍与两遍都不接近） |
| `chunk_gated_delta_rule_fwd` | bf16 | `([torch.Size([4, 4096, 16, 128]), torch.Size([4, 4096, 16, 128]), torch.Size([4, 4096, 16, 128]), torch.Size([4, 4096, 16]), torch.Size([4, 4096, 16]), 0.08838834764831845, None, False, None], {'use_qk_l2norm_in_kernel': True})` | 参考实现延迟 | 16002342 | 19489123 | 17589451 | 替换第 2 遍（替换后仍相差超过 5%） |
| `chunk_state` | bf16 | `[torch.Size([2, 48, 2, 16]), torch.Size([2, 48, 8, 32]), torch.Size([2, 8, 3, 16]), torch.Size([2, 8, 3, 16])]` | 参考实现延迟 | 49.88 | 41.92 | 46.84 | 替换第 2 遍（替换后仍相差超过 5%） |
| `decode_grouped_attention` | bf16 | `[torch.Size([2, 32, 80]), torch.Size([20, 4, 80]), torch.Size([20, 4, 80]), torch.Size([3]), torch.Size([20]), 0.11180339887498948]` | 参考实现延迟 | 303.5 | 260.2 | 278.2 | 替换第 1 遍（替换后仍相差超过 5%） |
| `decode_grouped_attention` | bf16 | `[torch.Size([2, 128, 512]), torch.Size([256, 8, 512]), torch.Size([256, 8, 512]), torch.Size([3]), torch.Size([256]), 0.044194173824159216]` | 参考实现延迟 | 314.6 | 265.9 | 285.3 | 替换第 1 遍（替换后仍相差超过 5%） |
| `deepep_post_reorder` | bf16 | `[torch.Size([512, 7168]), torch.Size([64, 7168]), torch.Size([64, 8]), torch.Size([64, 8]), torch.Size([64, 8]), 8, 7168, 1.0]` | 参考实现延迟 | 371.4 | 412.9 | 439.9 | 替换第 1 遍（替换后仍相差超过 5%） |
| `dequantize_k_cache_fast` | fp8 | `{'quant_k_cache': torch.Size([1, 656]), 'group_size': 128}` | 参考实现延迟 | 44.52 | 33.60 | 47.42 | 替换第 2 遍（替换后仍相差超过 5%） |
| `dequantize_k_cache_paged` | fp8 | `{'quant_k_cache': torch.Size([2048, 1, 656]), 'page_table_1_flattened': torch.Size([128]), 'group_size': 128}` | 参考实现延迟 | 56.56 | 60.80 | 64.44 | 替换第 1 遍（替换后仍相差超过 5%） |
| `ernie45_rope_fused` | bf16 | `[torch.Size([2048, 1024]), torch.Size([2048, 256]), torch.Size([4096, 128]), torch.Size([3, 2048]), [16, 16, 32], 128, 128]` | 参考实现延迟 | 159.2 | 149.4 | 135.7 | 未替换（第 3 遍与两遍都不接近） |
| `fused_dual_residual_rmsnorm` | bf16 | `[torch.Size([1, 4096]), torch.Size([1, 4096]), torch.Size([4096]), torch.Size([4096]), 1e-06]` | 参考实现延迟 | 45.28 | 53.96 | 57.04 | 替换第 1 遍（替换后仍相差超过 5%） |
| `fused_dual_residual_rmsnorm` | bf16 | `[torch.Size([7, 16]), torch.Size([7, 16]), torch.Size([16]), torch.Size([16]), 1e-06]` | 参考实现延迟 | 45.68 | 55.28 | 64.94 | 未替换（第 3 遍与两遍都不接近） |
| `fused_moe_gemm` | bf16 | `[torch.Size([4096, 4096]), torch.Size([8, 4096, 4096]), torch.Size([4096, 2]), torch.Size([4096, 2]), 2]` | 参考实现延迟 | 425132 | 388615 | 367284 | 替换第 1 遍（替换后仍相差超过 5%） |
| `fused_recurrent_gated_delta_rule` | bf16 | `([torch.Size([1, 2048, 16, 128]), torch.Size([1, 2048, 16, 128]), torch.Size([1, 2048, 32, 128]), torch.Size([1, 2048, 32]), torch.Size([1, 2048, 32]), 0.08838834764831845, None, False], {'use_qk_l2norm_in_kernel': True})` | 参考实现延迟 | 3962836 | 4423569 | 4772321 | 替换第 1 遍（替换后仍相差超过 5%） |
| `fused_recurrent_gated_delta_rule` | bf16 | `([torch.Size([256, 1, 16, 128]), torch.Size([256, 1, 16, 128]), torch.Size([256, 1, 32, 128]), torch.Size([256, 1, 32]), torch.Size([256, 1, 32]), 0.08838834764831845, None, False], {'use_qk_l2norm_in_kernel': True})` | 参考实现延迟 | 526475 | 592818 | 651183 | 替换第 1 遍（替换后仍相差超过 5%） |
| `gather_dequant_requant_fp8_paged` | fp8 | `{'quant_k_cache': torch.Size([65536, 1, 656]), 'page_table_1_flattened': torch.Size([128]), 'group_size': 128, 'extra_rows': 128, 'out': torch.Size([256, 1, 576])}` | 参考实现延迟 | 45.56 | 39.84 | 35.96 | 替换第 1 遍（替换后仍相差超过 5%） |
| `merge_state` | bf16 | `[torch.Size([7, 4, 64]), torch.Size([7, 4]), torch.Size([7, 4, 64]), torch.Size([7, 4])]` | 参考实现延迟 | 60.74 | 65.72 | 70.30 | 替换第 1 遍（替换后仍相差超过 5%） |
| `mxfp8_block_scaled_matmul` | fp8 | `{'a': torch.Size([64, 128]), 'a_scale': torch.Size([64, 4]), 'b': torch.Size([128, 128]), 'b_scale': torch.Size([128, 4]), 'output_dtype': torch.bfloat16}` | 参考实现延迟 | 53.22 | 44.28 | 49.44 | 替换第 2 遍（替换后仍相差超过 5%） |
| `mxfp8_block_scaled_matmul` | fp8 | `{'a': torch.Size([130, 256]), 'a_scale': torch.Size([130, 8]), 'b': torch.Size([384, 256]), 'b_scale': torch.Size([384, 8]), 'output_dtype': torch.bfloat16}` | 参考实现延迟 | 53.40 | 44.68 | 49.68 | 替换第 2 遍（替换后仍相差超过 5%） |
| `per_group_transpose` | bf16 | `[torch.Size([8192, 128]), torch.Size([9])]` | 算子延迟 | 18.16 | 23.72 | 19.36 | 替换第 2 遍（替换后仍相差超过 5%） |
| `per_group_transpose` | bf16 | `[torch.Size([8192, 512]), torch.Size([9])]` | 算子延迟 | 20.56 | 25.36 | 23.52 | 替换第 1 遍（替换后仍相差超过 5%） |
| `per_token_group_quant_mla_masked_fp8` | bf16 | `{'x': torch.Size([1, 128, 512]), 'group_size': 128, 'eps': 1e-12}` | 参考实现延迟 | 38.52 | 33.64 | 31.88 | 替换第 1 遍（替换后仍相差超过 5%） |
| `ple_gate_norm` | bf16 | `[torch.Size([7, 4, 2560]), torch.Size([7, 4, 2560]), torch.Size([7, 2560]), torch.Size([10240]), torch.Size([10240]), torch.Size([10240]), 4, 1e-06]` | 参考实现延迟 | 133.7 | 160.3 | 149.2 | 替换第 1 遍（替换后仍相差超过 5%） |
| `post_reorder_cutlass` | bf16 | `[torch.Size([512, 7168]), torch.Size([64, 7168]), torch.Size([64, 8]), torch.Size([64, 8]), torch.Size([64, 8]), 32, 8, 64, 7168, 1.0]` | 参考实现延迟 | 250.8 | 297.6 | 277.9 | 替换第 1 遍（替换后仍相差超过 5%） |
| `quantize_fp4_indexer` | bf16 | `{'x': torch.Size([128, 128])}` | 参考实现延迟 | 245.3 | 207.6 | 227.9 | 替换第 2 遍（替换后仍相差超过 5%） |
| `quantize_fp4_indexer` | bf16 | `{'x': torch.Size([256, 128])}` | 参考实现延迟 | 348.4 | 239.6 | 205.9 | 替换第 1 遍（替换后仍相差超过 5%） |
| `quantize_k_cache_fast_separate` | bf16 | `{'k_nope': torch.Size([256, 512]), 'k_rope': torch.Size([256, 64]), 'group_size': 128}` | 参考实现延迟 | 150.9 | 134.6 | 163.0 | 替换第 2 遍（替换后仍相差超过 5%） |
| `quantize_k_cache_fast_separate` | bf16 | `{'k_nope': torch.Size([4096, 512]), 'k_rope': torch.Size([4096, 64]), 'group_size': 128}` | 参考实现延迟 | 149.1 | 134.0 | 163.7 | 替换第 2 遍（替换后仍相差超过 5%） |
| `silu_and_mul_masked` | bf16 | `[torch.Size([4, 256, 4096]), torch.Size([4])]` | 参考实现延迟 | 167.8 | 182.2 | 233.7 | 未替换（第 3 遍与两遍都不接近） |
| `silu_and_mul_masked_post_per_tensor_quant` | bf16 | `{'input': torch.Size([8, 256, 8192]), 'masked_m': torch.Size([8]), 'scale': torch.Size([1])}` | 参考实现延迟 | 447.3 | 386.5 | 423.6 | 替换第 2 遍（替换后仍相差超过 5%） |
| `silu_and_mul_masked_post_per_tensor_quant` | bf16 | `{'input': torch.Size([32, 256, 8192]), 'masked_m': torch.Size([32]), 'scale': torch.Size([1])}` | 参考实现延迟 | 1948 | 1524 | 1687 | 替换第 1 遍（替换后仍相差超过 5%） |
| `silu_and_mul_masked_post_per_tensor_quant` | bf16 | `{'input': torch.Size([8, 256, 512]), 'masked_m': torch.Size([8]), 'scale': torch.Size([1])}` | 参考实现延迟 | 454.9 | 389.0 | 430.2 | 替换第 2 遍（替换后仍相差超过 5%） |
| `state_passing` | bf16 | `[torch.Size([2, 3, 8, 32]), torch.Size([2, 8, 3, 16]), torch.Size([2, 8, 32])]` | 参考实现延迟 | 65.56 | 46.32 | 55.48 | 替换第 1 遍（替换后仍相差超过 5%） |
| `swiglu_oai_mxfp8_quant` | bf16 | `{'gate_up': torch.Size([8, 24576]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 参考实现延迟 | 71.52 | 62.50 | 78.72 | 替换第 2 遍（替换后仍相差超过 5%） |
| `swiglu_oai_mxfp8_quant` | bf16 | `{'gate_up': torch.Size([64, 2048]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 参考实现延迟 | 72.76 | 62.48 | 76.52 | 替换第 2 遍（替换后仍相差超过 5%） |
| `swiglu_oai_mxfp8_quant` | bf16 | `{'gate_up': torch.Size([64, 8192]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 参考实现延迟 | 72.36 | 62.32 | 78.08 | 替换第 2 遍（替换后仍相差超过 5%） |
| `swiglu_oai_mxfp8_quant` | bf16 | `{'gate_up': torch.Size([512, 2048]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 参考实现延迟 | 70.96 | 61.20 | 76.04 | 替换第 2 遍（替换后仍相差超过 5%） |
| `swiglu_oai_mxfp8_quant` | bf16 | `{'gate_up': torch.Size([333, 2048]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 参考实现延迟 | 62.04 | 71.84 | 80.56 | 替换第 1 遍（替换后仍相差超过 5%） |
| `swiglu_oai_mxfp8_quant` | bf16 | `{'gate_up': torch.Size([256, 1024]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 参考实现延迟 | 63.12 | 71.34 | 77.80 | 替换第 1 遍（替换后仍相差超过 5%） |
| `to_mxfp8` | bf16 | `{'x': torch.Size([1, 1024])}` | 参考实现延迟 | 42.80 | 38.56 | 36.04 | 替换第 1 遍（替换后仍相差超过 5%） |
| `to_mxfp8` | bf16 | `{'x': torch.Size([1, 4096])}` | 参考实现延迟 | 45.12 | 42.44 | 38.00 | 未替换（第 3 遍与两遍都不接近） |
| `to_mxfp8` | bf16 | `{'x': torch.Size([37, 512])}` | 参考实现延迟 | 51.92 | 47.00 | 40.52 | 未替换（第 3 遍与两遍都不接近） |
| `top_k_renorm` | fp32 | `{'probs': torch.Size([2, 7]), 'top_k': 7}` | 参考实现延迟 | 39.84 | 34.76 | 32.12 | 替换第 1 遍（替换后仍相差超过 5%） |
| `triton_sparse_mla_fwd` | fp8 | `{'q_nope': torch.Size([32, 16, 512]), 'q_rope': torch.Size([32, 16, 64]), 'kv': torch.Size([8192, 1, 576]), 'indices': torch.Size([32, 1, 128]), 'sm_scale': 0.041666666666666664, 'd_v': 512}` | 参考实现延迟 / 算子延迟 | 110.6 | 95.48 | 101.4 | 替换第 1 遍（替换后仍相差超过 5%） |
| `w8a8_block_fp8_matmul` | bf16 | `{'A': torch.Size([512, 4096]), 'B': torch.Size([7168, 4096]), 'As': torch.Size([512, 32]), 'Bs': torch.Size([56, 32]), 'block_size': [128, 128], 'output_dtype': torch.bfloat16}` | 参考实现延迟 | 47815 | 53449 | 61753 | 未替换（第 3 遍与两遍都不接近） |
| `w8a8_block_int8_matmul` | bf16 | `[torch.Size([4096, 4096]), torch.Size([4096, 4096]), torch.Size([4096, 32]), torch.Size([32, 32]), [128, 128], torch.bfloat16]` | 参考实现延迟 | 27469 | 30733 | 33318 | 替换第 1 遍（替换后仍相差超过 5%） |
| `w8a8_block_int8_matmul` | bf16 | `[torch.Size([256, 4096]), torch.Size([1024, 4096]), torch.Size([256, 32]), torch.Size([8, 32]), [128, 128], torch.bfloat16]` | 参考实现延迟 | 6932 | 7909 | 9553 | 未替换（第 3 遍与两遍都不接近） |

## 附录：各形状明细

kernel 模式为替换后的第 1 遍。

#### `absorbed_bmm_concat_cast_q_fp8`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'q_fp8_pad': torch.Size([16, 16, 576]), 'q_nope': torch.Size([16, 16, 128]), 'w_kc': torch.Size([16, 128, 512]), 'q_rope': torch.Size([16, 16, 64]), 'num_heads': 16}` | 32.72 | 7.28 | 4.49 | 58.31 | 7.88 | 7.40 |
| bf16 | `{'q_fp8_pad': torch.Size([128, 16, 576]), 'q_nope': torch.Size([128, 16, 128]), 'w_kc': torch.Size([16, 128, 512]), 'q_rope': torch.Size([128, 16, 64]), 'num_heads': 16}` | 40.28 | 7.68 | 5.24 | 60.99 | 7.78 | 7.84 |
| bf16 | `{'q_fp8_pad': torch.Size([1024, 16, 576]), 'q_nope': torch.Size([1024, 16, 128]), 'w_kc': torch.Size([16, 128, 512]), 'q_rope': torch.Size([1024, 16, 64]), 'num_heads': 16}` | 80.68 | 17.52 | 4.61 | 69.19 | 11.80 | 5.86 |
| bf16 | `{'q_fp8_pad': torch.Size([4096, 16, 576]), 'q_nope': torch.Size([4096, 16, 128]), 'w_kc': torch.Size([16, 128, 512]), 'q_rope': torch.Size([4096, 16, 64]), 'num_heads': 16}` | 224.8 | 49.20 | 4.57 | 209.9 | 33.56 | 6.25 |
| bf16 | `{'q_fp8_pad': torch.Size([16, 8, 576]), 'q_nope': torch.Size([16, 8, 128]), 'w_kc': torch.Size([8, 128, 512]), 'q_rope': torch.Size([16, 8, 64]), 'num_heads': 8}` | 35.28 | 6.92 | 5.10 | 52.46 | 7.50 | 7.00 |
| bf16 | `{'q_fp8_pad': torch.Size([512, 16, 576]), 'q_nope': torch.Size([512, 16, 128]), 'w_kc': torch.Size([16, 128, 512]), 'q_rope': torch.Size([512, 16, 64]), 'num_heads': 16}` | 58.04 | 11.64 | 4.99 | 52.44 | 7.30 | 7.18 |
| bf16 | `{'q_fp8_pad': torch.Size([64, 8, 576]), 'q_nope': torch.Size([64, 8, 128]), 'w_kc': torch.Size([8, 128, 512]), 'q_rope': torch.Size([64, 8, 64]), 'num_heads': 8}` | 31.80 | 7.12 | 4.47 | 51.60 | 7.39 | 6.98 |

#### `act_quant`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'x': torch.Size([1, 4096]), 'block_size': 128, 'scale_fmt': None}` | 23.08 | 6.16 | 3.75 | 39.94 | 9.88 | 4.04 |
| bf16 | `{'x': torch.Size([8, 4096]), 'block_size': 128, 'scale_fmt': None}` | 23.96 | 6.20 | 3.86 | 39.50 | 9.94 | 3.97 |
| bf16 | `{'x': torch.Size([64, 4096]), 'block_size': 128, 'scale_fmt': None}` | 25.40 | 6.16 | 4.12 | 38.92 | 10.02 | 3.88 |
| bf16 | `{'x': torch.Size([512, 4096]), 'block_size': 128, 'scale_fmt': None}` | 40.40 | 6.52 | 6.20 | 38.57 | 10.18 | 3.79 |
| bf16 | `{'x': torch.Size([4096, 4096]), 'block_size': 128, 'scale_fmt': None}` | 126.4 | 19.92 | 6.34 | 116.9 | 15.85 | 7.38 |
| bf16 | `{'x': torch.Size([1, 128]), 'block_size': 128, 'scale_fmt': None}` | 20.88 | 6.16 | 3.39 | 40.44 | 10.05 | 4.02 |
| bf16 | `{'x': torch.Size([37, 512]), 'block_size': 128, 'scale_fmt': None}` | 24.08 | 6.20 | 3.88 | 40.38 | 10.03 | 4.03 |
| bf16 | `{'x': torch.Size([83, 1024]), 'block_size': 128, 'scale_fmt': None}` | 24.92 | 6.20 | 4.02 | 39.25 | 9.94 | 3.95 |

#### `add3`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 2048]), torch.Size([1, 2048]), torch.Size([1, 2048])]` | 8.08 | 6.12 | 1.32 | 7.51 | 11.36 | 0.66 |
| bf16 | `[torch.Size([1, 4096]), torch.Size([1, 4096]), torch.Size([1, 4096])]` | 8.12 | 6.16 | 1.32 | 7.75 | 11.58 | 0.67 |
| bf16 | `[torch.Size([1, 7168]), torch.Size([1, 7168]), torch.Size([1, 7168])]` | 9.68 | 6.16 | 1.57 | 7.84 | 11.53 | 0.68 |
| bf16 | `[torch.Size([8, 2048]), torch.Size([8, 2048]), torch.Size([8, 2048])]` | 8.24 | 6.16 | 1.34 | 7.61 | 11.58 | 0.66 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([8, 4096]), torch.Size([8, 4096])]` | 8.32 | 6.20 | 1.34 | 7.71 | 11.73 | 0.66 |
| bf16 | `[torch.Size([8, 7168]), torch.Size([8, 7168]), torch.Size([8, 7168])]` | 8.40 | 6.20 | 1.35 | 7.72 | 11.48 | 0.67 |
| bf16 | `[torch.Size([64, 2048]), torch.Size([64, 2048]), torch.Size([64, 2048])]` | 8.48 | 6.12 | 1.39 | 8.63 | 11.45 | 0.75 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([64, 4096]), torch.Size([64, 4096])]` | 8.48 | 6.24 | 1.36 | 7.81 | 11.57 | 0.68 |
| bf16 | `[torch.Size([64, 7168]), torch.Size([64, 7168]), torch.Size([64, 7168])]` | 8.68 | 6.32 | 1.37 | 7.70 | 11.54 | 0.67 |
| bf16 | `[torch.Size([512, 2048]), torch.Size([512, 2048]), torch.Size([512, 2048])]` | 9.44 | 6.44 | 1.47 | 7.63 | 11.50 | 0.66 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([512, 4096]), torch.Size([512, 4096])]` | 10.96 | 7.36 | 1.49 | 7.57 | 11.46 | 0.66 |
| bf16 | `[torch.Size([512, 7168]), torch.Size([512, 7168]), torch.Size([512, 7168])]` | 13.00 | 9.00 | 1.44 | 7.75 | 11.44 | 0.68 |
| bf16 | `[torch.Size([4096, 2048]), torch.Size([4096, 2048]), torch.Size([4096, 2048])]` | 26.64 | 19.36 | 1.38 | 16.95 | 11.56 | 1.47 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([4096, 4096]), torch.Size([4096, 4096])]` | 46.60 | 43.84 | 1.06 | 30.48 | 19.14 | 1.59 |
| bf16 | `[torch.Size([4096, 7168]), torch.Size([4096, 7168]), torch.Size([4096, 7168])]` | 75.76 | 70.38 | 1.08 | 54.71 | 32.71 | 1.67 |

#### `add_constant`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| int32 | `[torch.Size([4096]), 42]` | 6.12 | 6.12 | 1.00 | 3.83 | 8.93 | 0.43 |
| int32 | `[torch.Size([65536]), 42]` | 6.12 | 6.12 | 1.00 | 4.12 | 9.05 | 0.46 |
| int32 | `[torch.Size([1048576]), 42]` | 6.68 | 6.60 | 1.01 | 4.19 | 9.08 | 0.46 |
| int32 | `[torch.Size([16777216]), 42]` | 36.24 | 34.60 | 1.05 | 19.51 | 21.83 | 0.89 |

#### `apply_rotary_emb`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'x': torch.Size([1, 16, 64]), 'freqs_cis': torch.Size([1, 32]), 'positions': None, 'inverse': False}` | 32.04 | 6.20 | 5.17 | 57.56 | 8.33 | 6.91 |
| bf16 | `{'x': torch.Size([8, 16, 64]), 'freqs_cis': torch.Size([8, 32]), 'positions': None, 'inverse': False}` | 34.40 | 6.20 | 5.55 | 57.52 | 8.51 | 6.76 |
| bf16 | `{'x': torch.Size([64, 16, 64]), 'freqs_cis': torch.Size([64, 32]), 'positions': None, 'inverse': False}` | 35.96 | 6.20 | 5.80 | 58.36 | 8.53 | 6.84 |
| bf16 | `{'x': torch.Size([512, 16, 64]), 'freqs_cis': torch.Size([512, 32]), 'positions': None, 'inverse': False}` | 40.88 | 6.28 | 6.51 | 58.87 | 8.57 | 6.87 |
| bf16 | `{'x': torch.Size([4096, 16, 64]), 'freqs_cis': torch.Size([4096, 32]), 'positions': None, 'inverse': False}` | 73.24 | 10.56 | 6.94 | 63.26 | 8.36 | 7.56 |
| bf16 | `{'x': torch.Size([16384, 16, 64]), 'freqs_cis': torch.Size([16384, 32]), 'positions': None, 'inverse': False}` | 190.8 | 23.20 | 8.22 | 182.3 | 17.21 | 10.59 |
| bf16 | `{'x': torch.Size([7, 16, 64]), 'freqs_cis': torch.Size([7, 32]), 'positions': None, 'inverse': False}` | 34.76 | 6.16 | 5.64 | 51.41 | 8.30 | 6.20 |
| bf16 | `{'x': torch.Size([333, 16, 64]), 'freqs_cis': torch.Size([333, 32]), 'positions': None, 'inverse': False}` | 39.28 | 6.28 | 6.25 | 52.44 | 8.33 | 6.30 |
| bf16 | `{'x': torch.Size([1024, 16, 128]), 'freqs_cis': torch.Size([1024, 64]), 'positions': None, 'inverse': False}` | 59.08 | 7.72 | 7.65 | 51.30 | 8.42 | 6.09 |

#### `apply_token_bitmask`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | `[torch.Size([1, 152064]), torch.Size([1, 4752])]` | 32.16 | 6.24 | 5.15 | 39.89 | 12.91 | 3.09 |
| fp32 | `[torch.Size([8, 152064]), torch.Size([8, 4752])]` | 47.24 | 6.64 | 7.11 | 42.95 | 13.39 | 3.21 |
| fp32 | `[torch.Size([64, 152064]), torch.Size([64, 4752])]` | 142.2 | 25.24 | 5.63 | 132.3 | 13.23 | 10.00 |
| fp32 | `[torch.Size([512, 152064]), torch.Size([512, 4752])]` | 1140.1 | 149.6 | 7.62 | 1163.0 | 125.5 | 9.26 |
| fp32 | `[torch.Size([4096, 152064]), torch.Size([4096, 4752])]` | 8764.8 | 1021.7 | 8.58 | 8926.8 | 999.5 | 8.93 |
| fp32 | `[torch.Size([3, 100]), torch.Size([3, 4])]` | 27.12 | 6.20 | 4.37 | 39.57 | 12.58 | 3.15 |
| fp32 | `[torch.Size([7, 1000]), torch.Size([7, 32])]` | 36.72 | 6.20 | 5.92 | 38.78 | 12.68 | 3.06 |
| fp32 | `[torch.Size([1, 32000]), torch.Size([1, 1000])]` | 37.08 | 6.24 | 5.94 | 39.32 | 12.74 | 3.09 |

#### `assign_draft_cache_locs_contiguous`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1]), torch.Size([256, 8192]), torch.Size([1]), torch.Size([40]), 8, 5]` | 19.28 | 6.08 | 3.17 | 31.73 | 11.01 | 2.88 |
| bf16 | `[torch.Size([8]), torch.Size([256, 8192]), torch.Size([8]), torch.Size([320]), 8, 5]` | 24.02 | 6.08 | 3.95 | 31.96 | 11.11 | 2.88 |
| bf16 | `[torch.Size([64]), torch.Size([256, 8192]), torch.Size([64]), torch.Size([2560]), 8, 5]` | 28.88 | 6.20 | 4.66 | 31.85 | 11.09 | 2.87 |
| bf16 | `[torch.Size([256]), torch.Size([256, 8192]), torch.Size([512]), torch.Size([20480]), 8, 5]` | 29.00 | 6.20 | 4.68 | 33.37 | 11.20 | 2.98 |
| bf16 | `[torch.Size([256]), torch.Size([256, 8192]), torch.Size([2048]), torch.Size([81920]), 8, 5]` | 29.68 | 6.20 | 4.79 | 33.28 | 11.13 | 2.99 |

#### `assign_extend_cache_locs_uniform`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| int32 | `{'req_pool_indices': torch.Size([1]), 'req_to_token': torch.Size([4096, 8192]), 'start_offset': torch.Size([1]), 'batch_size': 1, 'draft_token_num': 8, 'device': None}` | 21.04 | 6.16 | 3.42 | 36.11 | 12.50 | 2.89 |
| int32 | `{'req_pool_indices': torch.Size([8]), 'req_to_token': torch.Size([4096, 8192]), 'start_offset': torch.Size([8]), 'batch_size': 8, 'draft_token_num': 8, 'device': None}` | 20.76 | 6.20 | 3.35 | 35.75 | 12.52 | 2.86 |
| int32 | `{'req_pool_indices': torch.Size([64]), 'req_to_token': torch.Size([4096, 8192]), 'start_offset': torch.Size([64]), 'batch_size': 64, 'draft_token_num': 8, 'device': None}` | 26.72 | 6.24 | 4.28 | 36.23 | 12.54 | 2.89 |
| int32 | `{'req_pool_indices': torch.Size([512]), 'req_to_token': torch.Size([4096, 8192]), 'start_offset': torch.Size([512]), 'batch_size': 512, 'draft_token_num': 8, 'device': None}` | 31.00 | 6.20 | 5.00 | 37.17 | 12.62 | 2.94 |
| int32 | `{'req_pool_indices': torch.Size([2048]), 'req_to_token': torch.Size([4096, 8192]), 'start_offset': torch.Size([2048]), 'batch_size': 2048, 'draft_token_num': 8, 'device': None}` | 32.00 | 6.20 | 5.16 | 38.14 | 12.60 | 3.03 |
| int32 | `{'req_pool_indices': torch.Size([17]), 'req_to_token': torch.Size([4096, 8192]), 'start_offset': torch.Size([17]), 'batch_size': 17, 'draft_token_num': 8, 'device': None}` | 22.68 | 6.20 | 3.66 | 35.63 | 12.62 | 2.82 |
| int32 | `{'req_pool_indices': torch.Size([128]), 'req_to_token': torch.Size([4096, 8192]), 'start_offset': torch.Size([128]), 'batch_size': 128, 'draft_token_num': 4, 'device': None}` | 26.48 | 6.20 | 4.27 | 35.13 | 12.56 | 2.80 |
| int32 | `{'req_pool_indices': torch.Size([512]), 'req_to_token': torch.Size([4096, 8192]), 'start_offset': torch.Size([512]), 'batch_size': 512, 'draft_token_num': 64, 'device': None}` | 30.76 | 6.24 | 4.93 | 34.79 | 12.66 | 2.75 |

#### `awq_gemm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | `{'input': torch.Size([1, 4096]), 'qweight': torch.Size([4096, 128]), 'scales': torch.Size([32, 1024]), 'qzeros': torch.Size([32, 128]), 'split_k_iters': 8}` | 187.5 | 10.24 | 18.31 | 185.2 | 21.16 | 8.75 |
| fp32 | `{'input': torch.Size([1, 4096]), 'qweight': torch.Size([4096, 512]), 'scales': torch.Size([32, 4096]), 'qzeros': torch.Size([32, 512]), 'split_k_iters': 8}` | 352.1 | 15.04 | 23.41 | 316.9 | 21.17 | 14.97 |
| fp32 | `{'input': torch.Size([8, 4096]), 'qweight': torch.Size([4096, 128]), 'scales': torch.Size([32, 1024]), 'qzeros': torch.Size([32, 128]), 'split_k_iters': 8}` | 187.1 | 10.40 | 17.99 | 175.7 | 21.23 | 8.28 |
| fp32 | `{'input': torch.Size([8, 4096]), 'qweight': torch.Size([4096, 512]), 'scales': torch.Size([32, 4096]), 'qzeros': torch.Size([32, 512]), 'split_k_iters': 8}` | 355.3 | 16.08 | 22.10 | 323.9 | 21.16 | 15.31 |
| fp32 | `{'input': torch.Size([64, 4096]), 'qweight': torch.Size([4096, 128]), 'scales': torch.Size([32, 1024]), 'qzeros': torch.Size([32, 128]), 'split_k_iters': 8}` | 188.9 | 21.68 | 8.71 | 177.9 | 21.11 | 8.43 |
| fp32 | `{'input': torch.Size([64, 4096]), 'qweight': torch.Size([4096, 512]), 'scales': torch.Size([32, 4096]), 'qzeros': torch.Size([32, 512]), 'split_k_iters': 8}` | 362.4 | 34.36 | 10.55 | 330.1 | 28.39 | 11.63 |
| fp32 | `{'input': torch.Size([512, 4096]), 'qweight': torch.Size([4096, 128]), 'scales': torch.Size([32, 1024]), 'qzeros': torch.Size([32, 128]), 'split_k_iters': 8}` | 208.4 | 58.28 | 3.58 | 192.9 | 48.69 | 3.96 |
| fp32 | `{'input': torch.Size([512, 4096]), 'qweight': torch.Size([4096, 512]), 'scales': torch.Size([32, 4096]), 'qzeros': torch.Size([32, 512]), 'split_k_iters': 8}` | 471.2 | 196.6 | 2.40 | 421.9 | 166.4 | 2.54 |
| fp32 | `{'input': torch.Size([16, 4096]), 'qweight': torch.Size([4096, 4]), 'scales': torch.Size([32, 32]), 'qzeros': torch.Size([32, 4]), 'split_k_iters': 8}` | 159.8 | 12.04 | 13.28 | 147.4 | 26.04 | 5.66 |
| fp32 | `{'input': torch.Size([24, 4096]), 'qweight': torch.Size([4096, 8]), 'scales': torch.Size([32, 64]), 'qzeros': torch.Size([32, 8]), 'split_k_iters': 8}` | 163.4 | 12.96 | 12.61 | 148.8 | 26.03 | 5.72 |
| fp32 | `{'input': torch.Size([32, 4096]), 'qweight': torch.Size([4096, 16]), 'scales': torch.Size([32, 128]), 'qzeros': torch.Size([32, 16]), 'split_k_iters': 8}` | 164.8 | 18.40 | 8.95 | 148.3 | 26.05 | 5.69 |

#### `bias_gelu_tanh`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp16 | `{'x': torch.Size([1, 128]), 'bias': torch.Size([128])}` | 13.88 | 6.20 | 2.24 | 21.51 | 9.74 | 2.21 |
| fp16 | `{'x': torch.Size([7, 512]), 'bias': torch.Size([512])}` | 18.48 | 6.16 | 3.00 | 21.40 | 10.08 | 2.12 |
| fp16 | `{'x': torch.Size([128, 4096]), 'bias': torch.Size([4096])}` | 17.92 | 6.20 | 2.89 | 21.47 | 10.24 | 2.10 |
| fp16 | `{'x': torch.Size([1024, 4096]), 'bias': torch.Size([4096])}` | 37.08 | 8.96 | 4.14 | 26.99 | 10.15 | 2.66 |
| fp16 | `{'x': torch.Size([33, 1024]), 'bias': torch.Size([1024])}` | 18.08 | 6.24 | 2.90 | 20.66 | 9.98 | 2.07 |
| fp16 | `{'x': torch.Size([512, 8192]), 'bias': torch.Size([8192])}` | 36.84 | 9.08 | 4.06 | 27.05 | 10.07 | 2.69 |
| fp16 | `{'x': torch.Size([2048, 2048]), 'bias': torch.Size([2048])}` | 33.80 | 9.12 | 3.71 | 27.05 | 10.00 | 2.71 |

#### `bmm_chunk`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([8, 4096, 8, 64]), torch.Size([8, 4096, 8, 64]), 256, True]` | 267.5 | 98.72 | 2.71 | 252.3 | 74.13 | 3.40 |
| bf16 | `[torch.Size([32, 1024, 8, 64]), torch.Size([32, 1024, 8, 64]), 256, True]` | 268.4 | 99.08 | 2.71 | 327.6 | 111.8 | 2.93 |
| bf16 | `[torch.Size([1, 8, 2, 16]), torch.Size([1, 8, 2, 16]), 8, True]` | 10.92 | 7.72 | 1.41 | 28.94 | 12.68 | 2.28 |
| bf16 | `[torch.Size([2, 48, 2, 32]), torch.Size([2, 48, 2, 32]), 16, True]` | 18.20 | 6.04 | 3.01 | 38.91 | 12.59 | 3.09 |
| bf16 | `[torch.Size([3, 64, 4, 64]), torch.Size([3, 64, 4, 64]), 32, True]` | 19.04 | 6.08 | 3.13 | 39.49 | 12.57 | 3.14 |

#### `build_trtllm_mha_page_table`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([256, 131072]), torch.Size([1]), torch.Size([1]), torch.Size([1, 256]), 64]` | 109.7 | 6.12 | 17.93 | 128.7 | 9.70 | 13.27 |
| bf16 | `[torch.Size([256, 131072]), torch.Size([8]), torch.Size([8]), torch.Size([8, 256]), 64]` | 116.5 | 6.20 | 18.79 | 146.3 | 10.12 | 14.45 |
| bf16 | `[torch.Size([256, 131072]), torch.Size([32]), torch.Size([32]), torch.Size([32, 256]), 64]` | 117.5 | 6.24 | 18.83 | 152.0 | 10.09 | 15.06 |
| bf16 | `[torch.Size([256, 131072]), torch.Size([128]), torch.Size([128]), torch.Size([128, 256]), 64]` | 112.5 | 6.20 | 18.15 | 150.7 | 10.15 | 14.85 |

#### `cat_pad_channels_last_3d`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'x': torch.Size([1, 128, 4, 32, 32]), 'cache_x': torch.Size([1, 128, 2, 32, 32]), 'padding': [1, 1, 1, 1, 2, 0], 'keep_cache_t': 0}` | 15.04 | 6.32 | 2.38 | 17.49 | 12.50 | 1.40 |
| bf16 | `{'x': torch.Size([1, 128, 8, 32, 32]), 'cache_x': torch.Size([1, 128, 2, 32, 32]), 'padding': [1, 1, 1, 1, 2, 0], 'keep_cache_t': 0}` | 17.32 | 6.44 | 2.69 | 17.20 | 12.65 | 1.36 |
| bf16 | `{'x': torch.Size([1, 128, 16, 32, 32]), 'cache_x': torch.Size([1, 128, 2, 32, 32]), 'padding': [1, 1, 1, 1, 2, 0], 'keep_cache_t': 0}` | 19.56 | 6.52 | 3.00 | 17.77 | 12.58 | 1.41 |
| bf16 | `{'x': torch.Size([1, 128, 4, 16, 16]), 'cache_x': torch.Size([1, 128, 2, 16, 16]), 'padding': [1, 1, 1, 1, 2, 0], 'keep_cache_t': 0}` | 14.40 | 6.28 | 2.29 | 17.26 | 12.57 | 1.37 |
| bf16 | `{'x': torch.Size([1, 128, 8, 64, 64]), 'cache_x': torch.Size([1, 128, 2, 64, 64]), 'padding': [1, 1, 1, 1, 2, 0], 'keep_cache_t': 0}` | 28.96 | 8.04 | 3.60 | 21.54 | 12.61 | 1.71 |
| bf16 | `{'x': torch.Size([1, 128, 32, 32, 32]), 'cache_x': torch.Size([1, 128, 2, 32, 32]), 'padding': [1, 1, 1, 1, 2, 0], 'keep_cache_t': 0}` | 27.44 | 8.36 | 3.28 | 20.07 | 12.61 | 1.59 |

#### `causal_conv1d_fn`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([4096, 16384]), torch.Size([4096, 4]), torch.Size([4096]), torch.Size([9]), [2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048]]` | 1960.9 | 148.6 | 13.20 | 1937.4 | 97.74 | 19.82 |
| bf16 | `[torch.Size([2048, 16384]), torch.Size([2048, 4]), torch.Size([2048]), torch.Size([33]), [512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512]]` | 3665.4 | 73.64 | 49.77 | 3579.0 | 50.83 | 70.42 |
| bf16 | `[torch.Size([16, 7]), torch.Size([16, 4]), torch.Size([16]), torch.Size([2]), [7]]` | 122.0 | 6.20 | 19.68 | 115.6 | 13.64 | 8.48 |
| bf16 | `[torch.Size([8, 4]), torch.Size([8, 3]), torch.Size([8]), torch.Size([5]), [1, 1, 1, 1]]` | 412.7 | 6.20 | 66.56 | 403.4 | 13.68 | 29.49 |

#### `causal_conv1d_update`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([64, 4096]), torch.Size([64, 4096, 3]), torch.Size([4096, 4]), torch.Size([4096])]` | 57.28 | 6.40 | 8.95 | 75.62 | 17.25 | 4.38 |
| bf16 | `[torch.Size([256, 2048]), torch.Size([256, 2048, 3]), torch.Size([2048, 4]), torch.Size([2048])]` | 67.96 | 7.56 | 8.99 | 74.12 | 17.02 | 4.35 |
| bf16 | `[torch.Size([2, 16]), torch.Size([2, 16, 3]), torch.Size([16, 4]), torch.Size([16])]` | 37.96 | 6.20 | 6.12 | 67.66 | 16.10 | 4.20 |
| bf16 | `[torch.Size([5, 64]), torch.Size([5, 64, 3]), torch.Size([64, 4]), torch.Size([64])]` | 43.06 | 6.20 | 6.95 | 69.29 | 17.75 | 3.90 |
| bf16 | `[torch.Size([3, 32, 4]), torch.Size([3, 32, 2]), torch.Size([32, 3]), torch.Size([32])]` | 138.8 | 8.00 | 17.34 | 166.3 | 35.04 | 4.74 |

#### `causal_conv3d_cat_pad`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 128, 4, 32, 32]), torch.Size([1, 128, 2, 32, 32]), [1, 1, 1, 1, 2, 0]]` | 16.76 | 6.20 | 2.70 | 17.79 | 11.60 | 1.53 |
| bf16 | `[torch.Size([1, 128, 8, 32, 32]), torch.Size([1, 128, 2, 32, 32]), [1, 1, 1, 1, 2, 0]]` | 17.92 | 6.36 | 2.82 | 18.15 | 11.50 | 1.58 |
| bf16 | `[torch.Size([1, 128, 16, 32, 32]), torch.Size([1, 128, 2, 32, 32]), [1, 1, 1, 1, 2, 0]]` | 21.60 | 7.64 | 2.83 | 18.18 | 11.46 | 1.59 |

#### `chain_speculative_sampling`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | `[torch.Size([1, 4]), torch.Size([1, 4]), torch.Size([1, 3]), torch.Size([1]), torch.Size([1, 4, 32000]), torch.Size([1, 3, 32000]), 4]` | 363.3 | 154.4 | 2.35 | 365.9 | 180.4 | 2.03 |
| fp32 | `[torch.Size([8, 4]), torch.Size([8, 4]), torch.Size([8, 3]), torch.Size([8]), torch.Size([8, 4, 32000]), torch.Size([8, 3, 32000]), 32]` | 2063.6 | 158.6 | 13.01 | 2166.4 | 182.2 | 11.89 |
| fp32 | `[torch.Size([64, 4]), torch.Size([64, 4]), torch.Size([64, 3]), torch.Size([64]), torch.Size([64, 4, 32000]), torch.Size([64, 3, 32000]), 256]` | 20749 | 166.9 | 124.31 | 19590 | 183.9 | 106.52 |
| fp32 | `[torch.Size([512, 4]), torch.Size([512, 4]), torch.Size([512, 3]), torch.Size([512]), torch.Size([512, 4, 32000]), torch.Size([512, 3, 32000]), 2048]` | 156890 | 383.6 | 408.95 | 138207 | 372.9 | 370.68 |
| fp32 | `[torch.Size([4096, 4]), torch.Size([4096, 4]), torch.Size([4096, 3]), torch.Size([4096]), torch.Size([4096, 4, 32000]), torch.Size([4096, 3, 32000]), 16384]` | 1205051 | 2986.3 | 403.53 | 1105840 | 2955.2 | 374.20 |
| fp32 | `[torch.Size([4, 5]), torch.Size([4, 5]), torch.Size([4, 4]), torch.Size([4]), torch.Size([4, 5, 32]), torch.Size([4, 4, 32]), 20]` | 1166.8 | 167.8 | 6.96 | 1083.2 | 174.1 | 6.22 |
| fp32 | `[torch.Size([8, 8]), torch.Size([8, 8]), torch.Size([8, 7]), torch.Size([8]), torch.Size([8, 8, 128]), torch.Size([8, 7, 128]), 64]` | 3191.9 | 161.0 | 19.83 | 3068.3 | 174.6 | 17.57 |
| fp32 | `[torch.Size([2, 3]), torch.Size([2, 3]), torch.Size([2, 2]), torch.Size([2]), torch.Size([2, 3, 16]), torch.Size([2, 2, 16]), 6]` | 342.3 | 165.6 | 2.07 | 317.1 | 173.8 | 1.82 |

#### `chunk_cumsum`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([8, 4096, 32]), torch.Size([32]), 256], {'dt_bias': torch.Size([32]), 'dt_softplus': True})` | 58.24 | 7.68 | 7.58 | 53.15 | 18.76 | 2.83 |
| bf16 | `([torch.Size([32, 1024, 64]), torch.Size([64]), 256], {'dt_bias': torch.Size([64]), 'dt_softplus': True})` | 74.16 | 12.56 | 5.90 | 67.29 | 18.57 | 3.62 |
| bf16 | `([torch.Size([1, 8, 4]), torch.Size([4]), 8], {'dt_bias': torch.Size([4]), 'dt_softplus': True})` | 22.00 | 6.08 | 3.62 | 42.06 | 18.41 | 2.28 |
| bf16 | `([torch.Size([2, 48, 8]), torch.Size([8]), 16], {'dt_bias': torch.Size([8]), 'dt_softplus': True})` | 27.12 | 6.16 | 4.40 | 40.36 | 19.72 | 2.05 |
| bf16 | `([torch.Size([3, 64, 16]), torch.Size([16]), 32], {'dt_bias': torch.Size([16]), 'dt_softplus': True})` | 32.68 | 6.20 | 5.27 | 41.80 | 18.79 | 2.22 |

#### `chunk_gated_delta_rule_fwd`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 512, 16, 128]), torch.Size([1, 512, 16, 128]), torch.Size([1, 512, 16, 128]), torch.Size([1, 512, 16]), torch.Size([1, 512, 16]), 0.08838834764831845, None, False, None], {'use_qk_l2norm_in_kernel': True})` | 623111 | 141.4 | 4405.45 | 500768 | 135.5 | 3696.55 |
| bf16 | `([torch.Size([1, 2048, 16, 128]), torch.Size([1, 2048, 16, 128]), torch.Size([1, 2048, 16, 128]), torch.Size([1, 2048, 16]), torch.Size([1, 2048, 16]), 0.08838834764831845, None, False, None], {'use_qk_l2norm_in_kernel': True})` | 2447904 | 328.7 | 7446.71 | 2371198 | 320.7 | 7393.06 |
| bf16 | `([torch.Size([2, 2048, 16, 128]), torch.Size([2, 2048, 16, 128]), torch.Size([2, 2048, 16, 128]), torch.Size([2, 2048, 16]), torch.Size([2, 2048, 16]), 0.08838834764831845, None, False, None], {'use_qk_l2norm_in_kernel': True})` | 3898320 | 596.4 | 6535.92 | 4533770 | 577.4 | 7852.51 |
| bf16 | `([torch.Size([1, 4096, 16, 128]), torch.Size([1, 4096, 16, 128]), torch.Size([1, 4096, 16, 128]), torch.Size([1, 4096, 16]), torch.Size([1, 4096, 16]), 0.08838834764831845, None, False, None], {'use_qk_l2norm_in_kernel': True})` | 3939507 | 596.1 | 6608.98 | 4825689 | 572.1 | 8435.60 |
| bf16 | `([torch.Size([4, 4096, 16, 128]), torch.Size([4, 4096, 16, 128]), torch.Size([4, 4096, 16, 128]), torch.Size([4, 4096, 16]), torch.Size([4, 4096, 16]), 0.08838834764831845, None, False, None], {'use_qk_l2norm_in_kernel': True})` | 16002342 | 2041.9 | 7837.16 | 18114831 | 2058.4 | 8800.55 |

#### `chunk_kda_scaled_dot_kkt`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 64, 8, 128]), torch.Size([1, 64, 8, 128]), torch.Size([1, 64, 8, 128]), torch.Size([1, 64, 8]), 0.08838834764831845, 1.0, 64]` | 293.6 | 9.40 | 31.23 | 288.4 | 17.45 | 16.53 |
| bf16 | `[torch.Size([1, 256, 8, 128]), torch.Size([1, 256, 8, 128]), torch.Size([1, 256, 8, 128]), torch.Size([1, 256, 8]), 0.08838834764831845, 1.0, 64]` | 1107.1 | 10.76 | 102.89 | 1086.9 | 17.11 | 63.53 |
| bf16 | `[torch.Size([1, 1024, 8, 128]), torch.Size([1, 1024, 8, 128]), torch.Size([1, 1024, 8, 128]), torch.Size([1, 1024, 8]), 0.08838834764831845, 1.0, 64]` | 4347.7 | 13.44 | 323.46 | 4290.8 | 18.33 | 234.03 |
| bf16 | `[torch.Size([1, 4096, 8, 128]), torch.Size([1, 4096, 8, 128]), torch.Size([1, 4096, 8, 128]), torch.Size([1, 4096, 8]), 0.08838834764831845, 1.0, 64]` | 17372 | 21.16 | 821.00 | 17124 | 19.05 | 898.89 |

#### `chunk_local_cumsum_scalar`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([8, 1024, 32]), 64, False, None]` | 27.52 | 6.32 | 4.35 | 10.70 | 10.36 | 1.03 |
| bf16 | `[torch.Size([32, 256, 64]), 64, False, None]` | 23.92 | 6.40 | 3.74 | 19.64 | 10.48 | 1.87 |
| bf16 | `[torch.Size([2, 48, 8]), 16, False, None]` | 10.36 | 6.20 | 1.67 | 9.66 | 10.42 | 0.93 |
| bf16 | `[torch.Size([3, 64, 16]), 32, False, None]` | 13.68 | 6.16 | 2.22 | 9.54 | 10.49 | 0.91 |
| bf16 | `[torch.Size([8, 1024, 32]), 64, True, None]` | 34.40 | 6.16 | 5.58 | 27.69 | 10.40 | 2.66 |
| bf16 | `[torch.Size([32, 256, 64]), 64, True, None]` | 34.00 | 6.36 | 5.35 | 26.95 | 10.50 | 2.57 |
| bf16 | `[torch.Size([2, 48, 8]), 16, True, None]` | 16.20 | 6.04 | 2.68 | 19.62 | 10.34 | 1.90 |
| bf16 | `[torch.Size([3, 64, 16]), 32, True, None]` | 20.40 | 6.16 | 3.31 | 19.40 | 10.46 | 1.85 |

#### `chunk_local_cumsum_vector`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([8, 1024, 8, 64]), 64, False, None]` | 28.44 | 8.88 | 3.20 | 23.97 | 9.41 | 2.55 |
| bf16 | `[torch.Size([32, 256, 8, 128]), 64, False, None]` | 34.20 | 12.84 | 2.66 | 28.97 | 9.44 | 3.07 |
| bf16 | `[torch.Size([1, 16, 2, 16]), 16, False, None]` | 12.76 | 6.04 | 2.11 | 9.76 | 9.30 | 1.05 |
| bf16 | `[torch.Size([2, 48, 4, 32]), 16, False, None]` | 12.76 | 6.04 | 2.11 | 9.76 | 9.28 | 1.05 |
| bf16 | `[torch.Size([3, 64, 4, 64]), 32, False, None]` | 15.72 | 6.04 | 2.60 | 10.70 | 9.36 | 1.14 |
| bf16 | `[torch.Size([8, 1024, 8, 64]), 64, True, None]` | 51.44 | 9.00 | 5.72 | 49.19 | 9.81 | 5.01 |
| bf16 | `[torch.Size([32, 256, 8, 128]), 64, True, None]` | 70.44 | 12.84 | 5.49 | 63.49 | 9.72 | 6.53 |
| bf16 | `[torch.Size([1, 16, 2, 16]), 16, True, None]` | 17.56 | 6.00 | 2.93 | 19.26 | 9.71 | 1.98 |
| bf16 | `[torch.Size([2, 48, 4, 32]), 16, True, None]` | 19.60 | 6.08 | 3.22 | 16.78 | 9.50 | 1.77 |
| bf16 | `[torch.Size([3, 64, 4, 64]), 32, True, None]` | 23.32 | 6.04 | 3.86 | 18.21 | 9.52 | 1.91 |

#### `chunk_scaled_dot_kkt`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([8, 1024, 8, 128]), torch.Size([8, 1024, 32]), torch.Size([8, 1024, 32])], {'chunk_size': 64})` | 639.1 | 22.68 | 28.18 | 634.8 | 15.89 | 39.94 |
| bf16 | `([torch.Size([32, 256, 8, 128]), torch.Size([32, 256, 32]), torch.Size([32, 256, 32])], {'chunk_size': 64})` | 639.8 | 24.56 | 26.05 | 635.4 | 16.10 | 39.47 |
| bf16 | `([torch.Size([1, 16, 2, 32]), torch.Size([1, 16, 2]), torch.Size([1, 16, 2])], {'chunk_size': 16})` | 73.90 | 6.08 | 12.15 | 94.56 | 13.76 | 6.87 |
| bf16 | `([torch.Size([2, 48, 2, 32]), torch.Size([2, 48, 4]), None], {'chunk_size': 16})` | 51.06 | 6.24 | 8.18 | 74.80 | 13.80 | 5.42 |
| bf16 | `([torch.Size([3, 64, 4, 64]), torch.Size([3, 64, 8]), torch.Size([3, 64, 8])], {'chunk_size': 32})` | 92.20 | 7.12 | 12.95 | 110.6 | 14.09 | 7.85 |

#### `chunk_state`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([8, 4096, 8, 128]), torch.Size([8, 4096, 32, 64]), torch.Size([8, 32, 16, 256]), torch.Size([8, 32, 16, 256])]` | 1194.3 | 107.1 | 11.15 | 1175.9 | 88.06 | 13.35 |
| bf16 | `[torch.Size([32, 1024, 8, 128]), torch.Size([32, 1024, 64, 64]), torch.Size([32, 64, 4, 256]), torch.Size([32, 64, 4, 256])]` | 2300.5 | 179.4 | 12.83 | 2283.5 | 165.0 | 13.84 |
| bf16 | `[torch.Size([1, 8, 2, 8]), torch.Size([1, 8, 4, 16]), torch.Size([1, 4, 1, 8]), torch.Size([1, 4, 1, 8])]` | 39.20 | 6.16 | 6.36 | 59.93 | 21.93 | 2.73 |
| bf16 | `[torch.Size([2, 48, 2, 16]), torch.Size([2, 48, 8, 32]), torch.Size([2, 8, 3, 16]), torch.Size([2, 8, 3, 16])]` | 49.88 | 6.20 | 8.05 | 138.4 | 30.92 | 4.48 |
| bf16 | `[torch.Size([3, 64, 4, 32]), torch.Size([3, 64, 16, 64]), torch.Size([3, 16, 2, 32]), torch.Size([3, 16, 2, 32])]` | 46.76 | 6.24 | 7.49 | 61.36 | 19.05 | 3.22 |

#### `chunk_state_varlen`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([2048, 8, 128]), torch.Size([2048, 32, 64]), torch.Size([32, 8, 256]), torch.Size([32, 8, 256]), torch.Size([9]), torch.Size([8, 32, 64, 128])]` | 13471 | 14.08 | 956.76 | 14858 | 21.45 | 692.82 |
| bf16 | `[torch.Size([8192, 8, 128]), torch.Size([8192, 64, 64]), torch.Size([64, 32, 256]), torch.Size([64, 32, 256]), torch.Size([33]), torch.Size([32, 64, 64, 128])]` | 104558 | 56.76 | 1842.11 | 134271 | 37.79 | 3553.19 |
| bf16 | `[torch.Size([8, 2, 8]), torch.Size([8, 4, 16]), torch.Size([4, 1, 8]), torch.Size([4, 1, 8]), torch.Size([3]), torch.Size([1, 4, 16, 8])]` | 477.4 | 6.20 | 77.00 | 573.7 | 21.16 | 27.11 |
| bf16 | `[torch.Size([32, 2, 16]), torch.Size([32, 8, 32]), torch.Size([8, 2, 16]), torch.Size([8, 2, 16]), torch.Size([5]), torch.Size([2, 8, 32, 16])]` | 1786.3 | 6.12 | 291.87 | 2206.0 | 21.61 | 102.07 |
| bf16 | `[torch.Size([96, 4, 32]), torch.Size([96, 16, 64]), torch.Size([16, 3, 32]), torch.Size([16, 3, 32]), torch.Size([6]), torch.Size([3, 16, 64, 32])]` | 4317.1 | 6.12 | 705.41 | 5398.6 | 21.52 | 250.90 |

#### `chunked_embedding_lora_a`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([4096]), torch.Size([4, 32, 32000])], {'batch_info': None, 'vocab_size': 32000})` | 548.7 | 11.28 | 48.64 | 577.9 | 18.32 | 31.55 |
| bf16 | `([torch.Size([8192]), torch.Size([2, 64, 128256])], {'batch_info': None, 'vocab_size': 128256})` | 279.3 | 28.28 | 9.88 | 308.8 | 21.97 | 14.06 |
| bf16 | `([torch.Size([5]), torch.Size([1, 16, 128])], {'batch_info': None, 'vocab_size': 128})` | 76.64 | 6.20 | 12.36 | 77.23 | 16.99 | 4.55 |
| bf16 | `([torch.Size([48]), torch.Size([2, 32, 512])], {'batch_info': None, 'vocab_size': 512})` | 268.9 | 6.88 | 39.09 | 271.6 | 15.59 | 17.42 |
| bf16 | `([torch.Size([18]), torch.Size([2, 16, 256])], {'batch_info': None, 'vocab_size': 256})` | 138.1 | 6.24 | 22.13 | 136.2 | 15.53 | 8.77 |

#### `chunked_sgmv_expand`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([512, 64]), torch.Size([4, 8192, 32])], {'batch_info': None, 'slice_offsets': torch.Size([3]), 'max_slice_size': 4096, 'base_output': torch.Size([512, 8192])})` | 1680.8 | 25.60 | 65.66 | 1704.6 | 23.71 | 71.89 |
| bf16 | `([torch.Size([1024, 192]), torch.Size([2, 6144, 64])], {'batch_info': None, 'slice_offsets': torch.Size([4]), 'max_slice_size': 4096, 'base_output': torch.Size([1024, 6144])})` | 1117.6 | 48.12 | 23.23 | 1140.8 | 43.32 | 26.33 |
| bf16 | `([torch.Size([8, 16]), torch.Size([1, 64, 16])], {'batch_info': None, 'slice_offsets': torch.Size([2]), 'max_slice_size': 64, 'base_output': torch.Size([8, 64])})` | 162.8 | 11.56 | 14.09 | 159.0 | 23.78 | 6.69 |
| bf16 | `([torch.Size([64, 32]), torch.Size([2, 192, 16])], {'batch_info': None, 'slice_offsets': torch.Size([3]), 'max_slice_size': 128, 'base_output': torch.Size([64, 192])})` | 811.4 | 12.36 | 65.65 | 873.7 | 24.02 | 36.37 |
| bf16 | `([torch.Size([32, 96]), torch.Size([2, 512, 32])], {'batch_info': None, 'slice_offsets': torch.Size([4]), 'max_slice_size': 256, 'base_output': torch.Size([32, 512])})` | 542.9 | 12.76 | 42.55 | 582.5 | 24.10 | 24.17 |

#### `chunked_sgmv_shrink`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([512, 4096]), torch.Size([4, 32, 4096])], {'batch_info': None, 'num_slices': 1})` | 654.5 | 15.96 | 41.01 | 617.7 | 35.10 | 17.60 |
| bf16 | `([torch.Size([1024, 4096]), torch.Size([2, 64, 4096])], {'batch_info': None, 'num_slices': 1})` | 320.9 | 17.32 | 18.53 | 311.4 | 35.09 | 8.87 |
| bf16 | `([torch.Size([8, 64]), torch.Size([1, 16, 64])], {'batch_info': None, 'num_slices': 1})` | 86.00 | 10.08 | 8.53 | 77.99 | 34.74 | 2.24 |
| bf16 | `([torch.Size([64, 128]), torch.Size([2, 16, 128])], {'batch_info': None, 'num_slices': 1})` | 311.8 | 11.08 | 28.14 | 335.7 | 36.05 | 9.31 |
| bf16 | `([torch.Size([32, 256]), torch.Size([2, 96, 256])], {'batch_info': None, 'num_slices': 3})` | 170.7 | 12.84 | 13.29 | 167.8 | 36.21 | 4.63 |

#### `clamp_position`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1])]` | 8.32 | 6.16 | 1.35 | 8.11 | 9.46 | 0.86 |
| bf16 | `[torch.Size([8])]` | 8.16 | 6.16 | 1.32 | 8.20 | 9.65 | 0.85 |
| bf16 | `[torch.Size([64])]` | 8.20 | 6.16 | 1.33 | 8.26 | 9.64 | 0.86 |
| bf16 | `[torch.Size([512])]` | 8.44 | 6.24 | 1.35 | 8.11 | 9.70 | 0.84 |
| bf16 | `[torch.Size([4096])]` | 8.16 | 6.20 | 1.32 | 8.18 | 9.70 | 0.84 |
| bf16 | `[torch.Size([16384])]` | 8.20 | 6.20 | 1.32 | 8.33 | 9.72 | 0.86 |

#### `compute_position`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1]), torch.Size([1]), 46]` | 58.64 | 6.24 | 9.40 | 62.91 | 15.20 | 4.14 |
| bf16 | `[torch.Size([8]), torch.Size([8]), 1917]` | 378.8 | 6.08 | 62.29 | 376.9 | 14.46 | 26.06 |
| bf16 | `[torch.Size([64]), torch.Size([64]), 17945]` | 2904.3 | 6.24 | 465.43 | 3298.3 | 14.45 | 228.29 |
| bf16 | `[torch.Size([256]), torch.Size([256]), 67882]` | 11623 | 6.28 | 1850.87 | 11753 | 14.28 | 823.00 |
| bf16 | `[torch.Size([1024]), torch.Size([1024]), 265109]` | 46518 | 6.40 | 7268.42 | 47531 | 16.19 | 2936.00 |

#### `compute_src2dst`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([8]), 8]` | 11.44 | 6.08 | 1.88 | 13.25 | 9.91 | 1.34 |
| bf16 | `[torch.Size([512]), 512]` | 14.84 | 6.12 | 2.42 | 13.22 | 10.09 | 1.31 |
| bf16 | `[torch.Size([8192]), 8192]` | 15.32 | 6.24 | 2.46 | 13.24 | 10.10 | 1.31 |
| bf16 | `[torch.Size([131072]), 131072]` | 16.28 | 6.56 | 2.48 | 12.36 | 9.84 | 1.26 |
| bf16 | `[torch.Size([1048576]), 1048576]` | 28.56 | 21.20 | 1.35 | 23.96 | 17.54 | 1.37 |

#### `concat_and_cast_mha_k`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 32, 192]), torch.Size([1, 32, 128]), torch.Size([1, 1, 64])]` | 9.04 | 6.20 | 1.46 | 6.57 | 13.25 | 0.50 |
| bf16 | `[torch.Size([8, 32, 192]), torch.Size([8, 32, 128]), torch.Size([8, 1, 64])]` | 9.36 | 6.20 | 1.51 | 5.91 | 13.35 | 0.44 |
| bf16 | `[torch.Size([64, 32, 192]), torch.Size([64, 32, 128]), torch.Size([64, 1, 64])]` | 9.92 | 6.16 | 1.61 | 6.03 | 13.35 | 0.45 |
| bf16 | `[torch.Size([512, 32, 192]), torch.Size([512, 32, 128]), torch.Size([512, 1, 64])]` | 12.40 | 6.84 | 1.81 | 8.78 | 13.38 | 0.66 |
| bf16 | `[torch.Size([4096, 32, 192]), torch.Size([4096, 32, 128]), torch.Size([4096, 1, 64])]` | 58.16 | 21.52 | 2.70 | 46.55 | 13.47 | 3.46 |

#### `concat_mla_absorb_q`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 128, 512]), torch.Size([1, 128, 64])]` | 8.76 | 6.24 | 1.40 | 4.89 | 11.02 | 0.44 |
| bf16 | `[torch.Size([8, 128, 512]), torch.Size([8, 128, 64])]` | 9.12 | 6.16 | 1.48 | 4.46 | 10.91 | 0.41 |
| bf16 | `[torch.Size([64, 128, 512]), torch.Size([64, 128, 64])]` | 13.08 | 7.44 | 1.76 | 7.94 | 10.89 | 0.73 |
| bf16 | `[torch.Size([512, 128, 512]), torch.Size([512, 128, 64])]` | 71.20 | 41.96 | 1.70 | 39.63 | 22.43 | 1.77 |
| bf16 | `[torch.Size([4096, 128, 512]), torch.Size([4096, 128, 64])]` | 445.0 | 218.0 | 2.04 | 419.9 | 200.0 | 2.10 |

#### `concat_mla_k`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 128, 192]), torch.Size([1, 128, 128]), torch.Size([1, 1, 64])]` | 9.32 | 6.12 | 1.52 | 6.58 | 15.96 | 0.41 |
| bf16 | `[torch.Size([8, 128, 192]), torch.Size([8, 128, 128]), torch.Size([8, 1, 64])]` | 9.84 | 6.12 | 1.61 | 5.90 | 16.06 | 0.37 |
| bf16 | `[torch.Size([64, 128, 192]), torch.Size([64, 128, 128]), torch.Size([64, 1, 64])]` | 10.80 | 6.48 | 1.67 | 6.02 | 16.18 | 0.37 |
| bf16 | `[torch.Size([512, 128, 192]), torch.Size([512, 128, 128]), torch.Size([512, 1, 64])]` | 32.04 | 11.72 | 2.73 | 25.57 | 15.88 | 1.61 |
| bf16 | `[torch.Size([4096, 128, 192]), torch.Size([4096, 128, 128]), torch.Size([4096, 1, 64])]` | 194.0 | 73.32 | 2.65 | 175.2 | 55.68 | 3.15 |

#### `context_attention`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | `[torch.Size([128, 32, 128]), torch.Size([128, 32, 128]), torch.Size([128, 32, 128]), torch.Size([1]), torch.Size([1]), 128, True]` | 127.1 | 49.08 | 2.59 | 122.3 | 44.44 | 2.75 |
| fp32 | `[torch.Size([2048, 32, 128]), torch.Size([2048, 32, 128]), torch.Size([2048, 32, 128]), torch.Size([1]), torch.Size([1]), 2048, True]` | 1434.8 | 1004.3 | 1.43 | 1453.7 | 903.8 | 1.61 |
| fp32 | `[torch.Size([1024, 32, 128]), torch.Size([1024, 32, 128]), torch.Size([1024, 32, 128]), torch.Size([8]), torch.Size([8]), 128, True]` | 962.6 | 75.60 | 12.73 | 994.9 | 71.54 | 13.91 |
| fp32 | `[torch.Size([16384, 32, 128]), torch.Size([16384, 32, 128]), torch.Size([16384, 32, 128]), torch.Size([8]), torch.Size([8]), 2048, True]` | 11392 | 6695.5 | 1.70 | 11415 | 6647.5 | 1.72 |
| fp32 | `[torch.Size([8192, 32, 128]), torch.Size([8192, 32, 128]), torch.Size([8192, 32, 128]), torch.Size([64]), torch.Size([64]), 128, True]` | 7320.3 | 335.0 | 21.85 | 8330.7 | 374.7 | 22.24 |
| fp32 | `[torch.Size([131072, 32, 128]), torch.Size([131072, 32, 128]), torch.Size([131072, 32, 128]), torch.Size([64]), torch.Size([64]), 2048, True]` | 91005 | 56014 | 1.62 | 91126 | 56039 | 1.63 |
| fp32 | `[torch.Size([16, 4, 128]), torch.Size([16, 4, 128]), torch.Size([16, 4, 128]), torch.Size([2]), torch.Size([2]), 8, True]` | 241.7 | 34.84 | 6.94 | 230.8 | 33.33 | 6.92 |
| fp32 | `[torch.Size([90, 4, 96]), torch.Size([90, 4, 96]), torch.Size([90, 4, 96]), torch.Size([3]), torch.Size([3]), 30, True]` | 356.4 | 35.48 | 10.04 | 394.6 | 33.46 | 11.79 |
| fp32 | `[torch.Size([20, 4, 80]), torch.Size([20, 4, 80]), torch.Size([20, 4, 80]), torch.Size([1]), torch.Size([1]), 20, True]` | 125.8 | 34.88 | 3.61 | 123.4 | 33.57 | 3.68 |
| fp32 | `[torch.Size([9, 4, 13]), torch.Size([9, 4, 13]), torch.Size([9, 4, 13]), torch.Size([1]), torch.Size([1]), 9, True]` | 133.7 | 32.56 | 4.10 | 122.4 | 33.58 | 3.64 |

#### `conv_window_scatter_with_mask`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | `[torch.Size([8, 512, 128, 3]), torch.Size([8, 8, 4, 128, 3]), torch.Size([8]), torch.Size([8])]` | 84.64 | 6.24 | 13.56 | 85.52 | 13.99 | 6.11 |
| fp32 | `[torch.Size([8, 512, 128, 3]), torch.Size([8, 64, 4, 128, 3]), torch.Size([64]), torch.Size([64])]` | 89.00 | 6.28 | 14.17 | 86.87 | 14.17 | 6.13 |
| fp32 | `[torch.Size([8, 512, 128, 3]), torch.Size([8, 256, 4, 128, 3]), torch.Size([256]), torch.Size([256])]` | 91.28 | 6.64 | 13.75 | 87.95 | 14.01 | 6.28 |

#### `create_chunked_prefix_cache_kv_indices`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([256, 16384]), torch.Size([1]), torch.Size([1]), torch.Size([1]), torch.Size([2]), torch.Size([961])]` | 61.84 | 6.12 | 10.10 | 58.10 | 15.95 | 3.64 |
| bf16 | `[torch.Size([256, 16384]), torch.Size([8]), torch.Size([8]), torch.Size([8]), torch.Size([9]), torch.Size([5368])]` | 430.4 | 6.20 | 69.43 | 436.6 | 18.64 | 23.42 |
| bf16 | `[torch.Size([256, 16384]), torch.Size([32]), torch.Size([32]), torch.Size([32]), torch.Size([33]), torch.Size([33214])]` | 1706.4 | 6.24 | 273.46 | 1823.9 | 15.53 | 117.42 |
| bf16 | `[torch.Size([256, 16384]), torch.Size([128]), torch.Size([128]), torch.Size([128]), torch.Size([129]), torch.Size([123856])]` | 6827.2 | 6.28 | 1087.14 | 7286.7 | 20.27 | 359.55 |

#### `create_flashinfer_kv_indices`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([256, 8192]), torch.Size([1]), torch.Size([1]), torch.Size([2]), None, torch.Size([3237])]` | 48.64 | 6.08 | 8.00 | 44.78 | 14.45 | 3.10 |
| bf16 | `[torch.Size([256, 8192]), torch.Size([8]), torch.Size([8]), torch.Size([9]), None, torch.Size([16765])]` | 345.6 | 6.20 | 55.75 | 750.3 | 14.50 | 51.76 |
| bf16 | `[torch.Size([256, 8192]), torch.Size([32]), torch.Size([32]), torch.Size([33]), None, torch.Size([55391])]` | 1351.3 | 6.20 | 217.95 | 1389.2 | 19.79 | 70.20 |
| bf16 | `[torch.Size([256, 8192]), torch.Size([128]), torch.Size([128]), torch.Size([129]), None, torch.Size([277485])]` | 5506.3 | 6.28 | 876.80 | 6423.6 | 16.76 | 383.24 |

#### `create_flashmla_kv_indices`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([256, 131072]), torch.Size([1]), torch.Size([1]), None, torch.Size([1, 256]), 64]` | 42.04 | 6.08 | 6.91 | 39.63 | 13.07 | 3.03 |
| bf16 | `[torch.Size([256, 131072]), torch.Size([8]), torch.Size([8]), None, torch.Size([8, 256]), 64]` | 274.7 | 6.24 | 44.03 | 293.9 | 13.25 | 22.18 |
| bf16 | `[torch.Size([256, 131072]), torch.Size([32]), torch.Size([32]), None, torch.Size([32, 256]), 64]` | 1072.9 | 6.24 | 171.94 | 1163.0 | 13.36 | 87.04 |
| bf16 | `[torch.Size([256, 131072]), torch.Size([128]), torch.Size([128]), None, torch.Size([128, 256]), 64]` | 4290.4 | 6.28 | 683.18 | 4622.3 | 13.20 | 350.12 |

#### `dcp_lse_combine`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([2, 1, 16, 128]), torch.Size([2, 1, 16]), True, True]` | 62.02 | 6.24 | 9.94 | 77.44 | 17.75 | 4.36 |
| bf16 | `[torch.Size([2, 64, 16, 128]), torch.Size([2, 64, 16]), True, True]` | 63.12 | 6.24 | 10.12 | 78.55 | 17.07 | 4.60 |
| bf16 | `[torch.Size([4, 1, 16, 128]), torch.Size([4, 1, 16]), True, True]` | 61.64 | 6.24 | 9.88 | 84.42 | 17.12 | 4.93 |
| bf16 | `[torch.Size([4, 64, 16, 128]), torch.Size([4, 64, 16]), True, True]` | 63.92 | 6.24 | 10.24 | 77.86 | 17.37 | 4.48 |
| bf16 | `[torch.Size([8, 1, 16, 128]), torch.Size([8, 1, 16]), True, True]` | 64.44 | 6.24 | 10.33 | 81.15 | 17.00 | 4.77 |
| bf16 | `[torch.Size([8, 64, 16, 128]), torch.Size([8, 64, 16]), True, True]` | 59.78 | 6.28 | 9.52 | 78.29 | 17.69 | 4.43 |
| bf16 | `[torch.Size([2, 1024, 16, 128]), torch.Size([2, 1024, 16]), True, True]` | 73.36 | 8.44 | 8.69 | 77.21 | 17.23 | 4.48 |
| bf16 | `[torch.Size([4, 1024, 16, 128]), torch.Size([4, 1024, 16]), True, True]` | 86.28 | 10.08 | 8.56 | 77.35 | 17.23 | 4.49 |
| bf16 | `[torch.Size([8, 1024, 16, 128]), torch.Size([8, 1024, 16]), True, True]` | 112.7 | 13.92 | 8.10 | 96.18 | 17.16 | 5.60 |

#### `decode_attention`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 32, 128]), torch.Size([2048, 8, 128]), torch.Size([2048, 8, 128]), torch.Size([2]), torch.Size([2048]), 0.08838834764831843]` | 148.8 | 56.76 | 2.62 | 145.0 | 40.85 | 3.55 |
| bf16 | `[torch.Size([8, 32, 128]), torch.Size([16384, 8, 128]), torch.Size([16384, 8, 128]), torch.Size([9]), torch.Size([16384]), 0.08838834764831843]` | 1045.7 | 73.12 | 14.30 | 1074.4 | 50.44 | 21.30 |
| bf16 | `[torch.Size([64, 32, 128]), torch.Size([32768, 8, 128]), torch.Size([32768, 8, 128]), torch.Size([65]), torch.Size([32768]), 0.08838834764831843]` | 8775.6 | 54.32 | 161.55 | 8186.8 | 24.64 | 332.24 |
| bf16 | `[torch.Size([512, 32, 128]), torch.Size([65536, 8, 128]), torch.Size([65536, 8, 128]), torch.Size([513]), torch.Size([65536]), 0.08838834764831843]` | 63977 | 87.80 | 728.66 | 65131 | 56.37 | 1155.34 |
| bf16 | `[torch.Size([4096, 32, 128]), torch.Size([524288, 8, 128]), torch.Size([524288, 8, 128]), torch.Size([4097]), torch.Size([524288]), 0.08838834764831843]` | 512408 | 509.4 | 1005.90 | 568880 | 517.4 | 1099.46 |
| bf16 | `[torch.Size([2, 4, 64]), torch.Size([20, 4, 64]), torch.Size([20, 4, 64]), torch.Size([3]), torch.Size([20]), 0.125]` | 232.0 | 7.16 | 32.40 | 225.2 | 16.86 | 13.36 |
| bf16 | `[torch.Size([2, 4, 64]), torch.Size([20, 2, 64]), torch.Size([20, 2, 64]), torch.Size([3]), torch.Size([20]), 0.125]` | 263.4 | 7.12 | 37.00 | 258.9 | 16.71 | 15.49 |
| bf16 | `[torch.Size([2, 4, 80]), torch.Size([20, 4, 80]), torch.Size([20, 4, 80]), torch.Size([3]), torch.Size([20]), 0.11180339887498948]` | 232.9 | 7.36 | 31.64 | 231.8 | 16.88 | 13.73 |
| bf16 | `[torch.Size([2, 16, 512]), torch.Size([256, 1, 512]), torch.Size([256, 1, 512]), torch.Size([3]), torch.Size([256]), 0.044194173824159216]` | 267.9 | 35.44 | 7.56 | 269.2 | 30.07 | 8.96 |

#### `decode_grouped_attention`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 128, 128]), torch.Size([2048, 1, 128]), torch.Size([2048, 1, 128]), torch.Size([2]), torch.Size([2048]), 0.08838834764831843]` | 316.7 | 66.12 | 4.79 | 300.5 | 52.00 | 5.78 |
| bf16 | `[torch.Size([8, 128, 128]), torch.Size([16384, 1, 128]), torch.Size([16384, 1, 128]), torch.Size([9]), torch.Size([16384]), 0.08838834764831843]` | 2381.5 | 85.84 | 27.74 | 2394.5 | 51.49 | 46.51 |
| bf16 | `[torch.Size([64, 128, 128]), torch.Size([32768, 1, 128]), torch.Size([32768, 1, 128]), torch.Size([65]), torch.Size([32768]), 0.08838834764831843]` | 8199.2 | 37.76 | 217.14 | 8776.5 | 31.71 | 276.77 |
| bf16 | `[torch.Size([512, 128, 128]), torch.Size([65536, 1, 128]), torch.Size([65536, 1, 128]), torch.Size([513]), torch.Size([65536]), 0.08838834764831843]` | 64372 | 36.96 | 1741.62 | 68602 | 30.20 | 2271.88 |
| bf16 | `[torch.Size([4096, 128, 128]), torch.Size([524288, 1, 128]), torch.Size([524288, 1, 128]), torch.Size([4097]), torch.Size([524288]), 0.08838834764831843]` | 509524 | 221.7 | 2298.03 | 545238 | 244.7 | 2227.96 |
| bf16 | `[torch.Size([2, 32, 64]), torch.Size([20, 1, 64]), torch.Size([20, 1, 64]), torch.Size([3]), torch.Size([20]), 0.125]` | 259.6 | 8.84 | 29.37 | 251.0 | 16.68 | 15.05 |
| bf16 | `[torch.Size([2, 128, 64]), torch.Size([20, 1, 64]), torch.Size([20, 1, 64]), torch.Size([3]), torch.Size([20]), 0.125]` | 264.4 | 8.92 | 29.64 | 255.7 | 16.96 | 15.07 |
| bf16 | `[torch.Size([2, 32, 80]), torch.Size([20, 4, 80]), torch.Size([20, 4, 80]), torch.Size([3]), torch.Size([20]), 0.11180339887498948]` | 278.2 | 12.24 | 22.73 | 253.8 | 16.98 | 14.95 |
| bf16 | `[torch.Size([2, 128, 512]), torch.Size([256, 8, 512]), torch.Size([256, 8, 512]), torch.Size([3]), torch.Size([256]), 0.044194173824159216]` | 285.3 | 108.5 | 2.63 | 266.7 | 70.09 | 3.80 |

#### `deepep_permute`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 7168]), torch.Size([8, 7168]), torch.Size([1, 8]), torch.Size([1, 8]), 8, 7168]` | 88.84 | 6.24 | 14.24 | 90.70 | 10.64 | 8.52 |
| bf16 | `[torch.Size([8, 7168]), torch.Size([64, 7168]), torch.Size([8, 8]), torch.Size([8, 8]), 8, 7168]` | 91.52 | 6.28 | 14.57 | 93.01 | 10.78 | 8.63 |
| bf16 | `[torch.Size([64, 7168]), torch.Size([512, 7168]), torch.Size([64, 8]), torch.Size([64, 8]), 8, 7168]` | 105.6 | 6.68 | 15.80 | 96.71 | 10.55 | 9.17 |
| bf16 | `[torch.Size([512, 7168]), torch.Size([4096, 7168]), torch.Size([512, 8]), torch.Size([512, 8]), 8, 7168]` | 223.7 | 16.60 | 13.48 | 205.4 | 12.09 | 16.99 |
| bf16 | `[torch.Size([2048, 7168]), torch.Size([16384, 7168]), torch.Size([2048, 8]), torch.Size([2048, 8]), 8, 7168]` | 758.9 | 58.16 | 13.05 | 736.5 | 52.98 | 13.90 |

#### `deepep_post_reorder`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([8, 7168]), torch.Size([1, 7168]), torch.Size([1, 8]), torch.Size([1, 8]), torch.Size([1, 8]), 8, 7168, 1.0]` | 371.1 | 6.08 | 61.03 | 437.8 | 17.44 | 25.10 |
| bf16 | `[torch.Size([64, 7168]), torch.Size([8, 7168]), torch.Size([8, 8]), torch.Size([8, 8]), torch.Size([8, 8]), 8, 7168, 1.0]` | 439.1 | 6.24 | 70.37 | 466.2 | 16.03 | 29.09 |
| bf16 | `[torch.Size([512, 7168]), torch.Size([64, 7168]), torch.Size([64, 8]), torch.Size([64, 8]), torch.Size([64, 8]), 8, 7168, 1.0]` | 439.9 | 6.28 | 70.05 | 482.6 | 13.98 | 34.52 |
| bf16 | `[torch.Size([4096, 7168]), torch.Size([512, 7168]), torch.Size([512, 8]), torch.Size([512, 8]), torch.Size([512, 8]), 8, 7168, 1.0]` | 405.4 | 14.92 | 27.17 | 450.9 | 13.98 | 32.24 |
| bf16 | `[torch.Size([16384, 7168]), torch.Size([2048, 7168]), torch.Size([2048, 8]), torch.Size([2048, 8]), torch.Size([2048, 8]), 8, 7168, 1.0]` | 822.9 | 84.16 | 9.78 | 840.2 | 35.76 | 23.50 |

#### `dequantize_k_cache_fast`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp8 | `{'quant_k_cache': torch.Size([1, 656]), 'group_size': 128}` | 44.52 | 6.08 | 7.32 | 72.51 | 9.99 | 7.26 |
| fp8 | `{'quant_k_cache': torch.Size([128, 656]), 'group_size': 128}` | 49.48 | 6.20 | 7.98 | 78.33 | 11.02 | 7.11 |
| fp8 | `{'quant_k_cache': torch.Size([2048, 656]), 'group_size': 128}` | 56.52 | 6.36 | 8.89 | 79.09 | 10.94 | 7.23 |
| fp8 | `{'quant_k_cache': torch.Size([8192, 656]), 'group_size': 128}` | 68.24 | 9.68 | 7.05 | 78.73 | 10.30 | 7.64 |
| fp8 | `{'quant_k_cache': torch.Size([37, 656]), 'group_size': 128}` | 51.00 | 6.24 | 8.17 | 79.62 | 10.94 | 7.28 |
| fp8 | `{'quant_k_cache': torch.Size([256, 656]), 'group_size': 128}` | 52.76 | 6.24 | 8.46 | 79.72 | 10.98 | 7.26 |
| fp8 | `{'quant_k_cache': torch.Size([4096, 656]), 'group_size': 128}` | 60.28 | 7.32 | 8.24 | 78.69 | 10.38 | 7.58 |

#### `dequantize_k_cache_paged`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp8 | `{'quant_k_cache': torch.Size([2048, 1, 656]), 'page_table_1_flattened': torch.Size([1]), 'group_size': 128}` | 58.96 | 6.20 | 9.51 | 76.75 | 8.90 | 8.63 |
| fp8 | `{'quant_k_cache': torch.Size([2048, 1, 656]), 'page_table_1_flattened': torch.Size([128]), 'group_size': 128}` | 64.44 | 6.20 | 10.39 | 76.90 | 8.83 | 8.71 |
| fp8 | `{'quant_k_cache': torch.Size([2048, 1, 656]), 'page_table_1_flattened': torch.Size([2048]), 'group_size': 128}` | 59.44 | 6.40 | 9.29 | 75.78 | 8.72 | 8.69 |
| fp8 | `{'quant_k_cache': torch.Size([2048, 1, 656]), 'page_table_1_flattened': torch.Size([8192]), 'group_size': 128}` | 76.96 | 8.20 | 9.39 | 76.80 | 9.51 | 8.07 |
| fp8 | `{'quant_k_cache': torch.Size([2048, 1, 656]), 'page_table_1_flattened': torch.Size([37]), 'group_size': 128}` | 66.76 | 6.20 | 10.77 | 75.63 | 8.79 | 8.60 |
| fp8 | `{'quant_k_cache': torch.Size([2048, 1, 656]), 'page_table_1_flattened': torch.Size([256]), 'group_size': 128}` | 65.24 | 6.24 | 10.46 | 77.04 | 8.81 | 8.75 |
| fp8 | `{'quant_k_cache': torch.Size([2048, 1, 656]), 'page_table_1_flattened': torch.Size([4096]), 'group_size': 128}` | 66.60 | 6.84 | 9.74 | 75.08 | 9.41 | 7.97 |

#### `draft_topk1`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | `[torch.Size([1, 151936]), torch.Size([1]), torch.Size([1, 4]), 0]` | 26.12 | 13.92 | 1.88 | 25.11 | 37.75 | 0.67 |
| fp32 | `[torch.Size([8, 151936]), torch.Size([8]), torch.Size([8, 4]), 0]` | 70.36 | 14.16 | 4.97 | 41.08 | 37.69 | 1.09 |
| fp32 | `[torch.Size([64, 151936]), torch.Size([64]), torch.Size([64, 4]), 0]` | 75.96 | 15.20 | 5.00 | 53.42 | 38.01 | 1.41 |
| fp32 | `[torch.Size([512, 151936]), torch.Size([512]), torch.Size([512, 4]), 0]` | 109.1 | 91.68 | 1.19 | 78.82 | 47.87 | 1.65 |
| fp32 | `[torch.Size([1, 32000]), torch.Size([1]), None, 0]` | 21.36 | 13.88 | 1.54 | 14.07 | 21.74 | 0.65 |
| fp32 | `[torch.Size([37, 12000]), torch.Size([37]), torch.Size([37, 4]), 2]` | 20.84 | 8.60 | 2.42 | 22.24 | 23.72 | 0.94 |
| fp32 | `[torch.Size([129, 8692]), torch.Size([129]), None, 0]` | 16.20 | 8.64 | 1.88 | 13.55 | 21.85 | 0.62 |

#### `dsv3_fused_a_gemm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 7168]), torch.Size([7168, 2112])]` | 48.90 | 9.88 | 4.95 | 38.17 | 12.06 | 3.16 |
| bf16 | `[torch.Size([2, 7168]), torch.Size([7168, 2112])]` | 46.00 | 18.52 | 2.48 | 37.83 | 12.61 | 3.00 |
| bf16 | `[torch.Size([4, 7168]), torch.Size([7168, 2112])]` | 47.40 | 15.64 | 3.03 | 37.85 | 12.08 | 3.13 |
| bf16 | `[torch.Size([8, 7168]), torch.Size([7168, 2112])]` | 47.60 | 18.60 | 2.56 | 37.98 | 14.84 | 2.56 |
| bf16 | `[torch.Size([16, 7168]), torch.Size([7168, 2112])]` | 50.84 | 19.68 | 2.58 | 40.90 | 15.26 | 2.68 |

#### `dsv3_router_gemm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'hidden_states': torch.Size([1, 7168]), 'router_weights': torch.Size([256, 7168]), 'out_dtype': torch.float32}` | 21.04 | 6.24 | 3.37 | 26.41 | 12.41 | 2.13 |
| bf16 | `{'hidden_states': torch.Size([1, 7168]), 'router_weights': torch.Size([384, 7168]), 'out_dtype': torch.float32}` | 25.36 | 6.32 | 4.01 | 24.97 | 12.39 | 2.02 |
| bf16 | `{'hidden_states': torch.Size([2, 7168]), 'router_weights': torch.Size([256, 7168]), 'out_dtype': torch.float32}` | 21.00 | 6.56 | 3.20 | 25.91 | 12.51 | 2.07 |
| bf16 | `{'hidden_states': torch.Size([2, 7168]), 'router_weights': torch.Size([384, 7168]), 'out_dtype': torch.float32}` | 24.16 | 6.88 | 3.51 | 26.98 | 12.44 | 2.17 |
| bf16 | `{'hidden_states': torch.Size([4, 7168]), 'router_weights': torch.Size([256, 7168]), 'out_dtype': torch.float32}` | 21.04 | 7.84 | 2.68 | 25.68 | 12.36 | 2.08 |
| bf16 | `{'hidden_states': torch.Size([4, 7168]), 'router_weights': torch.Size([384, 7168]), 'out_dtype': torch.float32}` | 25.60 | 8.76 | 2.92 | 24.60 | 12.30 | 2.00 |
| bf16 | `{'hidden_states': torch.Size([8, 7168]), 'router_weights': torch.Size([256, 7168]), 'out_dtype': torch.float32}` | 21.28 | 10.84 | 1.96 | 25.03 | 12.35 | 2.03 |
| bf16 | `{'hidden_states': torch.Size([8, 7168]), 'router_weights': torch.Size([384, 7168]), 'out_dtype': torch.float32}` | 25.92 | 13.04 | 1.99 | 25.10 | 12.43 | 2.02 |
| bf16 | `{'hidden_states': torch.Size([16, 7168]), 'router_weights': torch.Size([256, 7168]), 'out_dtype': torch.float32}` | 22.96 | 11.28 | 2.04 | 25.16 | 12.31 | 2.04 |
| bf16 | `{'hidden_states': torch.Size([16, 7168]), 'router_weights': torch.Size([384, 7168]), 'out_dtype': torch.float32}` | 27.64 | 12.92 | 2.14 | 24.88 | 12.55 | 1.98 |
| bf16 | `{'hidden_states': torch.Size([1, 7168]), 'router_weights': torch.Size([128, 7168]), 'out_dtype': torch.float32}` | 18.36 | 6.24 | 2.94 | 24.81 | 12.35 | 2.01 |
| bf16 | `{'hidden_states': torch.Size([16, 7168]), 'router_weights': torch.Size([512, 7168]), 'out_dtype': torch.float32}` | 29.88 | 13.12 | 2.28 | 25.53 | 12.40 | 2.06 |
| bf16 | `{'hidden_states': torch.Size([8, 7168]), 'router_weights': torch.Size([64, 7168]), 'out_dtype': torch.float32}` | 17.60 | 6.84 | 2.57 | 24.68 | 12.30 | 2.01 |

#### `embedding_lora_a`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([4096]), torch.Size([4, 32, 32000])], {'batch_info': None, 'vocab_size': 32000, 'extra_embeddings': None})` | 535.8 | 7.04 | 76.11 | 532.2 | 16.61 | 32.03 |
| bf16 | `([torch.Size([8192]), torch.Size([2, 64, 128256])], {'batch_info': None, 'vocab_size': 128256, 'extra_embeddings': None})` | 270.6 | 11.16 | 24.25 | 267.0 | 16.59 | 16.09 |
| bf16 | `([torch.Size([5]), torch.Size([1, 16, 128])], {'batch_info': None, 'vocab_size': 128, 'extra_embeddings': None})` | 71.76 | 6.20 | 11.57 | 69.56 | 16.39 | 4.24 |
| bf16 | `([torch.Size([22]), torch.Size([2, 32, 512])], {'batch_info': None, 'vocab_size': 512, 'extra_embeddings': None})` | 226.5 | 6.20 | 36.53 | 227.3 | 16.55 | 13.74 |
| bf16 | `([torch.Size([13]), torch.Size([2, 16, 256])], {'batch_info': None, 'vocab_size': 256, 'extra_embeddings': torch.Size([2, 8, 16])})` | 168.4 | 6.20 | 27.17 | 166.7 | 16.52 | 10.09 |

#### `ep_gather`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([16, 4096]), torch.Size([1, 8]), torch.Size([1, 8]), torch.Size([1, 8]), torch.Size([1, 4096])]` | 47.40 | 6.12 | 7.75 | 76.39 | 10.97 | 6.97 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([8, 8]), torch.Size([8, 8]), torch.Size([8, 8]), torch.Size([8, 4096])]` | 46.36 | 6.24 | 7.43 | 79.52 | 10.83 | 7.34 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([64, 8]), torch.Size([64, 8]), torch.Size([64, 8]), torch.Size([64, 4096])]` | 64.68 | 6.56 | 9.86 | 84.45 | 10.88 | 7.76 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([512, 8]), torch.Size([512, 8]), torch.Size([512, 8]), torch.Size([512, 4096])]` | 157.8 | 9.36 | 16.86 | 143.0 | 10.96 | 13.05 |
| bf16 | `[torch.Size([32768, 4096]), torch.Size([4096, 8]), torch.Size([4096, 8]), torch.Size([4096, 8]), torch.Size([4096, 4096])]` | 1064.6 | 55.40 | 19.22 | 1035.9 | 50.16 | 20.65 |

#### `ep_scatter`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp8 | `[torch.Size([64, 2048]), torch.Size([64, 16]), torch.Size([64, 8]), torch.Size([8]), torch.Size([8]), torch.Size([8]), torch.Size([1024, 2048]), torch.Size([1024, 16]), torch.Size([1024]), torch.Size([64, 8])]` | 26469 | 10.12 | 2615.53 | 26443 | 27.20 | 972.01 |
| fp8 | `[torch.Size([512, 2048]), torch.Size([512, 16]), torch.Size([512, 8]), torch.Size([8]), torch.Size([8]), torch.Size([8]), torch.Size([4480, 2048]), torch.Size([4480, 16]), torch.Size([4480]), torch.Size([512, 8])]` | 205451 | 55.64 | 3692.51 | 210968 | 53.45 | 3946.80 |
| fp8 | `[torch.Size([4096, 2048]), torch.Size([4096, 16]), torch.Size([4096, 8]), torch.Size([8]), torch.Size([8]), torch.Size([8]), torch.Size([33280, 2048]), torch.Size([33280, 16]), torch.Size([33280]), torch.Size([4096, 8])]` | 1737452 | 382.4 | 4543.99 | 1889195 | 380.6 | 4963.88 |

#### `ernie45_rope_fused`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 1024]), torch.Size([1, 256]), torch.Size([4096, 128]), torch.Size([3, 1]), [16, 16, 32], 128, 128]` | 147.9 | 6.20 | 23.86 | 160.8 | 17.71 | 9.08 |
| bf16 | `[torch.Size([128, 1024]), torch.Size([128, 256]), torch.Size([4096, 128]), torch.Size([3, 128]), [16, 16, 32], 128, 128]` | 154.4 | 6.28 | 24.58 | 165.0 | 17.69 | 9.33 |
| bf16 | `[torch.Size([2048, 1024]), torch.Size([2048, 256]), torch.Size([4096, 128]), torch.Size([3, 2048]), [16, 16, 32], 128, 128]` | 159.2 | 8.00 | 19.91 | 160.9 | 17.69 | 9.09 |
| bf16 | `[torch.Size([8192, 1024]), torch.Size([8192, 256]), torch.Size([4096, 128]), torch.Size([3, 8192]), [16, 16, 32], 128, 128]` | 206.4 | 18.84 | 10.96 | 182.9 | 17.78 | 10.29 |
| bf16 | `[torch.Size([1, 256]), torch.Size([1, 64]), torch.Size([4096, 64]), torch.Size([3, 1]), [8, 8, 16], 64, 64]` | 139.4 | 6.20 | 22.49 | 161.9 | 17.82 | 9.09 |
| bf16 | `[torch.Size([37, 1024]), torch.Size([37, 256]), torch.Size([4096, 128]), torch.Size([3, 37]), [16, 16, 32], 128, 128]` | 142.8 | 6.20 | 23.04 | 170.1 | 17.86 | 9.52 |
| bf16 | `[torch.Size([129, 2048]), torch.Size([129, 256]), torch.Size([4096, 64]), torch.Size([3, 129]), [8, 8, 16], 128, 64]` | 143.7 | 6.28 | 22.88 | 171.5 | 17.89 | 9.58 |

#### `extend_attention`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([362, 32, 128]), torch.Size([362, 8, 128]), torch.Size([362, 8, 128]), torch.Size([670, 8, 128]), torch.Size([670, 8, 128]), torch.Size([2]), torch.Size([2]), torch.Size([308]), 362]` | 275.0 | 48.56 | 5.66 | 266.3 | 52.25 | 5.10 |
| bf16 | `[torch.Size([4335, 32, 128]), torch.Size([4335, 8, 128]), torch.Size([4335, 8, 128]), torch.Size([8816, 8, 128]), torch.Size([8816, 8, 128]), torch.Size([9]), torch.Size([9]), torch.Size([4481]), 838]` | 3384.5 | 758.2 | 4.46 | 4952.7 | 733.0 | 6.76 |
| bf16 | `[torch.Size([8462, 32, 128]), torch.Size([8462, 8, 128]), torch.Size([8462, 8, 128]), torch.Size([16660, 8, 128]), torch.Size([16660, 8, 128]), torch.Size([65]), torch.Size([65]), torch.Size([8198]), 255]` | 14071 | 424.3 | 33.16 | 19830 | 423.2 | 46.85 |
| bf16 | `[torch.Size([15972, 32, 128]), torch.Size([15972, 8, 128]), torch.Size([15972, 8, 128]), torch.Size([32612, 8, 128]), torch.Size([32612, 8, 128]), torch.Size([257]), torch.Size([257]), torch.Size([16640]), 127]` | 56565 | 655.8 | 86.26 | 57099 | 644.7 | 88.56 |
| bf16 | `[torch.Size([246, 12, 128]), torch.Size([246, 4, 128]), torch.Size([246, 4, 128]), torch.Size([554, 4, 128]), torch.Size([554, 4, 128]), torch.Size([5]), torch.Size([5]), torch.Size([308]), 96]` | 845.7 | 25.76 | 32.83 | 917.3 | 53.02 | 17.30 |
| bf16 | `[torch.Size([246, 12, 80]), torch.Size([246, 4, 80]), torch.Size([246, 4, 80]), torch.Size([554, 4, 80]), torch.Size([554, 4, 80]), torch.Size([5]), torch.Size([5]), torch.Size([308]), 96]` | 832.2 | 25.48 | 32.66 | 906.1 | 50.99 | 17.77 |
| bf16 | `[torch.Size([79, 8, 64]), torch.Size([79, 8, 64]), torch.Size([79, 8, 64]), torch.Size([154, 8, 64]), torch.Size([154, 8, 64]), torch.Size([3]), torch.Size([3]), torch.Size([75]), 53]` | 396.9 | 21.44 | 18.51 | 408.1 | 51.40 | 7.94 |

#### `fill_accept_out_cache_loc`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([8]), torch.Size([8]), torch.Size([8]), 8]` | 72.30 | 6.20 | 11.66 | 72.45 | 8.64 | 8.39 |
| bf16 | `[torch.Size([64]), torch.Size([64]), torch.Size([64]), 64]` | 65.68 | 6.16 | 10.66 | 72.09 | 8.86 | 8.14 |
| bf16 | `[torch.Size([512]), torch.Size([512]), torch.Size([512]), 512]` | 71.96 | 6.08 | 11.84 | 72.27 | 8.90 | 8.12 |
| bf16 | `[torch.Size([4096]), torch.Size([4096]), torch.Size([4096]), 4096]` | 68.92 | 6.24 | 11.04 | 74.28 | 9.15 | 8.12 |

#### `fill_bonus_tokens`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 8]), torch.Size([1]), torch.Size([1]), 8]` | 14.72 | 6.16 | 2.39 | 22.66 | 10.60 | 2.14 |
| bf16 | `[torch.Size([8, 8]), torch.Size([8]), torch.Size([8]), 8]` | 14.76 | 6.16 | 2.40 | 22.85 | 11.04 | 2.07 |
| bf16 | `[torch.Size([64, 8]), torch.Size([64]), torch.Size([64]), 8]` | 14.72 | 6.20 | 2.37 | 23.22 | 10.73 | 2.16 |
| bf16 | `[torch.Size([512, 8]), torch.Size([512]), torch.Size([512]), 8]` | 17.64 | 6.24 | 2.83 | 23.56 | 10.74 | 2.19 |
| bf16 | `[torch.Size([4096, 8]), torch.Size([4096]), torch.Size([4096]), 8]` | 18.68 | 6.24 | 2.99 | 23.60 | 11.60 | 2.03 |

#### `fixup_zero_kv`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([3, 16, 128]), torch.Size([3, 16]), torch.Size([1]), torch.Size([2]), 3]` | 39.44 | 6.04 | 6.53 | 37.87 | 14.53 | 2.61 |
| bf16 | `[torch.Size([20, 16, 128]), torch.Size([20, 16]), torch.Size([8]), torch.Size([9]), 4]` | 81.44 | 6.04 | 13.48 | 85.00 | 14.21 | 5.98 |
| bf16 | `[torch.Size([159, 16, 128]), torch.Size([159, 16]), torch.Size([64]), torch.Size([65]), 4]` | 661.7 | 6.24 | 106.05 | 660.4 | 14.41 | 45.82 |
| bf16 | `[torch.Size([1301, 16, 128]), torch.Size([1301, 16]), torch.Size([512]), torch.Size([513]), 4]` | 5373.6 | 6.44 | 834.42 | 5396.4 | 15.41 | 350.10 |
| bf16 | `[torch.Size([5133, 16, 128]), torch.Size([5133, 16]), torch.Size([2048]), torch.Size([2049]), 4]` | 20729 | 7.12 | 2911.33 | 20758 | 14.45 | 1436.75 |

#### `fla_layernorm_gated`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 2048]), torch.Size([1, 2048]), torch.Size([2048]), torch.Size([2048])], {'activation': 'swish', 'eps': 1e-05, 'is_rms_norm': True})` | 33.92 | 6.24 | 5.44 | 55.92 | 15.40 | 3.63 |
| bf16 | `([torch.Size([8, 2048]), torch.Size([8, 2048]), torch.Size([2048]), torch.Size([2048])], {'activation': 'swish', 'eps': 1e-05, 'is_rms_norm': True})` | 39.00 | 6.20 | 6.29 | 55.98 | 15.35 | 3.65 |
| bf16 | `([torch.Size([64, 2048]), torch.Size([64, 2048]), torch.Size([2048]), torch.Size([2048])], {'activation': 'swish', 'eps': 1e-05, 'is_rms_norm': True})` | 41.88 | 6.24 | 6.71 | 56.31 | 15.22 | 3.70 |
| bf16 | `([torch.Size([512, 2048]), torch.Size([512, 2048]), torch.Size([2048]), torch.Size([2048])], {'activation': 'swish', 'eps': 1e-05, 'is_rms_norm': True})` | 56.04 | 7.40 | 7.57 | 56.50 | 15.21 | 3.71 |
| bf16 | `([torch.Size([4096, 2048]), torch.Size([4096, 2048]), torch.Size([2048]), torch.Size([2048])], {'activation': 'swish', 'eps': 1e-05, 'is_rms_norm': True})` | 146.7 | 22.12 | 6.63 | 140.8 | 16.00 | 8.80 |
| bf16 | `([torch.Size([1, 64]), torch.Size([1, 64]), torch.Size([64]), torch.Size([64])], {'activation': 'swish', 'eps': 1e-05, 'is_rms_norm': True})` | 33.56 | 6.16 | 5.45 | 59.41 | 16.40 | 3.62 |
| bf16 | `([torch.Size([37, 256]), torch.Size([37, 256]), torch.Size([256]), torch.Size([256])], {'activation': 'sigmoid', 'eps': 1e-05, 'is_rms_norm': True})` | 39.36 | 6.20 | 6.35 | 52.02 | 15.35 | 3.39 |
| bf16 | `([torch.Size([83, 512]), torch.Size([83, 512]), torch.Size([512]), None], {'activation': 'swish', 'eps': 1e-05, 'is_rms_norm': False})` | 46.64 | 6.24 | 7.47 | 61.37 | 15.17 | 4.05 |

#### `fp8_per_token_to_per_tensor_quant`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp8 | `{'x': torch.Size([4, 256, 4096]), 'x_scale': torch.Size([4, 256, 32]), 'masked_m': torch.Size([4]), 'output_scale': torch.Size([1])}` | 175.1 | 7.60 | 23.04 | 176.9 | 9.95 | 17.77 |
| fp8 | `{'x': torch.Size([8, 256, 4096]), 'x_scale': torch.Size([8, 256, 32]), 'masked_m': torch.Size([8]), 'output_scale': torch.Size([1])}` | 309.0 | 10.56 | 29.27 | 314.0 | 9.92 | 31.65 |
| fp8 | `{'x': torch.Size([32, 256, 4096]), 'x_scale': torch.Size([32, 256, 32]), 'masked_m': torch.Size([32]), 'output_scale': torch.Size([1])}` | 1210.6 | 25.60 | 47.29 | 1211.0 | 22.91 | 52.87 |
| fp8 | `{'x': torch.Size([4, 256, 1024]), 'x_scale': torch.Size([4, 256, 8]), 'masked_m': torch.Size([4]), 'output_scale': torch.Size([1])}` | 175.6 | 6.28 | 27.97 | 161.6 | 9.77 | 16.53 |
| fp8 | `{'x': torch.Size([8, 256, 1024]), 'x_scale': torch.Size([8, 256, 8]), 'masked_m': torch.Size([8]), 'output_scale': torch.Size([1])}` | 334.0 | 7.36 | 45.37 | 312.7 | 9.83 | 31.82 |
| fp8 | `{'x': torch.Size([16, 256, 2048]), 'x_scale': torch.Size([16, 256, 16]), 'masked_m': torch.Size([16]), 'output_scale': torch.Size([1])}` | 604.6 | 10.72 | 56.40 | 603.9 | 9.82 | 61.47 |

#### `fp8_quantize`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'x': torch.Size([1, 1024]), 'scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 12.80 | 6.24 | 2.05 | 17.66 | 6.79 | 2.60 |
| bf16 | `{'x': torch.Size([1, 4096]), 'scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 12.64 | 6.12 | 2.07 | 17.85 | 6.94 | 2.57 |
| bf16 | `{'x': torch.Size([1, 8192]), 'scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 12.64 | 6.20 | 2.04 | 17.70 | 7.00 | 2.53 |
| bf16 | `{'x': torch.Size([8, 1024]), 'scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 12.80 | 6.20 | 2.06 | 17.91 | 7.09 | 2.52 |
| bf16 | `{'x': torch.Size([8, 4096]), 'scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 13.12 | 6.20 | 2.12 | 18.47 | 7.11 | 2.60 |
| bf16 | `{'x': torch.Size([8, 8192]), 'scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 13.20 | 6.20 | 2.13 | 18.36 | 7.08 | 2.59 |
| bf16 | `{'x': torch.Size([64, 1024]), 'scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 13.16 | 6.20 | 2.12 | 17.62 | 7.09 | 2.49 |
| bf16 | `{'x': torch.Size([64, 4096]), 'scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 13.88 | 6.24 | 2.22 | 18.18 | 7.31 | 2.49 |
| bf16 | `{'x': torch.Size([64, 8192]), 'scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 14.36 | 6.24 | 2.30 | 18.12 | 7.34 | 2.47 |
| bf16 | `{'x': torch.Size([512, 1024]), 'scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 14.32 | 6.24 | 2.29 | 17.64 | 7.32 | 2.41 |
| bf16 | `{'x': torch.Size([512, 4096]), 'scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 22.96 | 6.64 | 3.46 | 18.47 | 7.35 | 2.51 |
| bf16 | `{'x': torch.Size([512, 8192]), 'scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 31.68 | 8.52 | 3.72 | 28.79 | 7.31 | 3.94 |
| bf16 | `{'x': torch.Size([4096, 1024]), 'scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 30.96 | 8.52 | 3.63 | 28.79 | 7.35 | 3.92 |
| bf16 | `{'x': torch.Size([4096, 4096]), 'scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 75.52 | 23.20 | 3.26 | 68.42 | 17.88 | 3.83 |
| bf16 | `{'x': torch.Size([4096, 8192]), 'scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 145.0 | 39.36 | 3.68 | 131.6 | 35.54 | 3.70 |
| bf16 | `{'x': torch.Size([7, 128]), 'scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 13.00 | 6.20 | 2.10 | 17.39 | 6.88 | 2.53 |
| bf16 | `{'x': torch.Size([83, 512]), 'scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 13.36 | 6.20 | 2.15 | 17.67 | 6.92 | 2.55 |
| bf16 | `{'x': torch.Size([256, 4096]), 'scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 16.72 | 6.24 | 2.68 | 17.96 | 7.25 | 2.48 |

#### `fused_append_shared_experts`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 8]), torch.Size([1, 8]), 1, 0.25, 256]` | 13.24 | 6.04 | 2.19 | 20.10 | 12.01 | 1.67 |
| bf16 | `[torch.Size([8, 8]), torch.Size([8, 8]), 1, 0.25, 256]` | 13.44 | 6.04 | 2.23 | 19.73 | 12.02 | 1.64 |
| bf16 | `[torch.Size([64, 8]), torch.Size([64, 8]), 1, 0.25, 256]` | 14.60 | 6.20 | 2.35 | 19.95 | 12.09 | 1.65 |
| bf16 | `[torch.Size([512, 8]), torch.Size([512, 8]), 1, 0.25, 256]` | 19.80 | 6.16 | 3.21 | 21.19 | 12.21 | 1.73 |
| bf16 | `[torch.Size([4096, 8]), torch.Size([4096, 8]), 1, 0.25, 256]` | 20.64 | 6.20 | 3.33 | 21.10 | 12.18 | 1.73 |
| bf16 | `[torch.Size([16384, 8]), torch.Size([16384, 8]), 1, 0.25, 256]` | 20.72 | 6.28 | 3.30 | 21.37 | 12.23 | 1.75 |

#### `fused_dual_residual_rmsnorm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 1024]), torch.Size([1, 1024]), torch.Size([1024]), torch.Size([1024]), 1e-06]` | 53.28 | 6.24 | 8.54 | 79.33 | 15.84 | 5.01 |
| bf16 | `[torch.Size([1, 4096]), torch.Size([1, 4096]), torch.Size([4096]), torch.Size([4096]), 1e-06]` | 57.04 | 6.56 | 8.70 | 80.23 | 15.93 | 5.04 |
| bf16 | `[torch.Size([1, 8192]), torch.Size([1, 8192]), torch.Size([8192]), torch.Size([8192]), 1e-06]` | 55.08 | 7.88 | 6.99 | 82.57 | 16.01 | 5.16 |
| bf16 | `[torch.Size([8, 1024]), torch.Size([8, 1024]), torch.Size([1024]), torch.Size([1024]), 1e-06]` | 54.72 | 6.24 | 8.77 | 84.52 | 16.11 | 5.25 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([8, 4096]), torch.Size([4096]), torch.Size([4096]), 1e-06]` | 54.24 | 6.52 | 8.32 | 83.09 | 16.02 | 5.19 |
| bf16 | `[torch.Size([8, 8192]), torch.Size([8, 8192]), torch.Size([8192]), torch.Size([8192]), 1e-06]` | 55.20 | 7.88 | 7.01 | 83.75 | 16.14 | 5.19 |
| bf16 | `[torch.Size([64, 1024]), torch.Size([64, 1024]), torch.Size([1024]), torch.Size([1024]), 1e-06]` | 53.64 | 6.24 | 8.60 | 83.93 | 16.03 | 5.24 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([64, 4096]), torch.Size([4096]), torch.Size([4096]), 1e-06]` | 60.24 | 6.76 | 8.91 | 79.70 | 15.94 | 5.00 |
| bf16 | `[torch.Size([64, 8192]), torch.Size([64, 8192]), torch.Size([8192]), torch.Size([8192]), 1e-06]` | 60.44 | 8.20 | 7.37 | 79.58 | 15.82 | 5.03 |
| bf16 | `[torch.Size([512, 1024]), torch.Size([512, 1024]), torch.Size([1024]), torch.Size([1024]), 1e-06]` | 61.36 | 6.48 | 9.47 | 79.45 | 15.89 | 5.00 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([512, 4096]), torch.Size([4096]), torch.Size([4096]), 1e-06]` | 85.44 | 9.24 | 9.25 | 80.32 | 15.97 | 5.03 |
| bf16 | `[torch.Size([512, 8192]), torch.Size([512, 8192]), torch.Size([8192]), torch.Size([8192]), 1e-06]` | 105.2 | 13.52 | 7.78 | 95.06 | 16.05 | 5.92 |
| bf16 | `[torch.Size([4096, 1024]), torch.Size([4096, 1024]), torch.Size([1024]), torch.Size([1024]), 1e-06]` | 102.0 | 14.20 | 7.18 | 92.81 | 15.97 | 5.81 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([4096, 4096]), torch.Size([4096]), torch.Size([4096]), 1e-06]` | 248.8 | 37.60 | 6.62 | 245.7 | 24.45 | 10.05 |
| bf16 | `[torch.Size([4096, 8192]), torch.Size([4096, 8192]), torch.Size([8192]), torch.Size([8192]), 1e-06]` | 505.6 | 68.12 | 7.42 | 838.1 | 45.18 | 18.55 |
| bf16 | `[torch.Size([7, 16]), torch.Size([7, 16]), torch.Size([16]), torch.Size([16]), 1e-06]` | 45.68 | 6.16 | 7.42 | 92.54 | 16.45 | 5.63 |
| bf16 | `[torch.Size([83, 1024]), torch.Size([83, 1024]), torch.Size([1024]), torch.Size([1024]), 1e-06]` | 55.32 | 6.12 | 9.04 | 92.12 | 16.33 | 5.64 |
| bf16 | `[torch.Size([48, 3072]), torch.Size([48, 3072]), torch.Size([3072]), torch.Size([3072]), 1e-06]` | 58.68 | 6.48 | 9.06 | 93.54 | 16.17 | 5.79 |

#### `fused_eh_norm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 2048]), torch.Size([1, 2048]), torch.Size([2048]), torch.Size([2048])], {'eps': 1e-06})` | 48.48 | 6.12 | 7.92 | 78.37 | 13.17 | 5.95 |
| bf16 | `([torch.Size([1, 4096]), torch.Size([1, 4096]), torch.Size([4096]), torch.Size([4096])], {'eps': 1e-06})` | 48.64 | 6.20 | 7.85 | 75.05 | 13.25 | 5.66 |
| bf16 | `([torch.Size([1, 7168]), torch.Size([1, 7168]), torch.Size([7168]), torch.Size([7168])], {'eps': 1e-06})` | 51.56 | 6.20 | 8.32 | 78.67 | 13.34 | 5.90 |
| bf16 | `([torch.Size([8, 2048]), torch.Size([8, 2048]), torch.Size([2048]), torch.Size([2048])], {'eps': 1e-06})` | 51.08 | 6.08 | 8.40 | 80.02 | 13.33 | 6.00 |
| bf16 | `([torch.Size([8, 4096]), torch.Size([8, 4096]), torch.Size([4096]), torch.Size([4096])], {'eps': 1e-06})` | 57.68 | 6.20 | 9.30 | 79.37 | 13.18 | 6.02 |
| bf16 | `([torch.Size([8, 7168]), torch.Size([8, 7168]), torch.Size([7168]), torch.Size([7168])], {'eps': 1e-06})` | 69.54 | 6.20 | 11.22 | 79.69 | 13.21 | 6.03 |
| bf16 | `([torch.Size([64, 2048]), torch.Size([64, 2048]), torch.Size([2048]), torch.Size([2048])], {'eps': 1e-06})` | 55.44 | 6.24 | 8.88 | 81.68 | 13.26 | 6.16 |
| bf16 | `([torch.Size([64, 4096]), torch.Size([64, 4096]), torch.Size([4096]), torch.Size([4096])], {'eps': 1e-06})` | 60.72 | 6.28 | 9.67 | 82.30 | 13.53 | 6.08 |
| bf16 | `([torch.Size([64, 7168]), torch.Size([64, 7168]), torch.Size([7168]), torch.Size([7168])], {'eps': 1e-06})` | 76.24 | 6.36 | 11.99 | 80.93 | 13.30 | 6.08 |
| bf16 | `([torch.Size([512, 2048]), torch.Size([512, 2048]), torch.Size([2048]), torch.Size([2048])], {'eps': 1e-06})` | 74.44 | 6.64 | 11.21 | 77.54 | 13.28 | 5.84 |
| bf16 | `([torch.Size([512, 4096]), torch.Size([512, 4096]), torch.Size([4096]), torch.Size([4096])], {'eps': 1e-06})` | 87.84 | 7.52 | 11.68 | 81.31 | 13.24 | 6.14 |
| bf16 | `([torch.Size([512, 7168]), torch.Size([512, 7168]), torch.Size([7168]), torch.Size([7168])], {'eps': 1e-06})` | 120.0 | 9.76 | 12.30 | 110.1 | 13.35 | 8.25 |
| bf16 | `([torch.Size([4096, 2048]), torch.Size([4096, 2048]), torch.Size([2048]), torch.Size([2048])], {'eps': 1e-06})` | 170.0 | 16.72 | 10.17 | 156.0 | 13.67 | 11.42 |
| bf16 | `([torch.Size([4096, 4096]), torch.Size([4096, 4096]), torch.Size([4096]), torch.Size([4096])], {'eps': 1e-06})` | 311.8 | 26.32 | 11.85 | 296.4 | 23.47 | 12.63 |
| bf16 | `([torch.Size([4096, 7168]), torch.Size([4096, 7168]), torch.Size([7168]), torch.Size([7168])], {'eps': 1e-06})` | 504.4 | 45.72 | 11.03 | 484.6 | 38.55 | 12.57 |

#### `fused_gdn_gating`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | `[torch.Size([64]), torch.Size([1, 64]), torch.Size([1, 64]), torch.Size([64])]` | 20.84 | 6.08 | 3.43 | 38.54 | 17.14 | 2.25 |
| fp32 | `[torch.Size([64]), torch.Size([8, 64]), torch.Size([8, 64]), torch.Size([64])]` | 23.32 | 6.12 | 3.81 | 38.85 | 17.03 | 2.28 |
| fp32 | `[torch.Size([64]), torch.Size([64, 64]), torch.Size([64, 64]), torch.Size([64])]` | 24.80 | 6.20 | 4.00 | 38.27 | 17.16 | 2.23 |
| fp32 | `[torch.Size([64]), torch.Size([512, 64]), torch.Size([512, 64]), torch.Size([64])]` | 25.84 | 6.24 | 4.14 | 38.57 | 17.19 | 2.24 |
| fp32 | `[torch.Size([64]), torch.Size([4096, 64]), torch.Size([4096, 64]), torch.Size([64])]` | 27.88 | 6.40 | 4.36 | 38.51 | 17.28 | 2.23 |
| fp32 | `[torch.Size([4]), torch.Size([1, 4]), torch.Size([1, 4]), torch.Size([4])]` | 21.16 | 6.12 | 3.46 | 38.12 | 17.07 | 2.23 |
| fp32 | `[torch.Size([32]), torch.Size([37, 32]), torch.Size([37, 32]), torch.Size([32])]` | 24.68 | 6.20 | 3.98 | 38.84 | 17.28 | 2.25 |
| fp32 | `[torch.Size([8]), torch.Size([256, 8]), torch.Size([256, 8]), torch.Size([8])]` | 26.44 | 6.24 | 4.24 | 38.66 | 17.23 | 2.24 |

#### `fused_moe`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 2048]), torch.Size([64, 2816, 2048]), torch.Size([64, 2048, 1408]), [torch.Size([1, 8]), torch.Size([1, 8]), None]], {'activation': 'silu', 'routed_scaling_factor': 1.0})` | 1155.6 | 85.64 | 13.49 | 1134.2 | 103.9 | 10.92 |
| bf16 | `([torch.Size([8, 2048]), torch.Size([64, 2816, 2048]), torch.Size([64, 2048, 1408]), [torch.Size([8, 8]), torch.Size([8, 8]), None]], {'activation': 'silu', 'routed_scaling_factor': 1.0})` | 1912.4 | 223.8 | 8.55 | 1895.0 | 183.7 | 10.31 |
| bf16 | `([torch.Size([64, 2048]), torch.Size([64, 2816, 2048]), torch.Size([64, 2048, 1408]), [torch.Size([64, 8]), torch.Size([64, 8]), None]], {'activation': 'silu', 'routed_scaling_factor': 1.0})` | 9734.2 | 296.1 | 32.88 | 9719.0 | 255.2 | 38.09 |
| bf16 | `([torch.Size([512, 2048]), torch.Size([64, 2816, 2048]), torch.Size([64, 2048, 1408]), [torch.Size([512, 8]), torch.Size([512, 8]), None]], {'activation': 'silu', 'routed_scaling_factor': 1.0})` | 66775 | 451.2 | 147.98 | 66559 | 472.4 | 140.91 |
| bf16 | `([torch.Size([4096, 2048]), torch.Size([64, 2816, 2048]), torch.Size([64, 2048, 1408]), [torch.Size([4096, 8]), torch.Size([4096, 8]), None]], {'activation': 'silu', 'routed_scaling_factor': 1.0})` | 517333 | 2125.7 | 243.37 | 547998 | 2139.3 | 256.16 |

#### `fused_moe_dispatch_index`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 8]), 32, 8192]` | 54.68 | 6.12 | 8.93 | 60.54 | 13.00 | 4.66 |
| bf16 | `[torch.Size([8, 8]), 32, 8192]` | 58.12 | 6.12 | 9.50 | 58.78 | 12.95 | 4.54 |
| bf16 | `[torch.Size([64, 8]), 32, 8192]` | 90.00 | 6.12 | 14.71 | 93.48 | 13.14 | 7.12 |
| bf16 | `[torch.Size([512, 8]), 32, 8192]` | 348.9 | 6.92 | 50.41 | 348.4 | 13.08 | 26.62 |
| bf16 | `[torch.Size([4096, 8]), 32, 8192]` | 2569.7 | 11.60 | 221.53 | 2573.8 | 17.05 | 150.95 |

#### `fused_moe_gemm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 4096]), torch.Size([8, 4096, 4096]), torch.Size([1, 2]), torch.Size([1, 2]), 2]` | 254.2 | 49.92 | 5.09 | 238.0 | 32.73 | 7.27 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([8, 4096, 4096]), torch.Size([8, 2]), torch.Size([8, 2]), 2]` | 898.8 | 94.40 | 9.52 | 897.8 | 77.96 | 11.52 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([8, 4096, 4096]), torch.Size([64, 2]), torch.Size([64, 2]), 2]` | 6340.6 | 308.5 | 20.55 | 6471.5 | 314.3 | 20.59 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([8, 4096, 4096]), torch.Size([512, 2]), torch.Size([512, 2]), 2]` | 49258 | 1793.7 | 27.46 | 49910 | 1716.9 | 29.07 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([8, 4096, 4096]), torch.Size([4096, 2]), torch.Size([4096, 2]), 2]` | 367284 | 12716 | 28.88 | 401546 | 12527 | 32.06 |
| bf16 | `[torch.Size([8, 128]), torch.Size([4, 64, 128]), torch.Size([8, 2]), torch.Size([8, 2]), 2]` | 661.1 | 6.16 | 107.32 | 684.0 | 27.44 | 24.92 |
| bf16 | `[torch.Size([17, 256]), torch.Size([8, 128, 256]), torch.Size([17, 2]), torch.Size([17, 2]), 2]` | 1473.4 | 6.68 | 220.56 | 1557.1 | 22.67 | 68.68 |
| bf16 | `[torch.Size([5, 128]), torch.Size([4, 64, 128]), torch.Size([5, 1]), torch.Size([5, 1]), 1]` | 234.5 | 6.20 | 37.81 | 224.6 | 23.89 | 9.40 |

#### `fused_moe_router_cudacore`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 4096]), torch.Size([256, 4096]), 8, 0.0, None]` | 41.44 | 12.28 | 3.37 | 53.25 | 25.81 | 2.06 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([256, 4096]), 8, 0.0, None]` | 44.76 | 12.00 | 3.73 | 49.58 | 25.69 | 1.93 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([256, 4096]), 8, 0.0, None]` | 50.40 | 15.68 | 3.21 | 47.33 | 25.97 | 1.82 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([256, 4096]), 8, 0.0, None]` | 66.80 | 50.64 | 1.32 | 63.19 | 46.80 | 1.35 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([256, 4096]), 8, 0.0, None]` | 179.8 | 379.1 | 0.47 | 163.5 | 334.2 | 0.49 |
| bf16 | `[torch.Size([1, 64]), torch.Size([8, 64]), 1, 0.0, None]` | 27.00 | 6.08 | 4.44 | 42.03 | 16.05 | 2.62 |
| bf16 | `[torch.Size([37, 256]), torch.Size([16, 256]), 2, 30.0, None]` | 42.60 | 10.76 | 3.96 | 59.70 | 16.05 | 3.72 |
| bf16 | `[torch.Size([83, 512]), torch.Size([32, 512]), 3, 0.0, torch.Size([32])]` | 43.68 | 24.96 | 1.75 | 53.35 | 21.04 | 2.54 |

#### `fused_moe_router_tensorcore`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 4096]), torch.Size([256, 4096]), 2, 0.0, None]` | 41.20 | 10.28 | 4.01 | 49.03 | 80.53 | 0.61 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([256, 4096]), 2, 0.0, None]` | 42.96 | 9.40 | 4.57 | 50.51 | 33.31 | 1.52 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([256, 4096]), 2, 0.0, None]` | 49.00 | 35.16 | 1.39 | 46.00 | 41.31 | 1.11 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([256, 4096]), 2, 0.0, None]` | 63.68 | 50.04 | 1.27 | 61.13 | 46.39 | 1.32 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([256, 4096]), 2, 0.0, None]` | 177.3 | 131.0 | 1.35 | 161.2 | 119.1 | 1.35 |
| bf16 | `[torch.Size([1, 64]), torch.Size([8, 64]), 1, 0.0, None]` | 27.04 | 11.92 | 2.27 | 42.26 | 33.83 | 1.25 |
| bf16 | `[torch.Size([37, 256]), torch.Size([16, 256]), 2, 30.0, None]` | 42.28 | 21.56 | 1.96 | 63.01 | 41.52 | 1.52 |
| bf16 | `[torch.Size([83, 512]), torch.Size([32, 512]), 2, 0.0, torch.Size([32])]` | 43.68 | 23.34 | 1.87 | 53.98 | 42.16 | 1.28 |

#### `fused_norm_rope_inplace`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'kv': torch.Size([1, 576]), 'weight': torch.Size([576]), 'eps': 1e-06, 'freqs_cis': torch.Size([1, 32]), 'positions': None}` | 72.40 | 6.20 | 11.68 | 94.87 | 12.02 | 7.89 |
| bf16 | `{'kv': torch.Size([8, 576]), 'weight': torch.Size([576]), 'eps': 1e-06, 'freqs_cis': torch.Size([8, 32]), 'positions': None}` | 62.24 | 6.08 | 10.24 | 99.56 | 12.46 | 7.99 |
| bf16 | `{'kv': torch.Size([64, 576]), 'weight': torch.Size([576]), 'eps': 1e-06, 'freqs_cis': torch.Size([64, 32]), 'positions': None}` | 62.76 | 6.24 | 10.06 | 102.9 | 12.26 | 8.40 |
| bf16 | `{'kv': torch.Size([512, 576]), 'weight': torch.Size([576]), 'eps': 1e-06, 'freqs_cis': torch.Size([512, 32]), 'positions': None}` | 64.40 | 6.28 | 10.25 | 105.2 | 12.28 | 8.57 |
| bf16 | `{'kv': torch.Size([4096, 576]), 'weight': torch.Size([576]), 'eps': 1e-06, 'freqs_cis': torch.Size([4096, 32]), 'positions': None}` | 75.20 | 6.88 | 10.93 | 104.1 | 12.23 | 8.51 |
| bf16 | `{'kv': torch.Size([16384, 576]), 'weight': torch.Size([576]), 'eps': 1e-06, 'freqs_cis': torch.Size([16384, 32]), 'positions': None}` | 132.6 | 13.92 | 9.53 | 466.9 | 12.31 | 37.93 |
| bf16 | `{'kv': torch.Size([7, 576]), 'weight': torch.Size([576]), 'eps': 1e-06, 'freqs_cis': torch.Size([7, 32]), 'positions': None}` | 63.42 | 6.24 | 10.16 | 104.7 | 12.36 | 8.47 |
| bf16 | `{'kv': torch.Size([333, 576]), 'weight': torch.Size([576]), 'eps': 1e-06, 'freqs_cis': torch.Size([333, 32]), 'positions': None}` | 64.94 | 6.24 | 10.41 | 102.8 | 12.30 | 8.36 |
| bf16 | `{'kv': torch.Size([1024, 576]), 'weight': torch.Size([576]), 'eps': 1e-06, 'freqs_cis': torch.Size([1024, 32]), 'positions': None}` | 64.32 | 6.32 | 10.18 | 98.14 | 12.37 | 7.94 |

#### `fused_norm_rope_stacked`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 8, 2048]), torch.Size([8, 128]), torch.Size([8]), torch.Size([4096, 128]), torch.Size([1]), 8, 128, 128]` | 82.60 | 6.12 | 13.50 | 97.79 | 20.16 | 4.85 |
| bf16 | `[torch.Size([128, 8, 2048]), torch.Size([8, 128]), torch.Size([8]), torch.Size([4096, 128]), torch.Size([128]), 8, 128, 128]` | 86.36 | 6.68 | 12.93 | 99.79 | 19.85 | 5.03 |
| bf16 | `[torch.Size([2048, 8, 2048]), torch.Size([8, 128]), torch.Size([8]), torch.Size([4096, 128]), torch.Size([2048]), 8, 128, 128]` | 337.4 | 40.64 | 8.30 | 333.3 | 35.30 | 9.44 |
| bf16 | `[torch.Size([8192, 8, 2048]), torch.Size([8, 128]), torch.Size([8]), torch.Size([4096, 128]), torch.Size([8192]), 8, 128, 128]` | 1265.1 | 145.7 | 8.68 | 1246.9 | 132.7 | 9.40 |
| bf16 | `[torch.Size([1, 2, 256]), torch.Size([2, 64]), torch.Size([2]), torch.Size([4096, 64]), torch.Size([1]), 2, 64, 64]` | 82.28 | 6.08 | 13.53 | 114.9 | 20.25 | 5.68 |
| bf16 | `[torch.Size([37, 3, 1024]), torch.Size([3, 128]), torch.Size([3]), torch.Size([4096, 128]), torch.Size([37]), 4, 128, 128]` | 78.80 | 6.24 | 12.63 | 128.6 | 20.57 | 6.25 |
| bf16 | `[torch.Size([129, 2, 512]), torch.Size([2, 128]), torch.Size([2]), torch.Size([4096, 64]), torch.Size([129]), 2, 128, 64]` | 77.96 | 6.24 | 12.49 | 125.0 | 20.14 | 6.20 |

#### `fused_pack_qkv`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 8, 16, 128]), torch.Size([1, 8, 16, 128]), torch.Size([1, 8, 16, 128]), torch.Size([4])]` | 10.36 | 6.20 | 1.67 | 17.25 | 26.30 | 0.66 |
| bf16 | `[torch.Size([1, 128, 16, 128]), torch.Size([1, 128, 16, 128]), torch.Size([1, 128, 16, 128]), torch.Size([76])]` | 11.00 | 6.32 | 1.74 | 16.91 | 18.14 | 0.93 |
| bf16 | `[torch.Size([1, 1024, 16, 128]), torch.Size([1, 1024, 16, 128]), torch.Size([1, 1024, 16, 128]), torch.Size([614])]` | 12.68 | 9.64 | 1.32 | 16.94 | 18.34 | 0.92 |
| bf16 | `[torch.Size([1, 8192, 16, 128]), torch.Size([1, 8192, 16, 128]), torch.Size([1, 8192, 16, 128]), torch.Size([4915])]` | 42.36 | 45.24 | 0.94 | 22.45 | 21.62 | 1.04 |

#### `fused_qk_complex_rope`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'q': torch.Size([1, 16, 128]), 'k': torch.Size([1, 16, 128]), 'freqs_cis': torch.Size([1, 64])}` | 17.80 | 6.20 | 2.87 | 36.03 | 26.78 | 1.35 |
| bf16 | `{'q': torch.Size([64, 16, 128]), 'k': torch.Size([64, 16, 128]), 'freqs_cis': torch.Size([64, 64])}` | 20.16 | 6.28 | 3.21 | 34.98 | 27.22 | 1.29 |
| bf16 | `{'q': torch.Size([1024, 16, 128]), 'k': torch.Size([1024, 16, 128]), 'freqs_cis': torch.Size([1024, 64])}` | 37.52 | 7.68 | 4.89 | 35.36 | 25.25 | 1.40 |
| bf16 | `{'q': torch.Size([4096, 16, 128]), 'k': torch.Size([4096, 16, 128]), 'freqs_cis': torch.Size([4096, 64])}` | 70.56 | 17.36 | 4.06 | 60.98 | 25.26 | 2.41 |
| bf16 | `{'q': torch.Size([16384, 16, 128]), 'k': torch.Size([16384, 16, 128]), 'freqs_cis': torch.Size([16384, 64])}` | 268.4 | 48.20 | 5.57 | 256.1 | 41.12 | 6.23 |
| bf16 | `{'q': torch.Size([7, 16, 64]), 'k': torch.Size([7, 16, 64]), 'freqs_cis': torch.Size([7, 32])}` | 20.44 | 6.24 | 3.28 | 34.88 | 26.81 | 1.30 |
| bf16 | `{'q': torch.Size([577, 16, 72]), 'k': torch.Size([577, 16, 72]), 'freqs_cis': torch.Size([577, 36])}` | 25.84 | 6.48 | 3.99 | 34.96 | 25.77 | 1.36 |
| bf16 | `{'q': torch.Size([256, 16, 64]), 'k': torch.Size([256, 16, 64]), 'freqs_cis': torch.Size([256, 32])}` | 20.76 | 6.28 | 3.31 | 36.63 | 26.55 | 1.38 |

#### `fused_qk_gemma_rmsnorm_rope_gate`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 8192]), torch.Size([1, 1024]), torch.Size([128]), torch.Size([128]), torch.Size([4096, 128]), torch.Size([1]), 1e-06, 32, 8, 128, 128], {'has_gate': True})` | 170.5 | 6.20 | 27.49 | 206.2 | 26.30 | 7.84 |
| bf16 | `([torch.Size([8, 8192]), torch.Size([8, 1024]), torch.Size([128]), torch.Size([128]), torch.Size([4096, 128]), torch.Size([8]), 1e-06, 32, 8, 128, 128], {'has_gate': True})` | 176.0 | 6.20 | 28.39 | 210.6 | 26.48 | 7.95 |
| bf16 | `([torch.Size([64, 8192]), torch.Size([64, 1024]), torch.Size([128]), torch.Size([128]), torch.Size([4096, 128]), torch.Size([64]), 1e-06, 32, 8, 128, 128], {'has_gate': True})` | 177.2 | 6.32 | 28.03 | 216.2 | 26.77 | 8.07 |
| bf16 | `([torch.Size([512, 8192]), torch.Size([512, 1024]), torch.Size([128]), torch.Size([128]), torch.Size([4096, 128]), torch.Size([512]), 1e-06, 32, 8, 128, 128], {'has_gate': True})` | 166.1 | 8.36 | 19.87 | 213.7 | 26.82 | 7.97 |
| bf16 | `([torch.Size([4096, 8192]), torch.Size([4096, 1024]), torch.Size([128]), torch.Size([128]), torch.Size([4096, 128]), torch.Size([4096]), 1e-06, 32, 8, 128, 128], {'has_gate': True})` | 434.4 | 32.56 | 13.34 | 412.7 | 28.69 | 14.38 |

#### `fused_qk_inv_rms`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 64, 3, 16, 128]), 1e-06]` | 30.56 | 6.16 | 4.96 | 42.91 | 11.90 | 3.61 |
| bf16 | `[torch.Size([1, 512, 3, 16, 128]), 1e-06]` | 38.64 | 6.08 | 6.36 | 41.50 | 11.97 | 3.47 |
| bf16 | `[torch.Size([1, 4096, 3, 16, 128]), 1e-06]` | 80.84 | 9.40 | 8.60 | 73.32 | 11.97 | 6.13 |
| bf16 | `[torch.Size([1, 16384, 3, 16, 128]), 1e-06]` | 265.4 | 23.84 | 11.13 | 243.7 | 19.50 | 12.50 |

#### `fused_qkvzba_split_reshape_cat`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 12288]), torch.Size([1, 64]), 16, 32, 128, 128]` | 25.00 | 6.24 | 4.01 | 42.15 | 22.50 | 1.87 |
| bf16 | `[torch.Size([8, 12288]), torch.Size([8, 64]), 16, 32, 128, 128]` | 25.64 | 6.24 | 4.11 | 41.72 | 22.84 | 1.83 |
| bf16 | `[torch.Size([64, 12288]), torch.Size([64, 64]), 16, 32, 128, 128]` | 28.76 | 6.36 | 4.52 | 41.57 | 22.61 | 1.84 |
| bf16 | `[torch.Size([512, 12288]), torch.Size([512, 64]), 16, 32, 128, 128]` | 38.28 | 9.16 | 4.18 | 41.03 | 22.66 | 1.81 |
| bf16 | `[torch.Size([4096, 12288]), torch.Size([4096, 64]), 16, 32, 128, 128]` | 114.8 | 50.24 | 2.28 | 78.68 | 29.89 | 2.63 |

#### `fused_recurrent_gated_delta_rule`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 1, 16, 128]), torch.Size([1, 1, 16, 128]), torch.Size([1, 1, 32, 128]), torch.Size([1, 1, 32]), torch.Size([1, 1, 32]), 0.08838834764831845, None, False], {'use_qk_l2norm_in_kernel': True})` | 2111.8 | 7.40 | 285.37 | 2346.1 | 27.42 | 85.57 |
| bf16 | `([torch.Size([8, 1, 16, 128]), torch.Size([8, 1, 16, 128]), torch.Size([8, 1, 32, 128]), torch.Size([8, 1, 32]), torch.Size([8, 1, 32]), 0.08838834764831845, None, False], {'use_qk_l2norm_in_kernel': True})` | 16414 | 8.76 | 1873.72 | 18486 | 27.75 | 666.12 |
| bf16 | `([torch.Size([64, 1, 16, 128]), torch.Size([64, 1, 16, 128]), torch.Size([64, 1, 32, 128]), torch.Size([64, 1, 32]), torch.Size([64, 1, 32]), 0.08838834764831845, None, False], {'use_qk_l2norm_in_kernel': True})` | 132430 | 26.92 | 4919.41 | 150135 | 28.32 | 5300.63 |
| bf16 | `([torch.Size([1, 2048, 16, 128]), torch.Size([1, 2048, 16, 128]), torch.Size([1, 2048, 32, 128]), torch.Size([1, 2048, 32]), torch.Size([1, 2048, 32]), 0.08838834764831845, None, False], {'use_qk_l2norm_in_kernel': True})` | 4772321 | 5877.1 | 812.02 | 4017890 | 5883.0 | 682.96 |
| bf16 | `([torch.Size([256, 1, 16, 128]), torch.Size([256, 1, 16, 128]), torch.Size([256, 1, 32, 128]), torch.Size([256, 1, 32]), torch.Size([256, 1, 32]), 0.08838834764831845, None, False], {'use_qk_l2norm_in_kernel': True})` | 651183 | 87.84 | 7413.29 | 527727 | 95.84 | 5506.10 |

#### `fused_recurrent_gated_delta_rule_packed_decode`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 8192]), torch.Size([1, 32]), torch.Size([1, 32]), torch.Size([32]), torch.Size([32]), 0.08838834764831845, torch.Size([2, 32, 128, 128]), torch.Size([1, 1, 32, 128]), torch.Size([1])], {'use_qk_l2norm_in_kernel': False})` | 4896.3 | 6.84 | 715.83 | 4867.8 | 21.15 | 230.18 |
| bf16 | `([torch.Size([8, 8192]), torch.Size([8, 32]), torch.Size([8, 32]), torch.Size([32]), torch.Size([32]), 0.08838834764831845, torch.Size([9, 32, 128, 128]), torch.Size([8, 1, 32, 128]), torch.Size([8])], {'use_qk_l2norm_in_kernel': False})` | 34209 | 11.12 | 3076.37 | 38669 | 21.43 | 1804.09 |
| bf16 | `([torch.Size([64, 8192]), torch.Size([64, 32]), torch.Size([64, 32]), torch.Size([32]), torch.Size([32]), 0.08838834764831845, torch.Size([65, 32, 128, 128]), torch.Size([64, 1, 32, 128]), torch.Size([64])], {'use_qk_l2norm_in_kernel': False})` | 306662 | 52.52 | 5838.96 | 311848 | 42.19 | 7391.86 |
| bf16 | `([torch.Size([256, 8192]), torch.Size([256, 32]), torch.Size([256, 32]), torch.Size([32]), torch.Size([32]), 0.08838834764831845, torch.Size([257, 32, 128, 128]), torch.Size([256, 1, 32, 128]), torch.Size([256])], {'use_qk_l2norm_in_kernel': False})` | 1135518 | 205.0 | 5539.08 | 1337213 | 202.8 | 6592.61 |
| bf16 | `([torch.Size([512, 8192]), torch.Size([512, 32]), torch.Size([512, 32]), torch.Size([32]), torch.Size([32]), 0.08838834764831845, torch.Size([513, 32, 128, 128]), torch.Size([512, 1, 32, 128]), torch.Size([512])], {'use_qk_l2norm_in_kernel': False})` | 2161885 | 407.2 | 5309.12 | 2271111 | 406.6 | 5585.13 |

#### `fused_recurrent_kda`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'q': torch.Size([1, 64, 8, 128]), 'k': torch.Size([1, 64, 8, 128]), 'v': torch.Size([1, 64, 8, 128]), 'g': torch.Size([1, 64, 8, 128]), 'beta': torch.Size([1, 64, 8]), 'scale': 0.08838834764831845, 'initial_state': torch.Size([1, 8, 128, 128]), 'use_qk_l2norm_in_kernel': False}` | 9528.7 | 33.44 | 284.95 | 9647.5 | 40.39 | 238.87 |
| bf16 | `{'q': torch.Size([4, 64, 8, 128]), 'k': torch.Size([4, 64, 8, 128]), 'v': torch.Size([4, 64, 8, 128]), 'g': torch.Size([4, 64, 8, 128]), 'beta': torch.Size([4, 64, 8]), 'scale': 0.08838834764831845, 'initial_state': torch.Size([4, 8, 128, 128]), 'use_qk_l2norm_in_kernel': False}` | 8531.4 | 48.92 | 174.39 | 9845.6 | 49.29 | 199.74 |
| bf16 | `{'q': torch.Size([16, 64, 8, 128]), 'k': torch.Size([16, 64, 8, 128]), 'v': torch.Size([16, 64, 8, 128]), 'g': torch.Size([16, 64, 8, 128]), 'beta': torch.Size([16, 64, 8]), 'scale': 0.08838834764831845, 'initial_state': torch.Size([16, 8, 128, 128]), 'use_qk_l2norm_in_kernel': False}` | 9579.0 | 106.5 | 89.93 | 9679.0 | 103.6 | 93.45 |
| bf16 | `{'q': torch.Size([64, 64, 8, 128]), 'k': torch.Size([64, 64, 8, 128]), 'v': torch.Size([64, 64, 8, 128]), 'g': torch.Size([64, 64, 8, 128]), 'beta': torch.Size([64, 64, 8]), 'scale': 0.08838834764831845, 'initial_state': torch.Size([64, 8, 128, 128]), 'use_qk_l2norm_in_kernel': False}` | 9829.9 | 295.3 | 33.29 | 9432.4 | 295.3 | 31.95 |
| bf16 | `{'q': torch.Size([2, 64, 8, 128]), 'k': torch.Size([2, 64, 8, 128]), 'v': torch.Size([2, 64, 8, 128]), 'g': torch.Size([2, 64, 8, 128]), 'beta': torch.Size([2, 64, 8]), 'scale': 0.08838834764831845, 'initial_state': torch.Size([2, 8, 128, 128]), 'use_qk_l2norm_in_kernel': False}` | 9880.2 | 43.28 | 228.28 | 9357.6 | 42.87 | 218.29 |
| bf16 | `{'q': torch.Size([8, 32, 8, 128]), 'k': torch.Size([8, 32, 8, 128]), 'v': torch.Size([8, 32, 8, 128]), 'g': torch.Size([8, 32, 8, 128]), 'beta': torch.Size([8, 32, 8]), 'scale': 0.08838834764831845, 'initial_state': torch.Size([8, 8, 128, 128]), 'use_qk_l2norm_in_kernel': False}` | 5039.1 | 37.96 | 132.75 | 4713.4 | 39.77 | 118.52 |
| bf16 | `{'q': torch.Size([32, 128, 8, 128]), 'k': torch.Size([32, 128, 8, 128]), 'v': torch.Size([32, 128, 8, 128]), 'g': torch.Size([32, 128, 8, 128]), 'beta': torch.Size([32, 128, 8]), 'scale': 0.08838834764831845, 'initial_state': torch.Size([32, 8, 128, 128]), 'use_qk_l2norm_in_kernel': False}` | 17475 | 305.8 | 57.15 | 19582 | 325.7 | 60.13 |

#### `fused_rmsnorm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 1024]), torch.Size([1024]), 1e-06]` | 25.56 | 6.20 | 4.12 | 37.90 | 11.03 | 3.44 |
| bf16 | `[torch.Size([1, 4096]), torch.Size([4096]), 1e-06]` | 25.60 | 6.20 | 4.13 | 37.95 | 10.97 | 3.46 |
| bf16 | `[torch.Size([1, 8192]), torch.Size([8192]), 1e-06]` | 26.32 | 6.24 | 4.22 | 38.25 | 11.18 | 3.42 |
| bf16 | `[torch.Size([8, 1024]), torch.Size([1024]), 1e-06]` | 28.24 | 6.20 | 4.55 | 37.80 | 11.09 | 3.41 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([4096]), 1e-06]` | 29.72 | 6.12 | 4.86 | 38.12 | 11.14 | 3.42 |
| bf16 | `[torch.Size([8, 8192]), torch.Size([8192]), 1e-06]` | 27.48 | 6.24 | 4.40 | 37.76 | 11.12 | 3.40 |
| bf16 | `[torch.Size([64, 1024]), torch.Size([1024]), 1e-06]` | 28.68 | 6.24 | 4.60 | 38.57 | 11.17 | 3.45 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([4096]), 1e-06]` | 31.20 | 6.12 | 5.10 | 39.76 | 11.27 | 3.53 |
| bf16 | `[torch.Size([64, 8192]), torch.Size([8192]), 1e-06]` | 31.48 | 6.28 | 5.01 | 38.64 | 11.16 | 3.46 |
| bf16 | `[torch.Size([512, 1024]), torch.Size([1024]), 1e-06]` | 31.52 | 6.20 | 5.08 | 38.62 | 11.23 | 3.44 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([4096]), 1e-06]` | 46.50 | 6.60 | 7.05 | 41.04 | 11.09 | 3.70 |
| bf16 | `[torch.Size([512, 8192]), torch.Size([8192]), 1e-06]` | 50.44 | 7.80 | 6.47 | 44.96 | 11.19 | 4.02 |
| bf16 | `[torch.Size([4096, 1024]), torch.Size([1024]), 1e-06]` | 49.64 | 7.60 | 6.53 | 43.87 | 11.01 | 3.98 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([4096]), 1e-06]` | 122.8 | 20.96 | 5.86 | 111.5 | 11.20 | 9.96 |
| bf16 | `[torch.Size([4096, 8192]), torch.Size([8192]), 1e-06]` | 236.7 | 38.00 | 6.23 | 229.1 | 19.90 | 11.51 |
| bf16 | `[torch.Size([7, 16]), torch.Size([16]), 1e-06]` | 22.88 | 6.16 | 3.71 | 37.95 | 10.94 | 3.47 |
| bf16 | `[torch.Size([83, 1024]), torch.Size([1024]), 1e-06]` | 28.36 | 6.12 | 4.63 | 37.36 | 11.20 | 3.34 |
| bf16 | `[torch.Size([48, 3072]), torch.Size([3072]), 1e-06]` | 31.00 | 6.20 | 5.00 | 38.65 | 11.12 | 3.47 |

#### `fused_sigmoid_mul`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 4096]), torch.Size([1, 32, 128])]` | 13.60 | 6.08 | 2.24 | 21.31 | 11.91 | 1.79 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([8, 32, 128])]` | 14.28 | 6.08 | 2.35 | 21.49 | 12.05 | 1.78 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([64, 32, 128])]` | 15.52 | 6.12 | 2.54 | 21.63 | 12.01 | 1.80 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([512, 32, 128])]` | 27.56 | 6.80 | 4.05 | 22.24 | 12.10 | 1.84 |
| bf16 | `[torch.Size([1024, 4096]), torch.Size([1024, 32, 128])]` | 36.92 | 11.44 | 3.23 | 30.68 | 12.17 | 2.52 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([4096, 32, 128])]` | 114.1 | 30.84 | 3.70 | 101.0 | 17.64 | 5.72 |

#### `fused_softmax_pool`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 4, 256]), 128]` | 20.20 | 6.20 | 3.26 | 25.32 | 9.00 | 2.81 |
| bf16 | `[torch.Size([1, 16, 256]), 128]` | 27.56 | 6.24 | 4.42 | 25.43 | 9.04 | 2.81 |
| bf16 | `[torch.Size([1, 64, 256]), 128]` | 57.16 | 6.24 | 9.16 | 51.90 | 9.05 | 5.73 |
| bf16 | `[torch.Size([64, 4, 256]), 128]` | 21.80 | 6.20 | 3.52 | 25.29 | 8.95 | 2.83 |
| bf16 | `[torch.Size([64, 16, 256]), 128]` | 30.52 | 6.20 | 4.92 | 25.68 | 9.05 | 2.84 |
| bf16 | `[torch.Size([64, 64, 256]), 128]` | 61.72 | 13.60 | 4.54 | 57.58 | 9.09 | 6.34 |
| bf16 | `[torch.Size([1024, 4, 256]), 128]` | 25.52 | 6.24 | 4.09 | 24.65 | 9.01 | 2.74 |
| bf16 | `[torch.Size([1024, 16, 256]), 128]` | 45.88 | 6.48 | 7.08 | 41.52 | 8.91 | 4.66 |
| bf16 | `[torch.Size([1024, 64, 256]), 128]` | 117.6 | 23.44 | 5.02 | 108.1 | 16.00 | 6.75 |
| bf16 | `[torch.Size([4096, 4, 256]), 128]` | 35.68 | 6.32 | 5.65 | 31.39 | 8.95 | 3.51 |
| bf16 | `[torch.Size([4096, 16, 256]), 128]` | 87.24 | 9.56 | 9.13 | 77.16 | 9.11 | 8.47 |
| bf16 | `[torch.Size([4096, 64, 256]), 128]` | 328.3 | 33.68 | 9.75 | 307.3 | 30.56 | 10.05 |

#### `gate_topk`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 256])], {'k': 4})` | 22.16 | 6.16 | 3.60 | 18.27 | 14.53 | 1.26 |
| bf16 | `([torch.Size([1, 256])], {'k': 8})` | 22.44 | 6.68 | 3.36 | 18.38 | 14.12 | 1.30 |
| bf16 | `([torch.Size([8, 256])], {'k': 4})` | 23.64 | 6.16 | 3.84 | 20.63 | 14.26 | 1.45 |
| bf16 | `([torch.Size([8, 256])], {'k': 8})` | 25.24 | 6.96 | 3.63 | 22.10 | 14.24 | 1.55 |
| bf16 | `([torch.Size([64, 256])], {'k': 4})` | 26.48 | 6.20 | 4.27 | 23.07 | 14.65 | 1.57 |
| bf16 | `([torch.Size([64, 256])], {'k': 8})` | 26.00 | 7.16 | 3.63 | 22.68 | 14.27 | 1.59 |
| bf16 | `([torch.Size([512, 256])], {'k': 4})` | 31.20 | 6.24 | 5.00 | 27.73 | 14.15 | 1.96 |
| bf16 | `([torch.Size([512, 256])], {'k': 8})` | 30.44 | 7.52 | 4.05 | 27.08 | 14.24 | 1.90 |
| bf16 | `([torch.Size([4096, 256])], {'k': 4})` | 79.72 | 7.56 | 10.54 | 76.27 | 14.06 | 5.43 |
| bf16 | `([torch.Size([4096, 256])], {'k': 8})` | 80.58 | 10.08 | 7.99 | 76.88 | 18.26 | 4.21 |

#### `gate_up_lora_b`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([512, 64]), torch.Size([4, 8192, 32])], {'batch_info': None, 'output_dim': 4096, 'base_output': torch.Size([512, 8192])})` | 1251.4 | 8.76 | 142.83 | 1300.4 | 19.21 | 67.68 |
| bf16 | `([torch.Size([1024, 128]), torch.Size([2, 8192, 64])], {'batch_info': None, 'output_dim': 4096, 'base_output': torch.Size([1024, 8192])})` | 658.4 | 14.56 | 45.22 | 1020.1 | 18.69 | 54.58 |
| bf16 | `([torch.Size([5, 32]), torch.Size([1, 128, 16])], {'batch_info': None, 'output_dim': 64, 'base_output': torch.Size([5, 128])})` | 170.0 | 6.20 | 27.42 | 171.9 | 18.79 | 9.15 |
| bf16 | `([torch.Size([22, 32]), torch.Size([2, 256, 16])], {'batch_info': None, 'output_dim': 128, 'base_output': torch.Size([22, 256])})` | 492.5 | 6.16 | 79.95 | 522.5 | 18.91 | 27.63 |
| bf16 | `([torch.Size([13, 64]), torch.Size([2, 512, 32])], {'batch_info': None, 'output_dim': 256, 'base_output': torch.Size([13, 512])})` | 336.5 | 6.40 | 52.58 | 334.4 | 18.84 | 17.74 |

#### `gather_dequant_requant_fp8_paged`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp8 | `{'quant_k_cache': torch.Size([65536, 1, 656]), 'page_table_1_flattened': torch.Size([16]), 'group_size': 128, 'extra_rows': 128, 'out': torch.Size([144, 1, 576])}` | 39.20 | 6.20 | 6.32 | 64.74 | 11.25 | 5.76 |
| fp8 | `{'quant_k_cache': torch.Size([65536, 1, 656]), 'page_table_1_flattened': torch.Size([128]), 'group_size': 128, 'extra_rows': 128, 'out': torch.Size([256, 1, 576])}` | 35.96 | 6.24 | 5.76 | 64.98 | 11.27 | 5.77 |
| fp8 | `{'quant_k_cache': torch.Size([65536, 1, 656]), 'page_table_1_flattened': torch.Size([1024]), 'group_size': 128, 'extra_rows': 128, 'out': torch.Size([1152, 1, 576])}` | 41.08 | 6.24 | 6.58 | 56.63 | 11.12 | 5.09 |
| fp8 | `{'quant_k_cache': torch.Size([65536, 1, 656]), 'page_table_1_flattened': torch.Size([4096]), 'group_size': 128, 'extra_rows': 128, 'out': torch.Size([4224, 1, 576])}` | 55.92 | 7.04 | 7.94 | 57.45 | 11.13 | 5.16 |
| fp8 | `{'quant_k_cache': torch.Size([65536, 1, 656]), 'page_table_1_flattened': torch.Size([16384]), 'group_size': 128, 'extra_rows': 128, 'out': torch.Size([16512, 1, 576])}` | 98.24 | 11.64 | 8.44 | 89.60 | 11.14 | 8.04 |
| fp8 | `{'quant_k_cache': torch.Size([65536, 1, 656]), 'page_table_1_flattened': torch.Size([7]), 'group_size': 128, 'extra_rows': 128, 'out': torch.Size([135, 1, 576])}` | 34.48 | 6.20 | 5.56 | 56.47 | 11.02 | 5.12 |
| fp8 | `{'quant_k_cache': torch.Size([65536, 1, 656]), 'page_table_1_flattened': torch.Size([333]), 'group_size': 128, 'extra_rows': 128, 'out': torch.Size([461, 1, 576])}` | 40.94 | 6.20 | 6.60 | 56.30 | 11.14 | 5.05 |
| fp8 | `{'quant_k_cache': torch.Size([65536, 1, 656]), 'page_table_1_flattened': torch.Size([2048]), 'group_size': 128, 'extra_rows': 128, 'out': torch.Size([2176, 1, 576])}` | 46.16 | 6.32 | 7.30 | 56.42 | 11.12 | 5.07 |

#### `gather_spec_extras`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1]), torch.Size([4096, 8]), torch.Size([4096, 8]), torch.Size([4096]), torch.Size([4096, 7168])]` | 15.56 | 6.12 | 2.54 | 19.18 | 24.89 | 0.77 |
| bf16 | `[torch.Size([8]), torch.Size([4096, 8]), torch.Size([4096, 8]), torch.Size([4096]), torch.Size([4096, 7168])]` | 13.16 | 6.24 | 2.11 | 19.75 | 24.58 | 0.80 |
| bf16 | `[torch.Size([64]), torch.Size([4096, 8]), torch.Size([4096, 8]), torch.Size([4096]), torch.Size([4096, 7168])]` | 13.32 | 6.36 | 2.09 | 20.75 | 24.82 | 0.84 |
| bf16 | `[torch.Size([512]), torch.Size([4096, 8]), torch.Size([4096, 8]), torch.Size([4096]), torch.Size([4096, 7168])]` | 16.96 | 9.84 | 1.72 | 19.54 | 24.73 | 0.79 |
| bf16 | `[torch.Size([2048]), torch.Size([4096, 8]), torch.Size([4096, 8]), torch.Size([4096]), torch.Size([4096, 7168])]` | 28.36 | 26.00 | 1.09 | 19.65 | 24.69 | 0.80 |

#### `gelu_and_mul`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 2048])]` | 15.48 | 6.08 | 2.55 | 22.15 | 11.58 | 1.91 |
| bf16 | `[torch.Size([1, 8192])]` | 13.92 | 6.04 | 2.30 | 22.32 | 11.53 | 1.94 |
| bf16 | `[torch.Size([1, 16384])]` | 14.00 | 6.20 | 2.26 | 22.79 | 12.10 | 1.88 |
| bf16 | `[torch.Size([8, 2048])]` | 15.04 | 6.16 | 2.44 | 24.14 | 11.50 | 2.10 |
| bf16 | `[torch.Size([8, 8192])]` | 15.44 | 6.20 | 2.49 | 23.13 | 11.59 | 2.00 |
| bf16 | `[torch.Size([8, 16384])]` | 15.68 | 6.20 | 2.53 | 22.85 | 11.47 | 1.99 |
| bf16 | `[torch.Size([64, 2048])]` | 15.68 | 6.20 | 2.53 | 23.34 | 11.63 | 2.01 |
| bf16 | `[torch.Size([64, 8192])]` | 16.88 | 6.24 | 2.71 | 22.59 | 11.54 | 1.96 |
| bf16 | `[torch.Size([64, 16384])]` | 18.96 | 6.28 | 3.02 | 22.73 | 11.42 | 1.99 |
| bf16 | `[torch.Size([512, 2048])]` | 18.72 | 6.28 | 2.98 | 23.42 | 11.58 | 2.02 |
| bf16 | `[torch.Size([512, 8192])]` | 32.44 | 9.16 | 3.54 | 26.16 | 11.59 | 2.26 |
| bf16 | `[torch.Size([512, 16384])]` | 43.44 | 14.40 | 3.02 | 35.29 | 11.60 | 3.04 |
| bf16 | `[torch.Size([4096, 2048])]` | 44.48 | 14.56 | 3.05 | 36.89 | 11.57 | 3.19 |
| bf16 | `[torch.Size([4096, 8192])]` | 111.7 | 51.68 | 2.16 | 104.2 | 30.94 | 3.37 |
| bf16 | `[torch.Size([4096, 16384])]` | 216.5 | 97.44 | 2.22 | 211.5 | 58.48 | 3.62 |
| bf16 | `[torch.Size([7, 32])]` | 13.24 | 6.08 | 2.18 | 23.06 | 11.54 | 2.00 |
| bf16 | `[torch.Size([83, 2048])]` | 15.88 | 6.20 | 2.56 | 24.65 | 11.63 | 2.12 |
| bf16 | `[torch.Size([48, 6144])]` | 16.12 | 6.20 | 2.60 | 24.25 | 11.63 | 2.08 |

#### `gelu_tanh_and_mul`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 2048])]` | 15.16 | 6.20 | 2.45 | 22.81 | 12.57 | 1.81 |
| bf16 | `[torch.Size([1, 8192])]` | 14.20 | 6.20 | 2.29 | 23.17 | 12.88 | 1.80 |
| bf16 | `[torch.Size([1, 16384])]` | 14.44 | 6.20 | 2.33 | 23.07 | 12.70 | 1.82 |
| bf16 | `[torch.Size([8, 2048])]` | 15.20 | 6.20 | 2.45 | 23.13 | 12.65 | 1.83 |
| bf16 | `[torch.Size([8, 8192])]` | 15.44 | 6.20 | 2.49 | 23.41 | 12.78 | 1.83 |
| bf16 | `[torch.Size([8, 16384])]` | 15.64 | 6.20 | 2.52 | 23.28 | 12.69 | 1.83 |
| bf16 | `[torch.Size([64, 2048])]` | 15.64 | 6.20 | 2.52 | 23.11 | 12.63 | 1.83 |
| bf16 | `[torch.Size([64, 8192])]` | 17.00 | 6.24 | 2.72 | 23.89 | 12.79 | 1.87 |
| bf16 | `[torch.Size([64, 16384])]` | 18.88 | 6.28 | 3.01 | 23.24 | 12.77 | 1.82 |
| bf16 | `[torch.Size([512, 2048])]` | 19.00 | 6.32 | 3.01 | 23.20 | 12.81 | 1.81 |
| bf16 | `[torch.Size([512, 8192])]` | 30.40 | 6.92 | 4.39 | 23.86 | 12.73 | 1.87 |
| bf16 | `[torch.Size([512, 16384])]` | 40.52 | 8.60 | 4.71 | 33.44 | 12.69 | 2.63 |
| bf16 | `[torch.Size([4096, 2048])]` | 40.52 | 8.56 | 4.73 | 33.22 | 12.75 | 2.61 |
| bf16 | `[torch.Size([4096, 8192])]` | 115.3 | 20.24 | 5.70 | 110.2 | 16.51 | 6.68 |
| bf16 | `[torch.Size([4096, 16384])]` | 237.4 | 35.36 | 6.71 | 226.2 | 31.53 | 7.18 |

#### `gemma4_fused_routing`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | `{'gating_output': torch.Size([1, 64]), 'per_expert_scale': torch.Size([64]), 'topk': 8}` | 35.60 | 6.16 | 5.78 | 47.37 | 12.72 | 3.72 |
| fp32 | `{'gating_output': torch.Size([1, 128]), 'per_expert_scale': torch.Size([128]), 'topk': 8}` | 35.64 | 6.16 | 5.79 | 46.40 | 13.52 | 3.43 |
| fp32 | `{'gating_output': torch.Size([1, 256]), 'per_expert_scale': torch.Size([256]), 'topk': 8}` | 37.92 | 6.16 | 6.16 | 47.22 | 12.84 | 3.68 |
| fp32 | `{'gating_output': torch.Size([8, 64]), 'per_expert_scale': torch.Size([64]), 'topk': 8}` | 36.88 | 6.16 | 5.99 | 47.30 | 12.99 | 3.64 |
| fp32 | `{'gating_output': torch.Size([8, 128]), 'per_expert_scale': torch.Size([128]), 'topk': 8}` | 36.52 | 6.16 | 5.93 | 47.87 | 12.88 | 3.72 |
| fp32 | `{'gating_output': torch.Size([8, 256]), 'per_expert_scale': torch.Size([256]), 'topk': 8}` | 39.16 | 6.20 | 6.32 | 47.94 | 12.94 | 3.71 |
| fp32 | `{'gating_output': torch.Size([64, 64]), 'per_expert_scale': torch.Size([64]), 'topk': 8}` | 40.40 | 6.20 | 6.52 | 47.18 | 13.02 | 3.62 |
| fp32 | `{'gating_output': torch.Size([64, 128]), 'per_expert_scale': torch.Size([128]), 'topk': 8}` | 40.54 | 6.16 | 6.58 | 47.29 | 13.02 | 3.63 |
| fp32 | `{'gating_output': torch.Size([64, 256]), 'per_expert_scale': torch.Size([256]), 'topk': 8}` | 42.96 | 6.16 | 6.97 | 50.29 | 13.07 | 3.85 |
| fp32 | `{'gating_output': torch.Size([512, 64]), 'per_expert_scale': torch.Size([64]), 'topk': 8}` | 43.28 | 6.20 | 6.98 | 47.79 | 13.12 | 3.64 |
| fp32 | `{'gating_output': torch.Size([512, 128]), 'per_expert_scale': torch.Size([128]), 'topk': 8}` | 43.88 | 6.20 | 7.08 | 47.83 | 13.13 | 3.64 |
| fp32 | `{'gating_output': torch.Size([512, 256]), 'per_expert_scale': torch.Size([256]), 'topk': 8}` | 49.52 | 6.28 | 7.89 | 47.41 | 13.04 | 3.64 |
| fp32 | `{'gating_output': torch.Size([4096, 64]), 'per_expert_scale': torch.Size([64]), 'topk': 8}` | 51.52 | 6.64 | 7.76 | 47.47 | 14.26 | 3.33 |
| fp32 | `{'gating_output': torch.Size([4096, 128]), 'per_expert_scale': torch.Size([128]), 'topk': 8}` | 53.84 | 6.80 | 7.92 | 47.52 | 14.19 | 3.35 |
| fp32 | `{'gating_output': torch.Size([4096, 256]), 'per_expert_scale': torch.Size([256]), 'topk': 8}` | 88.84 | 7.20 | 12.34 | 82.53 | 14.19 | 5.82 |
| fp32 | `{'gating_output': torch.Size([7, 8]), 'per_expert_scale': torch.Size([8]), 'topk': 8}` | 33.52 | 6.08 | 5.51 | 47.61 | 12.94 | 3.68 |
| fp32 | `{'gating_output': torch.Size([1024, 128]), 'per_expert_scale': torch.Size([128]), 'topk': 8}` | 45.16 | 6.20 | 7.28 | 50.07 | 14.36 | 3.49 |
| fp32 | `{'gating_output': torch.Size([64, 1024]), 'per_expert_scale': torch.Size([1024]), 'topk': 8}` | 44.16 | 7.56 | 5.84 | 50.40 | 13.15 | 3.83 |

#### `gemma_dual_rmsnorm_residual_scalar`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 1024]), torch.Size([1024]), torch.Size([1, 1024]), torch.Size([1024]), torch.Size([1024]), torch.Size([1, 1024]), torch.Size([1]), 1e-06, 1e-06, 1e-06]` | 80.76 | 6.12 | 13.20 | 119.1 | 16.66 | 7.15 |
| bf16 | `[torch.Size([1, 4096]), torch.Size([4096]), torch.Size([1, 4096]), torch.Size([4096]), torch.Size([4096]), torch.Size([1, 4096]), torch.Size([1]), 1e-06, 1e-06, 1e-06]` | 79.68 | 6.20 | 12.85 | 118.1 | 16.02 | 7.37 |
| bf16 | `[torch.Size([1, 8192]), torch.Size([8192]), torch.Size([1, 8192]), torch.Size([8192]), torch.Size([8192]), torch.Size([1, 8192]), torch.Size([1]), 1e-06, 1e-06, 1e-06]` | 81.08 | 6.88 | 11.78 | 118.8 | 16.09 | 7.38 |
| bf16 | `[torch.Size([8, 1024]), torch.Size([1024]), torch.Size([8, 1024]), torch.Size([1024]), torch.Size([1024]), torch.Size([8, 1024]), torch.Size([1]), 1e-06, 1e-06, 1e-06]` | 80.20 | 6.12 | 13.10 | 122.4 | 16.12 | 7.59 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([4096]), torch.Size([8, 4096]), torch.Size([4096]), torch.Size([4096]), torch.Size([8, 4096]), torch.Size([1]), 1e-06, 1e-06, 1e-06]` | 80.28 | 6.44 | 12.47 | 123.1 | 16.07 | 7.66 |
| bf16 | `[torch.Size([8, 8192]), torch.Size([8192]), torch.Size([8, 8192]), torch.Size([8192]), torch.Size([8192]), torch.Size([8, 8192]), torch.Size([1]), 1e-06, 1e-06, 1e-06]` | 81.00 | 7.36 | 11.01 | 123.7 | 16.15 | 7.66 |
| bf16 | `[torch.Size([64, 1024]), torch.Size([1024]), torch.Size([64, 1024]), torch.Size([1024]), torch.Size([1024]), torch.Size([64, 1024]), torch.Size([1]), 1e-06, 1e-06, 1e-06]` | 81.32 | 6.20 | 13.11 | 124.0 | 16.11 | 7.70 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([4096]), torch.Size([64, 4096]), torch.Size([4096]), torch.Size([4096]), torch.Size([64, 4096]), torch.Size([1]), 1e-06, 1e-06, 1e-06]` | 89.16 | 6.44 | 13.84 | 123.6 | 16.14 | 7.66 |
| bf16 | `[torch.Size([64, 8192]), torch.Size([8192]), torch.Size([64, 8192]), torch.Size([8192]), torch.Size([8192]), torch.Size([64, 8192]), torch.Size([1]), 1e-06, 1e-06, 1e-06]` | 86.98 | 7.68 | 11.33 | 120.2 | 15.91 | 7.56 |
| bf16 | `[torch.Size([512, 1024]), torch.Size([1024]), torch.Size([512, 1024]), torch.Size([1024]), torch.Size([1024]), torch.Size([512, 1024]), torch.Size([1]), 1e-06, 1e-06, 1e-06]` | 91.68 | 6.24 | 14.69 | 120.6 | 16.06 | 7.51 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([4096]), torch.Size([512, 4096]), torch.Size([4096]), torch.Size([4096]), torch.Size([512, 4096]), torch.Size([1]), 1e-06, 1e-06, 1e-06]` | 142.2 | 8.28 | 17.17 | 134.9 | 16.01 | 8.42 |
| bf16 | `[torch.Size([512, 8192]), torch.Size([8192]), torch.Size([512, 8192]), torch.Size([8192]), torch.Size([8192]), torch.Size([512, 8192]), torch.Size([1]), 1e-06, 1e-06, 1e-06]` | 166.4 | 11.08 | 15.02 | 152.6 | 16.02 | 9.53 |
| bf16 | `[torch.Size([4096, 1024]), torch.Size([1024]), torch.Size([4096, 1024]), torch.Size([1024]), torch.Size([1024]), torch.Size([4096, 1024]), torch.Size([1]), 1e-06, 1e-06, 1e-06]` | 163.6 | 11.28 | 14.50 | 147.4 | 16.04 | 9.19 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([4096]), torch.Size([4096, 4096]), torch.Size([4096]), torch.Size([4096]), torch.Size([4096, 4096]), torch.Size([1]), 1e-06, 1e-06, 1e-06]` | 404.8 | 44.56 | 9.09 | 396.3 | 38.00 | 10.43 |
| bf16 | `[torch.Size([4096, 8192]), torch.Size([8192]), torch.Size([4096, 8192]), torch.Size([8192]), torch.Size([8192]), torch.Size([4096, 8192]), torch.Size([1]), 1e-06, 1e-06, 1e-06]` | 815.8 | 55.32 | 14.75 | 796.8 | 48.68 | 16.37 |

#### `gemma_fused_add_rmsnorm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 1024]), torch.Size([1, 1024]), torch.Size([1024]), 1e-06]` | 33.44 | 6.24 | 5.36 | 56.10 | 13.07 | 4.29 |
| bf16 | `[torch.Size([1, 4096]), torch.Size([1, 4096]), torch.Size([4096]), 1e-06]` | 31.32 | 6.20 | 5.05 | 55.07 | 13.03 | 4.23 |
| bf16 | `[torch.Size([1, 8192]), torch.Size([1, 8192]), torch.Size([8192]), 1e-06]` | 32.00 | 6.20 | 5.16 | 56.22 | 13.08 | 4.30 |
| bf16 | `[torch.Size([8, 1024]), torch.Size([8, 1024]), torch.Size([1024]), 1e-06]` | 35.04 | 6.08 | 5.76 | 56.62 | 13.15 | 4.30 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([8, 4096]), torch.Size([4096]), 1e-06]` | 36.88 | 6.24 | 5.91 | 57.21 | 13.24 | 4.32 |
| bf16 | `[torch.Size([8, 8192]), torch.Size([8, 8192]), torch.Size([8192]), 1e-06]` | 35.84 | 6.24 | 5.74 | 58.42 | 13.20 | 4.43 |
| bf16 | `[torch.Size([64, 1024]), torch.Size([64, 1024]), torch.Size([1024]), 1e-06]` | 35.76 | 6.24 | 5.73 | 56.87 | 13.40 | 4.24 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([64, 4096]), torch.Size([4096]), 1e-06]` | 40.04 | 6.28 | 6.38 | 57.65 | 13.28 | 4.34 |
| bf16 | `[torch.Size([64, 8192]), torch.Size([64, 8192]), torch.Size([8192]), 1e-06]` | 39.60 | 6.36 | 6.23 | 56.58 | 13.08 | 4.33 |
| bf16 | `[torch.Size([512, 1024]), torch.Size([512, 1024]), torch.Size([1024]), 1e-06]` | 39.68 | 6.32 | 6.28 | 56.53 | 14.15 | 3.99 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([512, 4096]), torch.Size([4096]), 1e-06]` | 58.56 | 8.04 | 7.28 | 56.23 | 13.13 | 4.28 |
| bf16 | `[torch.Size([512, 8192]), torch.Size([512, 8192]), torch.Size([8192]), 1e-06]` | 73.76 | 9.52 | 7.75 | 65.70 | 13.21 | 4.97 |
| bf16 | `[torch.Size([4096, 1024]), torch.Size([4096, 1024]), torch.Size([1024]), 1e-06]` | 72.80 | 12.04 | 6.05 | 64.22 | 13.18 | 4.87 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([4096, 4096]), torch.Size([4096]), 1e-06]` | 189.4 | 26.80 | 7.07 | 173.4 | 22.27 | 7.78 |
| bf16 | `[torch.Size([4096, 8192]), torch.Size([4096, 8192]), torch.Size([8192]), 1e-06]` | 395.1 | 46.32 | 8.53 | 371.1 | 42.46 | 8.74 |

#### `gemma_qkv_rmsnorm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 4096]), torch.Size([1, 1024]), torch.Size([1, 1024]), torch.Size([128]), torch.Size([128]), 32, 8, 128, 1e-06]` | 106.8 | 6.12 | 17.45 | 137.0 | 11.20 | 12.23 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([8, 1024]), torch.Size([8, 1024]), torch.Size([128]), torch.Size([128]), 32, 8, 128, 1e-06]` | 108.6 | 6.20 | 17.52 | 135.0 | 11.39 | 11.86 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([64, 1024]), torch.Size([64, 1024]), torch.Size([128]), torch.Size([128]), 32, 8, 128, 1e-06]` | 108.2 | 6.28 | 17.23 | 142.9 | 11.40 | 12.54 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([512, 1024]), torch.Size([512, 1024]), torch.Size([128]), torch.Size([128]), 32, 8, 128, 1e-06]` | 102.9 | 7.00 | 14.70 | 134.3 | 11.28 | 11.90 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([4096, 1024]), torch.Size([4096, 1024]), torch.Size([128]), torch.Size([128]), 32, 8, 128, 1e-06]` | 253.8 | 23.96 | 10.59 | 251.0 | 20.08 | 12.50 |

#### `gemma_rmsnorm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 1024]), torch.Size([1024]), 1e-06]` | 27.04 | 6.20 | 4.36 | 44.16 | 10.52 | 4.20 |
| bf16 | `[torch.Size([1, 4096]), torch.Size([4096]), 1e-06]` | 27.48 | 6.24 | 4.40 | 41.90 | 10.63 | 3.94 |
| bf16 | `[torch.Size([1, 8192]), torch.Size([8192]), 1e-06]` | 27.88 | 6.24 | 4.47 | 42.28 | 10.89 | 3.88 |
| bf16 | `[torch.Size([8, 1024]), torch.Size([1024]), 1e-06]` | 30.36 | 6.20 | 4.90 | 43.32 | 10.71 | 4.04 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([4096]), 1e-06]` | 31.80 | 6.24 | 5.10 | 43.40 | 10.81 | 4.02 |
| bf16 | `[torch.Size([8, 8192]), torch.Size([8192]), 1e-06]` | 29.68 | 6.24 | 4.76 | 43.96 | 10.81 | 4.07 |
| bf16 | `[torch.Size([64, 1024]), torch.Size([1024]), 1e-06]` | 30.36 | 6.20 | 4.90 | 44.85 | 10.88 | 4.12 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([4096]), 1e-06]` | 32.20 | 6.12 | 5.26 | 45.07 | 10.86 | 4.15 |
| bf16 | `[torch.Size([64, 8192]), torch.Size([8192]), 1e-06]` | 32.96 | 6.28 | 5.25 | 44.47 | 10.88 | 4.09 |
| bf16 | `[torch.Size([512, 1024]), torch.Size([1024]), 1e-06]` | 33.12 | 6.32 | 5.24 | 45.60 | 11.47 | 3.97 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([4096]), 1e-06]` | 48.40 | 6.48 | 7.47 | 45.82 | 10.89 | 4.21 |
| bf16 | `[torch.Size([512, 8192]), torch.Size([8192]), 1e-06]` | 53.36 | 8.08 | 6.60 | 47.60 | 10.93 | 4.35 |
| bf16 | `[torch.Size([4096, 1024]), torch.Size([1024]), 1e-06]` | 52.20 | 8.16 | 6.40 | 46.04 | 10.89 | 4.23 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([4096]), 1e-06]` | 125.0 | 15.92 | 7.85 | 112.4 | 11.82 | 9.51 |
| bf16 | `[torch.Size([4096, 8192]), torch.Size([8192]), 1e-06]` | 240.3 | 26.72 | 8.99 | 229.8 | 22.48 | 10.22 |

#### `gemma_rmsnorm_residual_scalar`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 1024]), torch.Size([1024]), torch.Size([1, 1024]), torch.Size([1]), 1e-06]` | 32.00 | 6.12 | 5.23 | 46.07 | 91.11 | 0.51 |
| bf16 | `[torch.Size([1, 4096]), torch.Size([4096]), torch.Size([1, 4096]), torch.Size([1]), 1e-06]` | 31.12 | 6.16 | 5.05 | 45.13 | 14.84 | 3.04 |
| bf16 | `[torch.Size([1, 8192]), torch.Size([8192]), torch.Size([1, 8192]), torch.Size([1]), 1e-06]` | 32.12 | 6.20 | 5.18 | 45.28 | 14.37 | 3.15 |
| bf16 | `[torch.Size([8, 1024]), torch.Size([1024]), torch.Size([8, 1024]), torch.Size([1]), 1e-06]` | 34.04 | 6.16 | 5.53 | 45.62 | 14.35 | 3.18 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([4096]), torch.Size([8, 4096]), torch.Size([1]), 1e-06]` | 36.16 | 6.16 | 5.87 | 46.77 | 14.38 | 3.25 |
| bf16 | `[torch.Size([8, 8192]), torch.Size([8192]), torch.Size([8, 8192]), torch.Size([1]), 1e-06]` | 34.50 | 6.20 | 5.56 | 47.36 | 14.51 | 3.26 |
| bf16 | `[torch.Size([64, 1024]), torch.Size([1024]), torch.Size([64, 1024]), torch.Size([1]), 1e-06]` | 34.68 | 6.08 | 5.70 | 46.95 | 14.42 | 3.26 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([4096]), torch.Size([64, 4096]), torch.Size([1]), 1e-06]` | 38.12 | 6.12 | 6.23 | 46.82 | 14.50 | 3.23 |
| bf16 | `[torch.Size([64, 8192]), torch.Size([8192]), torch.Size([64, 8192]), torch.Size([1]), 1e-06]` | 41.24 | 6.24 | 6.61 | 45.38 | 14.31 | 3.17 |
| bf16 | `[torch.Size([512, 1024]), torch.Size([1024]), torch.Size([512, 1024]), torch.Size([1]), 1e-06]` | 41.60 | 6.28 | 6.62 | 45.69 | 13.92 | 3.28 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([4096]), torch.Size([512, 4096]), torch.Size([1]), 1e-06]` | 58.76 | 8.16 | 7.20 | 54.39 | 13.92 | 3.91 |
| bf16 | `[torch.Size([512, 8192]), torch.Size([8192]), torch.Size([512, 8192]), torch.Size([1]), 1e-06]` | 80.24 | 9.68 | 8.29 | 71.38 | 13.98 | 5.10 |
| bf16 | `[torch.Size([4096, 1024]), torch.Size([1024]), torch.Size([4096, 1024]), torch.Size([1]), 1e-06]` | 79.48 | 10.28 | 7.73 | 70.21 | 14.29 | 4.91 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([4096]), torch.Size([4096, 4096]), torch.Size([1]), 1e-06]` | 191.6 | 21.36 | 8.97 | 183.8 | 17.18 | 10.70 |
| bf16 | `[torch.Size([4096, 8192]), torch.Size([8192]), torch.Size([4096, 8192]), torch.Size([1]), 1e-06]` | 368.7 | 37.44 | 9.85 | 355.9 | 33.43 | 10.65 |

#### `get_mla_kv_buffer`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([65536, 576]), torch.Size([1]), torch.Size([1, 512]), torch.Size([1, 64])]` | 6.48 | 6.08 | 1.07 | 7.87 | 19.01 | 0.41 |
| bf16 | `[torch.Size([65536, 576]), torch.Size([8]), torch.Size([8, 512]), torch.Size([8, 64])]` | 6.20 | 6.20 | 1.00 | 8.33 | 18.85 | 0.44 |
| bf16 | `[torch.Size([65536, 576]), torch.Size([64]), torch.Size([64, 512]), torch.Size([64, 64])]` | 6.24 | 6.08 | 1.03 | 8.93 | 19.12 | 0.47 |
| bf16 | `[torch.Size([65536, 576]), torch.Size([512]), torch.Size([512, 512]), torch.Size([512, 64])]` | 6.24 | 6.20 | 1.01 | 8.66 | 19.21 | 0.45 |
| bf16 | `[torch.Size([65536, 576]), torch.Size([4096]), torch.Size([4096, 512]), torch.Size([4096, 64])]` | 6.68 | 6.60 | 1.01 | 8.37 | 19.18 | 0.44 |
| bf16 | `[torch.Size([65536, 576]), torch.Size([16384]), torch.Size([16384, 512]), torch.Size([16384, 64])]` | 15.36 | 11.52 | 1.33 | 9.22 | 19.37 | 0.48 |

#### `get_target_cache_loc`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1]), torch.Size([1]), torch.Size([8]), 8]` | 90.52 | 25.84 | 3.50 | 102.7 | 31.39 | 3.27 |
| bf16 | `[torch.Size([8]), torch.Size([8]), torch.Size([64]), 8]` | 91.60 | 25.84 | 3.54 | 100.8 | 31.95 | 3.16 |
| bf16 | `[torch.Size([64]), torch.Size([64]), torch.Size([512]), 8]` | 94.52 | 27.20 | 3.48 | 99.95 | 32.47 | 3.08 |
| bf16 | `[torch.Size([256]), torch.Size([256]), torch.Size([2048]), 8]` | 93.70 | 29.68 | 3.16 | 104.7 | 36.19 | 2.89 |
| bf16 | `[torch.Size([1024]), torch.Size([1024]), torch.Size([8192]), 8]` | 90.04 | 27.80 | 3.24 | 100.2 | 34.39 | 2.91 |

#### `group_norm_silu`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 128, 64, 64]), torch.Size([128]), torch.Size([128])], {'num_groups': 32, 'eps': 1e-05})` | 34.88 | 6.68 | 5.22 | 36.03 | 14.18 | 2.54 |
| bf16 | `([torch.Size([1, 256, 32, 32]), torch.Size([256]), torch.Size([256])], {'num_groups': 32, 'eps': 1e-05})` | 29.60 | 6.24 | 4.74 | 40.85 | 14.08 | 2.90 |
| bf16 | `([torch.Size([2, 128, 64, 64]), torch.Size([128]), torch.Size([128])], {'num_groups': 32, 'eps': 1e-05})` | 38.84 | 7.08 | 5.49 | 38.37 | 14.25 | 2.69 |
| bf16 | `([torch.Size([2, 256, 32, 32]), torch.Size([256]), torch.Size([256])], {'num_groups': 32, 'eps': 1e-05})` | 30.56 | 6.16 | 4.96 | 38.40 | 13.95 | 2.75 |
| bf16 | `([torch.Size([1, 512, 16, 16]), torch.Size([512]), torch.Size([512])], {'num_groups': 32, 'eps': 1e-05})` | 27.20 | 6.20 | 4.39 | 39.66 | 14.15 | 2.80 |
| bf16 | `([torch.Size([2, 512, 16, 16]), torch.Size([512]), torch.Size([512])], {'num_groups': 32, 'eps': 1e-05})` | 28.48 | 6.20 | 4.59 | 132.8 | 14.78 | 8.99 |

#### `grouped_gemm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([128, 2048]), torch.Size([8, 512, 2048]), 8, torch.Size([8]), torch.Size([9]), torch.Size([9]), torch.Size([8])]` | 263.2 | 24.32 | 10.82 | 248.7 | 19.90 | 12.50 |
| bf16 | `[torch.Size([128, 2048]), torch.Size([32, 512, 2048]), 32, torch.Size([32]), torch.Size([33]), torch.Size([33]), torch.Size([32])]` | 937.2 | 40.32 | 23.24 | 936.2 | 37.11 | 25.23 |
| bf16 | `[torch.Size([1024, 2048]), torch.Size([8, 512, 2048]), 8, torch.Size([8]), torch.Size([9]), torch.Size([9]), torch.Size([15])]` | 256.3 | 27.60 | 9.29 | 250.4 | 24.27 | 10.32 |
| bf16 | `[torch.Size([1024, 2048]), torch.Size([32, 512, 2048]), 32, torch.Size([32]), torch.Size([33]), torch.Size([33]), torch.Size([39])]` | 942.4 | 47.84 | 19.70 | 936.1 | 36.85 | 25.40 |
| bf16 | `[torch.Size([4096, 2048]), torch.Size([8, 512, 2048]), 8, torch.Size([8]), torch.Size([9]), torch.Size([9]), torch.Size([39])]` | 281.4 | 37.74 | 7.46 | 266.0 | 34.46 | 7.72 |
| bf16 | `[torch.Size([4096, 2048]), torch.Size([32, 512, 2048]), 32, torch.Size([32]), torch.Size([33]), torch.Size([33]), torch.Size([63])]` | 955.6 | 60.04 | 15.92 | 951.0 | 47.89 | 19.86 |

#### `grouped_gemma_rmsnorm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp16 | `{'x': torch.Size([1, 10240]), 'weight': torch.Size([10240]), 'group_size': 2560, 'eps': 1e-06}` | 28.48 | 6.24 | 4.56 | 46.97 | 9.88 | 4.75 |
| fp16 | `{'x': torch.Size([33, 1024]), 'weight': torch.Size([1024]), 'group_size': 512, 'eps': 1e-06}` | 30.40 | 6.20 | 4.90 | 47.46 | 9.88 | 4.80 |
| fp16 | `{'x': torch.Size([128, 10240]), 'weight': torch.Size([10240]), 'group_size': 2560, 'eps': 1e-06}` | 41.28 | 6.40 | 6.45 | 45.09 | 9.98 | 4.52 |
| fp16 | `{'x': torch.Size([1024, 2048]), 'weight': torch.Size([2048]), 'group_size': 1024, 'eps': 1e-06}` | 43.88 | 6.48 | 6.77 | 46.37 | 9.79 | 4.74 |
| fp16 | `{'x': torch.Size([5, 512]), 'weight': torch.Size([512]), 'group_size': 512, 'eps': 1e-06}` | 28.68 | 6.20 | 4.63 | 48.08 | 10.01 | 4.81 |
| fp16 | `{'x': torch.Size([4096, 1024]), 'weight': torch.Size([1024]), 'group_size': 512, 'eps': 1e-06}` | 53.16 | 7.32 | 7.26 | 46.83 | 9.83 | 4.76 |
| fp16 | `{'x': torch.Size([16, 4096]), 'weight': torch.Size([4096]), 'group_size': 1024, 'eps': 1e-06}` | 28.96 | 6.12 | 4.73 | 46.42 | 10.01 | 4.64 |

#### `hadamard_transform`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 128]), 1.0]` | 127.6 | 6.20 | 20.58 | 165.4 | 8.43 | 19.62 |
| bf16 | `[torch.Size([1, 512]), 1.0]` | 164.1 | 6.12 | 26.81 | 216.8 | 8.57 | 25.29 |
| bf16 | `[torch.Size([1, 2048]), 1.0]` | 181.4 | 6.12 | 29.63 | 265.2 | 8.48 | 31.26 |
| bf16 | `[torch.Size([8, 128]), 1.0]` | 120.8 | 6.08 | 19.88 | 184.4 | 8.48 | 21.75 |
| bf16 | `[torch.Size([8, 512]), 1.0]` | 150.3 | 6.12 | 24.56 | 217.1 | 8.52 | 25.48 |
| bf16 | `[torch.Size([8, 2048]), 1.0]` | 177.8 | 6.12 | 29.05 | 256.3 | 8.46 | 30.31 |
| bf16 | `[torch.Size([64, 128]), 1.0]` | 118.2 | 6.20 | 19.07 | 203.6 | 8.58 | 23.73 |
| bf16 | `[torch.Size([64, 512]), 1.0]` | 151.2 | 6.20 | 24.38 | 253.3 | 8.57 | 29.55 |
| bf16 | `[torch.Size([64, 2048]), 1.0]` | 177.8 | 6.12 | 29.05 | 314.4 | 9.18 | 34.27 |
| bf16 | `[torch.Size([512, 128]), 1.0]` | 120.8 | 6.24 | 19.35 | 214.9 | 8.61 | 24.96 |
| bf16 | `[torch.Size([512, 512]), 1.0]` | 150.6 | 6.24 | 24.14 | 270.4 | 8.52 | 31.72 |
| bf16 | `[torch.Size([512, 2048]), 1.0]` | 202.6 | 6.68 | 30.32 | 300.0 | 8.62 | 34.79 |
| bf16 | `[torch.Size([4096, 128]), 1.0]` | 117.4 | 6.28 | 18.70 | 213.1 | 9.06 | 23.53 |
| bf16 | `[torch.Size([4096, 512]), 1.0]` | 148.0 | 6.56 | 22.56 | 252.9 | 8.52 | 29.68 |
| bf16 | `[torch.Size([4096, 2048]), 1.0]` | 438.8 | 12.12 | 36.20 | 395.9 | 8.47 | 46.73 |

#### `hash_topk`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 256]), torch.Size([1]), torch.Size([32768, 8])], {'num_fused_shared_experts': 1, 'routed_scaling_factor': 2.5, 'scoring_func': 'sqrtsoftplus'})` | 40.00 | 6.16 | 6.49 | 73.87 | 16.61 | 4.45 |
| bf16 | `([torch.Size([8, 256]), torch.Size([8]), torch.Size([32768, 8])], {'num_fused_shared_experts': 1, 'routed_scaling_factor': 2.5, 'scoring_func': 'sqrtsoftplus'})` | 41.32 | 6.16 | 6.71 | 77.14 | 16.40 | 4.70 |
| bf16 | `([torch.Size([64, 256]), torch.Size([64]), torch.Size([32768, 8])], {'num_fused_shared_experts': 1, 'routed_scaling_factor': 2.5, 'scoring_func': 'sqrtsoftplus'})` | 49.32 | 6.20 | 7.95 | 76.85 | 16.69 | 4.60 |
| bf16 | `([torch.Size([512, 256]), torch.Size([512]), torch.Size([32768, 8])], {'num_fused_shared_experts': 1, 'routed_scaling_factor': 2.5, 'scoring_func': 'sqrtsoftplus'})` | 57.02 | 6.24 | 9.14 | 76.83 | 17.28 | 4.44 |
| bf16 | `([torch.Size([4096, 256]), torch.Size([4096]), torch.Size([32768, 8])], {'num_fused_shared_experts': 1, 'routed_scaling_factor': 2.5, 'scoring_func': 'sqrtsoftplus'})` | 60.20 | 6.52 | 9.23 | 77.54 | 19.47 | 3.98 |

#### `hc_head`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 4, 7168]), torch.Size([4, 28672]), torch.Size([1]), torch.Size([4]), 1e-06, 0.001]` | 49.80 | 17.84 | 2.79 | 82.27 | 14.37 | 5.73 |
| bf16 | `[torch.Size([128, 4, 7168]), torch.Size([4, 28672]), torch.Size([1]), torch.Size([4]), 1e-06, 0.001]` | 73.72 | 16.68 | 4.42 | 78.37 | 14.47 | 5.42 |
| bf16 | `[torch.Size([2048, 4, 7168]), torch.Size([4, 28672]), torch.Size([1]), torch.Size([4]), 1e-06, 0.001]` | 420.1 | 103.9 | 4.04 | 399.2 | 64.12 | 6.23 |
| bf16 | `[torch.Size([8192, 4, 7168]), torch.Size([4, 28672]), torch.Size([1]), torch.Size([4]), 1e-06, 0.001]` | 1472.2 | 362.0 | 4.07 | 1446.3 | 323.7 | 4.47 |
| bf16 | `[torch.Size([1, 2, 128]), torch.Size([2, 256]), torch.Size([1]), torch.Size([2]), 1e-06, 0.001]` | 52.44 | 6.16 | 8.51 | 76.83 | 14.10 | 5.45 |
| bf16 | `[torch.Size([37, 4, 256]), torch.Size([4, 1024]), torch.Size([1]), torch.Size([4]), 1e-06, 0.001]` | 43.56 | 6.20 | 7.03 | 77.24 | 14.41 | 5.36 |
| bf16 | `[torch.Size([129, 2, 512]), torch.Size([2, 1024]), torch.Size([1]), torch.Size([2]), 1e-06, 0.001]` | 46.56 | 6.24 | 7.46 | 74.89 | 14.33 | 5.22 |

#### `indexed_scale_shift`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 3072]), torch.Size([8, 3072]), torch.Size([8, 3072]), torch.Size([1])]` | 40.92 | 6.20 | 6.60 | 60.05 | 13.62 | 4.41 |
| bf16 | `[torch.Size([64, 3072]), torch.Size([8, 3072]), torch.Size([8, 3072]), torch.Size([64])]` | 34.40 | 6.24 | 5.51 | 60.75 | 13.50 | 4.50 |
| bf16 | `[torch.Size([1024, 3072]), torch.Size([8, 3072]), torch.Size([8, 3072]), torch.Size([1024])]` | 75.32 | 8.04 | 9.37 | 68.50 | 13.42 | 5.10 |
| bf16 | `[torch.Size([8192, 3072]), torch.Size([8, 3072]), torch.Size([8, 3072]), torch.Size([8192])]` | 351.9 | 33.84 | 10.40 | 343.8 | 16.40 | 20.96 |
| bf16 | `[torch.Size([32768, 3072]), torch.Size([8, 3072]), torch.Size([8, 3072]), torch.Size([32768])]` | 1501.1 | 115.6 | 12.99 | 1478.6 | 98.85 | 14.96 |

#### `interleaved_rope`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([3, 1, 128]), [16, 24, 24]]` | 155.1 | 6.20 | 25.01 | 178.4 | 11.42 | 15.62 |
| bf16 | `[torch.Size([3, 128, 128]), [16, 24, 24]]` | 153.5 | 6.20 | 24.75 | 179.2 | 11.56 | 15.51 |
| bf16 | `[torch.Size([3, 2048, 128]), [16, 24, 24]]` | 144.9 | 6.24 | 23.22 | 184.9 | 11.40 | 16.22 |
| bf16 | `[torch.Size([3, 8192, 128]), [16, 24, 24]]` | 155.5 | 6.40 | 24.30 | 176.3 | 11.56 | 15.25 |
| bf16 | `[torch.Size([3, 1, 48]), [8, 8, 8]]` | 154.0 | 6.20 | 24.85 | 179.6 | 11.48 | 15.64 |
| bf16 | `[torch.Size([3, 37, 96]), [16, 16, 16]]` | 153.0 | 6.20 | 24.68 | 179.9 | 11.51 | 15.62 |
| bf16 | `[torch.Size([3, 257, 128]), [16, 24, 24]]` | 153.5 | 6.20 | 24.76 | 187.2 | 11.63 | 16.10 |

#### `kda_gate_chunk_cumsum`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 64, 16, 128]), torch.Size([16]), 64, None, None, None]` | 35.84 | 6.24 | 5.74 | 34.77 | 12.18 | 2.85 |
| bf16 | `[torch.Size([1, 512, 16, 128]), torch.Size([16]), 64, None, None, None]` | 45.52 | 7.32 | 6.22 | 40.22 | 12.28 | 3.28 |
| bf16 | `[torch.Size([1, 2048, 16, 128]), torch.Size([16]), 64, None, None, None]` | 68.12 | 12.04 | 5.66 | 60.37 | 12.45 | 4.85 |
| bf16 | `[torch.Size([1, 8192, 16, 128]), torch.Size([16]), 64, None, None, None]` | 160.2 | 25.00 | 6.41 | 145.7 | 20.87 | 6.98 |

#### `kda_prologue`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([64, 16, 128]), torch.Size([64, 16, 128]), torch.Size([64, 16, 128]), 0.125, torch.Size([2]), torch.Size([1, 2]), 1]` | 498.4 | 6.40 | 77.88 | 553.9 | 15.44 | 35.88 |
| bf16 | `[torch.Size([512, 16, 128]), torch.Size([512, 16, 128]), torch.Size([512, 16, 128]), 0.125, torch.Size([2]), torch.Size([8, 2]), 8]` | 500.7 | 10.40 | 48.14 | 546.9 | 15.53 | 35.22 |
| bf16 | `[torch.Size([2048, 16, 128]), torch.Size([2048, 16, 128]), torch.Size([2048, 16, 128]), 0.125, torch.Size([2]), torch.Size([32, 2]), 32]` | 679.4 | 22.88 | 29.69 | 690.7 | 19.88 | 34.74 |
| bf16 | `[torch.Size([8192, 16, 128]), torch.Size([8192, 16, 128]), torch.Size([8192, 16, 128]), 0.125, torch.Size([2]), torch.Size([128, 2]), 128]` | 1502.3 | 81.40 | 18.46 | 1477.6 | 67.47 | 21.90 |

#### `kpool_assemble_softmax_rotate_write_cache`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'pool': None, 'buf': torch.Size([2, 2112]), 'chunk_k': torch.Size([4, 128]), 'chunk_score': torch.Size([4, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1]), 'chunk_src_start': torch.Size([1]), 'n_from_tail': torch.Size([1]), 'tail_logical_base': torch.Size([1]), 'loc': torch.Size([1]), 'write_mask': None}` | 6.24 | 6.24 | 1.00 | 24.97 | 25.19 | 0.99 |
| bf16 | `{'pool': None, 'buf': torch.Size([2, 2112]), 'chunk_k': torch.Size([1, 128]), 'chunk_score': torch.Size([1, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1]), 'chunk_src_start': torch.Size([1]), 'n_from_tail': torch.Size([1]), 'tail_logical_base': torch.Size([1]), 'loc': torch.Size([1]), 'write_mask': None}` | 6.40 | 6.36 | 1.01 | 25.18 | 25.17 | 1.00 |
| bf16 | `{'pool': None, 'buf': torch.Size([5, 2112]), 'chunk_k': torch.Size([256, 128]), 'chunk_score': torch.Size([256, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([64]), 'chunk_src_start': torch.Size([64]), 'n_from_tail': torch.Size([64]), 'tail_logical_base': torch.Size([64]), 'loc': torch.Size([64]), 'write_mask': None}` | 6.48 | 6.48 | 1.00 | 25.35 | 25.46 | 1.00 |
| bf16 | `{'pool': None, 'buf': torch.Size([6, 2112]), 'chunk_k': torch.Size([260, 128]), 'chunk_score': torch.Size([260, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([65]), 'chunk_src_start': torch.Size([65]), 'n_from_tail': torch.Size([65]), 'tail_logical_base': torch.Size([65]), 'loc': torch.Size([65]), 'write_mask': None}` | 6.44 | 6.44 | 1.00 | 25.50 | 25.62 | 1.00 |
| bf16 | `{'pool': None, 'buf': torch.Size([66, 2112]), 'chunk_k': torch.Size([161, 128]), 'chunk_score': torch.Size([161, 128]), 'tail_k': torch.Size([65, 4, 128]), 'tail_score': torch.Size([65, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([65]), 'chunk_src_start': torch.Size([65]), 'n_from_tail': torch.Size([65]), 'tail_logical_base': torch.Size([65]), 'loc': torch.Size([65]), 'write_mask': None}` | 6.56 | 6.56 | 1.00 | 25.58 | 25.44 | 1.01 |
| bf16 | `{'pool': None, 'buf': torch.Size([37, 2112]), 'chunk_k': torch.Size([2036, 128]), 'chunk_score': torch.Size([2036, 128]), 'tail_k': torch.Size([8, 4, 128]), 'tail_score': torch.Size([8, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([512]), 'chunk_src_start': torch.Size([512]), 'n_from_tail': torch.Size([512]), 'tail_logical_base': torch.Size([512]), 'loc': torch.Size([512]), 'write_mask': None}` | 6.88 | 6.88 | 1.00 | 25.60 | 25.60 | 1.00 |
| bf16 | `{'pool': None, 'buf': torch.Size([289, 2112]), 'chunk_k': torch.Size([2036, 128]), 'chunk_score': torch.Size([2036, 128]), 'tail_k': torch.Size([129, 4, 128]), 'tail_score': torch.Size([129, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([512]), 'chunk_src_start': torch.Size([512]), 'n_from_tail': torch.Size([512]), 'tail_logical_base': torch.Size([512]), 'loc': torch.Size([512]), 'write_mask': None}` | 6.92 | 6.92 | 1.00 | 25.57 | 25.42 | 1.01 |
| bf16 | `{'pool': None, 'buf': torch.Size([49, 2112]), 'chunk_k': torch.Size([3060, 128]), 'chunk_score': torch.Size([3060, 128]), 'tail_k': torch.Size([8, 4, 128]), 'tail_score': torch.Size([8, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([768]), 'chunk_src_start': torch.Size([768]), 'n_from_tail': torch.Size([768]), 'tail_logical_base': torch.Size([768]), 'loc': torch.Size([768]), 'write_mask': None}` | 7.28 | 7.28 | 1.00 | 25.32 | 25.23 | 1.00 |
| bf16 | `{'pool': None, 'buf': torch.Size([65, 2112]), 'chunk_k': torch.Size([4096, 128]), 'chunk_score': torch.Size([4096, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1024]), 'chunk_src_start': torch.Size([1024]), 'n_from_tail': torch.Size([1024]), 'tail_logical_base': torch.Size([1024]), 'loc': torch.Size([1024]), 'write_mask': None}` | 7.76 | 7.76 | 1.00 | 25.27 | 25.30 | 1.00 |
| bf16 | `{'pool': None, 'buf': torch.Size([513, 2112]), 'chunk_k': torch.Size([4096, 128]), 'chunk_score': torch.Size([4096, 128]), 'tail_k': torch.Size([17, 4, 128]), 'tail_score': torch.Size([17, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1024]), 'chunk_src_start': torch.Size([1024]), 'n_from_tail': torch.Size([1024]), 'tail_logical_base': torch.Size([1024]), 'loc': torch.Size([1024]), 'write_mask': None}` | 7.64 | 7.68 | 0.99 | 25.32 | 25.36 | 1.00 |
| bf16 | `{'pool': None, 'buf': torch.Size([65, 2112]), 'chunk_k': torch.Size([4048, 128]), 'chunk_score': torch.Size([4048, 128]), 'tail_k': torch.Size([32, 4, 128]), 'tail_score': torch.Size([32, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1024]), 'chunk_src_start': torch.Size([1024]), 'n_from_tail': torch.Size([1024]), 'tail_logical_base': torch.Size([1024]), 'loc': torch.Size([1024]), 'write_mask': None}` | 7.68 | 7.68 | 1.00 | 25.34 | 25.42 | 1.00 |
| bf16 | `{'pool': None, 'buf': torch.Size([97, 2112]), 'chunk_k': torch.Size([6132, 128]), 'chunk_score': torch.Size([6132, 128]), 'tail_k': torch.Size([8, 4, 128]), 'tail_score': torch.Size([8, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1536]), 'chunk_src_start': torch.Size([1536]), 'n_from_tail': torch.Size([1536]), 'tail_logical_base': torch.Size([1536]), 'loc': torch.Size([1536]), 'write_mask': None}` | 8.44 | 8.44 | 1.00 | 25.30 | 25.38 | 1.00 |
| bf16 | `{'pool': None, 'buf': torch.Size([1025, 2112]), 'chunk_k': torch.Size([8180, 128]), 'chunk_score': torch.Size([8180, 128]), 'tail_k': torch.Size([129, 4, 128]), 'tail_score': torch.Size([129, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([2048]), 'chunk_src_start': torch.Size([2048]), 'n_from_tail': torch.Size([2048]), 'tail_logical_base': torch.Size([2048]), 'loc': torch.Size([2048]), 'write_mask': None}` | 9.20 | 9.20 | 1.00 | 25.33 | 25.35 | 1.00 |
| bf16 | `{'pool': None, 'buf': torch.Size([257, 2112]), 'chunk_k': torch.Size([16384, 128]), 'chunk_score': torch.Size([16384, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([4096]), 'chunk_src_start': torch.Size([4096]), 'n_from_tail': torch.Size([4096]), 'tail_logical_base': torch.Size([4096]), 'loc': torch.Size([4096]), 'write_mask': None}` | 12.84 | 12.84 | 1.00 | 25.21 | 25.43 | 0.99 |
| bf16 | `{'pool': None, 'buf': torch.Size([257, 2112]), 'chunk_k': torch.Size([16360, 128]), 'chunk_score': torch.Size([16360, 128]), 'tail_k': torch.Size([16, 4, 128]), 'tail_score': torch.Size([16, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([4096]), 'chunk_src_start': torch.Size([4096]), 'n_from_tail': torch.Size([4096]), 'tail_logical_base': torch.Size([4096]), 'loc': torch.Size([4096]), 'write_mask': None}` | 12.64 | 12.64 | 1.00 | 25.13 | 25.41 | 0.99 |
| bf16 | `{'pool': None, 'buf': torch.Size([513, 2112]), 'chunk_k': torch.Size([32768, 128]), 'chunk_score': torch.Size([32768, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([8192]), 'chunk_src_start': torch.Size([8192]), 'n_from_tail': torch.Size([8192]), 'tail_logical_base': torch.Size([8192]), 'loc': torch.Size([8192]), 'write_mask': None}` | 19.64 | 19.64 | 1.00 | 25.16 | 25.50 | 0.99 |
| bf16 | `{'pool': None, 'buf': torch.Size([3, 2112]), 'chunk_k': torch.Size([68, 128]), 'chunk_score': torch.Size([68, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([17]), 'chunk_src_start': torch.Size([17]), 'n_from_tail': torch.Size([17]), 'tail_logical_base': torch.Size([17]), 'loc': torch.Size([17]), 'write_mask': None}` | 6.36 | 6.40 | 0.99 | 25.41 | 25.43 | 1.00 |
| bf16 | `{'pool': None, 'buf': torch.Size([3, 2112]), 'chunk_k': torch.Size([128, 128]), 'chunk_score': torch.Size([128, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([32]), 'chunk_src_start': torch.Size([32]), 'n_from_tail': torch.Size([32]), 'tail_logical_base': torch.Size([32]), 'loc': torch.Size([32]), 'write_mask': None}` | 6.40 | 6.44 | 0.99 | 25.52 | 25.43 | 1.00 |
| bf16 | `{'pool': None, 'buf': torch.Size([5, 2112]), 'chunk_k': torch.Size([122, 128]), 'chunk_score': torch.Size([122, 128]), 'tail_k': torch.Size([4, 4, 128]), 'tail_score': torch.Size([4, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([32]), 'chunk_src_start': torch.Size([32]), 'n_from_tail': torch.Size([32]), 'tail_logical_base': torch.Size([32]), 'loc': torch.Size([32]), 'write_mask': None}` | 6.36 | 6.36 | 1.00 | 25.53 | 25.41 | 1.00 |
| bf16 | `{'pool': None, 'buf': torch.Size([18, 2112]), 'chunk_k': torch.Size([1016, 128]), 'chunk_score': torch.Size([1016, 128]), 'tail_k': torch.Size([8, 4, 128]), 'tail_score': torch.Size([8, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([257]), 'chunk_src_start': torch.Size([257]), 'n_from_tail': torch.Size([257]), 'tail_logical_base': torch.Size([257]), 'loc': torch.Size([257]), 'write_mask': None}` | 6.60 | 6.48 | 1.02 | 25.34 | 25.40 | 1.00 |
| bf16 | `{'pool': None, 'buf': torch.Size([65, 2112]), 'chunk_k': torch.Size([160, 128]), 'chunk_score': torch.Size([160, 128]), 'tail_k': torch.Size([64, 4, 128]), 'tail_score': torch.Size([64, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([64]), 'chunk_src_start': torch.Size([64]), 'n_from_tail': torch.Size([64]), 'tail_logical_base': torch.Size([64]), 'loc': torch.Size([64]), 'write_mask': None}` | 6.48 | 6.48 | 1.00 | 25.51 | 25.43 | 1.00 |
| bf16 | `{'pool': None, 'buf': torch.Size([33, 2112]), 'chunk_k': torch.Size([464, 128]), 'chunk_score': torch.Size([464, 128]), 'tail_k': torch.Size([32, 4, 128]), 'tail_score': torch.Size([32, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([128]), 'chunk_src_start': torch.Size([128]), 'n_from_tail': torch.Size([128]), 'tail_logical_base': torch.Size([128]), 'loc': torch.Size([128]), 'write_mask': None}` | 6.52 | 6.52 | 1.00 | 25.48 | 25.39 | 1.00 |
| fp16 | `{'pool': None, 'buf': torch.Size([2, 2112]), 'chunk_k': torch.Size([4, 128]), 'chunk_score': torch.Size([4, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1]), 'chunk_src_start': torch.Size([1]), 'n_from_tail': torch.Size([1]), 'tail_logical_base': torch.Size([1]), 'loc': torch.Size([1]), 'write_mask': None}` | 6.24 | 6.24 | 1.00 | 25.23 | 25.47 | 0.99 |
| fp16 | `{'pool': None, 'buf': torch.Size([2, 2112]), 'chunk_k': torch.Size([1, 128]), 'chunk_score': torch.Size([1, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1]), 'chunk_src_start': torch.Size([1]), 'n_from_tail': torch.Size([1]), 'tail_logical_base': torch.Size([1]), 'loc': torch.Size([1]), 'write_mask': None}` | 6.40 | 6.40 | 1.00 | 25.33 | 25.40 | 1.00 |
| fp16 | `{'pool': None, 'buf': torch.Size([5, 2112]), 'chunk_k': torch.Size([256, 128]), 'chunk_score': torch.Size([256, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([64]), 'chunk_src_start': torch.Size([64]), 'n_from_tail': torch.Size([64]), 'tail_logical_base': torch.Size([64]), 'loc': torch.Size([64]), 'write_mask': None}` | 6.48 | 6.48 | 1.00 | 25.41 | 25.66 | 0.99 |
| fp16 | `{'pool': None, 'buf': torch.Size([6, 2112]), 'chunk_k': torch.Size([260, 128]), 'chunk_score': torch.Size([260, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([65]), 'chunk_src_start': torch.Size([65]), 'n_from_tail': torch.Size([65]), 'tail_logical_base': torch.Size([65]), 'loc': torch.Size([65]), 'write_mask': None}` | 6.48 | 6.48 | 1.00 | 25.46 | 25.37 | 1.00 |
| fp16 | `{'pool': None, 'buf': torch.Size([66, 2112]), 'chunk_k': torch.Size([161, 128]), 'chunk_score': torch.Size([161, 128]), 'tail_k': torch.Size([65, 4, 128]), 'tail_score': torch.Size([65, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([65]), 'chunk_src_start': torch.Size([65]), 'n_from_tail': torch.Size([65]), 'tail_logical_base': torch.Size([65]), 'loc': torch.Size([65]), 'write_mask': None}` | 6.56 | 6.52 | 1.01 | 25.44 | 25.44 | 1.00 |
| fp16 | `{'pool': None, 'buf': torch.Size([37, 2112]), 'chunk_k': torch.Size([2036, 128]), 'chunk_score': torch.Size([2036, 128]), 'tail_k': torch.Size([8, 4, 128]), 'tail_score': torch.Size([8, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([512]), 'chunk_src_start': torch.Size([512]), 'n_from_tail': torch.Size([512]), 'tail_logical_base': torch.Size([512]), 'loc': torch.Size([512]), 'write_mask': None}` | 6.92 | 6.92 | 1.00 | 25.40 | 25.49 | 1.00 |
| fp16 | `{'pool': None, 'buf': torch.Size([289, 2112]), 'chunk_k': torch.Size([2036, 128]), 'chunk_score': torch.Size([2036, 128]), 'tail_k': torch.Size([129, 4, 128]), 'tail_score': torch.Size([129, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([512]), 'chunk_src_start': torch.Size([512]), 'n_from_tail': torch.Size([512]), 'tail_logical_base': torch.Size([512]), 'loc': torch.Size([512]), 'write_mask': None}` | 7.00 | 6.84 | 1.02 | 25.41 | 25.60 | 0.99 |
| fp16 | `{'pool': None, 'buf': torch.Size([49, 2112]), 'chunk_k': torch.Size([3060, 128]), 'chunk_score': torch.Size([3060, 128]), 'tail_k': torch.Size([8, 4, 128]), 'tail_score': torch.Size([8, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([768]), 'chunk_src_start': torch.Size([768]), 'n_from_tail': torch.Size([768]), 'tail_logical_base': torch.Size([768]), 'loc': torch.Size([768]), 'write_mask': None}` | 7.24 | 7.24 | 1.00 | 25.41 | 25.36 | 1.00 |
| fp16 | `{'pool': None, 'buf': torch.Size([65, 2112]), 'chunk_k': torch.Size([4096, 128]), 'chunk_score': torch.Size([4096, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1024]), 'chunk_src_start': torch.Size([1024]), 'n_from_tail': torch.Size([1024]), 'tail_logical_base': torch.Size([1024]), 'loc': torch.Size([1024]), 'write_mask': None}` | 7.92 | 7.92 | 1.00 | 25.58 | 25.55 | 1.00 |
| fp16 | `{'pool': None, 'buf': torch.Size([513, 2112]), 'chunk_k': torch.Size([4096, 128]), 'chunk_score': torch.Size([4096, 128]), 'tail_k': torch.Size([17, 4, 128]), 'tail_score': torch.Size([17, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1024]), 'chunk_src_start': torch.Size([1024]), 'n_from_tail': torch.Size([1024]), 'tail_logical_base': torch.Size([1024]), 'loc': torch.Size([1024]), 'write_mask': None}` | 7.64 | 7.64 | 1.00 | 25.57 | 25.72 | 0.99 |
| fp16 | `{'pool': None, 'buf': torch.Size([65, 2112]), 'chunk_k': torch.Size([4048, 128]), 'chunk_score': torch.Size([4048, 128]), 'tail_k': torch.Size([32, 4, 128]), 'tail_score': torch.Size([32, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1024]), 'chunk_src_start': torch.Size([1024]), 'n_from_tail': torch.Size([1024]), 'tail_logical_base': torch.Size([1024]), 'loc': torch.Size([1024]), 'write_mask': None}` | 7.64 | 7.64 | 1.00 | 25.66 | 25.50 | 1.01 |
| fp16 | `{'pool': None, 'buf': torch.Size([97, 2112]), 'chunk_k': torch.Size([6132, 128]), 'chunk_score': torch.Size([6132, 128]), 'tail_k': torch.Size([8, 4, 128]), 'tail_score': torch.Size([8, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1536]), 'chunk_src_start': torch.Size([1536]), 'n_from_tail': torch.Size([1536]), 'tail_logical_base': torch.Size([1536]), 'loc': torch.Size([1536]), 'write_mask': None}` | 8.44 | 8.44 | 1.00 | 25.59 | 25.68 | 1.00 |
| fp16 | `{'pool': None, 'buf': torch.Size([1025, 2112]), 'chunk_k': torch.Size([8180, 128]), 'chunk_score': torch.Size([8180, 128]), 'tail_k': torch.Size([129, 4, 128]), 'tail_score': torch.Size([129, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([2048]), 'chunk_src_start': torch.Size([2048]), 'n_from_tail': torch.Size([2048]), 'tail_logical_base': torch.Size([2048]), 'loc': torch.Size([2048]), 'write_mask': None}` | 9.28 | 9.28 | 1.00 | 25.60 | 25.65 | 1.00 |
| fp16 | `{'pool': None, 'buf': torch.Size([257, 2112]), 'chunk_k': torch.Size([16384, 128]), 'chunk_score': torch.Size([16384, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([4096]), 'chunk_src_start': torch.Size([4096]), 'n_from_tail': torch.Size([4096]), 'tail_logical_base': torch.Size([4096]), 'loc': torch.Size([4096]), 'write_mask': None}` | 12.88 | 12.88 | 1.00 | 25.40 | 25.56 | 0.99 |
| fp16 | `{'pool': None, 'buf': torch.Size([257, 2112]), 'chunk_k': torch.Size([16360, 128]), 'chunk_score': torch.Size([16360, 128]), 'tail_k': torch.Size([16, 4, 128]), 'tail_score': torch.Size([16, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([4096]), 'chunk_src_start': torch.Size([4096]), 'n_from_tail': torch.Size([4096]), 'tail_logical_base': torch.Size([4096]), 'loc': torch.Size([4096]), 'write_mask': None}` | 12.72 | 12.16 | 1.05 | 25.38 | 25.51 | 0.99 |
| fp16 | `{'pool': None, 'buf': torch.Size([513, 2112]), 'chunk_k': torch.Size([32768, 128]), 'chunk_score': torch.Size([32768, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([8192]), 'chunk_src_start': torch.Size([8192]), 'n_from_tail': torch.Size([8192]), 'tail_logical_base': torch.Size([8192]), 'loc': torch.Size([8192]), 'write_mask': None}` | 19.72 | 19.72 | 1.00 | 25.23 | 25.54 | 0.99 |
| fp16 | `{'pool': None, 'buf': torch.Size([3, 2112]), 'chunk_k': torch.Size([68, 128]), 'chunk_score': torch.Size([68, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([17]), 'chunk_src_start': torch.Size([17]), 'n_from_tail': torch.Size([17]), 'tail_logical_base': torch.Size([17]), 'loc': torch.Size([17]), 'write_mask': None}` | 6.36 | 6.36 | 1.00 | 25.57 | 25.45 | 1.00 |
| fp16 | `{'pool': None, 'buf': torch.Size([3, 2112]), 'chunk_k': torch.Size([128, 128]), 'chunk_score': torch.Size([128, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([32]), 'chunk_src_start': torch.Size([32]), 'n_from_tail': torch.Size([32]), 'tail_logical_base': torch.Size([32]), 'loc': torch.Size([32]), 'write_mask': None}` | 6.40 | 6.40 | 1.00 | 25.43 | 25.51 | 1.00 |
| fp16 | `{'pool': None, 'buf': torch.Size([5, 2112]), 'chunk_k': torch.Size([122, 128]), 'chunk_score': torch.Size([122, 128]), 'tail_k': torch.Size([4, 4, 128]), 'tail_score': torch.Size([4, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([32]), 'chunk_src_start': torch.Size([32]), 'n_from_tail': torch.Size([32]), 'tail_logical_base': torch.Size([32]), 'loc': torch.Size([32]), 'write_mask': None}` | 6.40 | 6.40 | 1.00 | 25.49 | 25.51 | 1.00 |
| fp16 | `{'pool': None, 'buf': torch.Size([18, 2112]), 'chunk_k': torch.Size([1016, 128]), 'chunk_score': torch.Size([1016, 128]), 'tail_k': torch.Size([8, 4, 128]), 'tail_score': torch.Size([8, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([257]), 'chunk_src_start': torch.Size([257]), 'n_from_tail': torch.Size([257]), 'tail_logical_base': torch.Size([257]), 'loc': torch.Size([257]), 'write_mask': None}` | 6.60 | 6.52 | 1.01 | 25.39 | 25.48 | 1.00 |
| fp16 | `{'pool': None, 'buf': torch.Size([65, 2112]), 'chunk_k': torch.Size([160, 128]), 'chunk_score': torch.Size([160, 128]), 'tail_k': torch.Size([64, 4, 128]), 'tail_score': torch.Size([64, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([64]), 'chunk_src_start': torch.Size([64]), 'n_from_tail': torch.Size([64]), 'tail_logical_base': torch.Size([64]), 'loc': torch.Size([64]), 'write_mask': None}` | 6.44 | 6.44 | 1.00 | 25.57 | 25.40 | 1.01 |
| fp16 | `{'pool': None, 'buf': torch.Size([33, 2112]), 'chunk_k': torch.Size([464, 128]), 'chunk_score': torch.Size([464, 128]), 'tail_k': torch.Size([32, 4, 128]), 'tail_score': torch.Size([32, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([128]), 'chunk_src_start': torch.Size([128]), 'n_from_tail': torch.Size([128]), 'tail_logical_base': torch.Size([128]), 'loc': torch.Size([128]), 'write_mask': None}` | 6.48 | 6.48 | 1.00 | 25.69 | 25.61 | 1.00 |
| fp32 | `{'pool': None, 'buf': torch.Size([2, 2112]), 'chunk_k': torch.Size([4, 128]), 'chunk_score': torch.Size([4, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1]), 'chunk_src_start': torch.Size([1]), 'n_from_tail': torch.Size([1]), 'tail_logical_base': torch.Size([1]), 'loc': torch.Size([1]), 'write_mask': None}` | 6.20 | 6.20 | 1.00 | 25.25 | 25.54 | 0.99 |
| fp32 | `{'pool': None, 'buf': torch.Size([2, 2112]), 'chunk_k': torch.Size([1, 128]), 'chunk_score': torch.Size([1, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1]), 'chunk_src_start': torch.Size([1]), 'n_from_tail': torch.Size([1]), 'tail_logical_base': torch.Size([1]), 'loc': torch.Size([1]), 'write_mask': None}` | 6.20 | 6.20 | 1.00 | 25.37 | 25.55 | 0.99 |
| fp32 | `{'pool': None, 'buf': torch.Size([5, 2112]), 'chunk_k': torch.Size([256, 128]), 'chunk_score': torch.Size([256, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([64]), 'chunk_src_start': torch.Size([64]), 'n_from_tail': torch.Size([64]), 'tail_logical_base': torch.Size([64]), 'loc': torch.Size([64]), 'write_mask': None}` | 6.48 | 6.48 | 1.00 | 25.41 | 25.72 | 0.99 |
| fp32 | `{'pool': None, 'buf': torch.Size([6, 2112]), 'chunk_k': torch.Size([260, 128]), 'chunk_score': torch.Size([260, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([65]), 'chunk_src_start': torch.Size([65]), 'n_from_tail': torch.Size([65]), 'tail_logical_base': torch.Size([65]), 'loc': torch.Size([65]), 'write_mask': None}` | 6.56 | 6.56 | 1.00 | 25.62 | 25.79 | 0.99 |
| fp32 | `{'pool': None, 'buf': torch.Size([66, 2112]), 'chunk_k': torch.Size([161, 128]), 'chunk_score': torch.Size([161, 128]), 'tail_k': torch.Size([65, 4, 128]), 'tail_score': torch.Size([65, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([65]), 'chunk_src_start': torch.Size([65]), 'n_from_tail': torch.Size([65]), 'tail_logical_base': torch.Size([65]), 'loc': torch.Size([65]), 'write_mask': None}` | 6.52 | 6.52 | 1.00 | 25.50 | 25.66 | 0.99 |
| fp32 | `{'pool': None, 'buf': torch.Size([37, 2112]), 'chunk_k': torch.Size([2036, 128]), 'chunk_score': torch.Size([2036, 128]), 'tail_k': torch.Size([8, 4, 128]), 'tail_score': torch.Size([8, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([512]), 'chunk_src_start': torch.Size([512]), 'n_from_tail': torch.Size([512]), 'tail_logical_base': torch.Size([512]), 'loc': torch.Size([512]), 'write_mask': None}` | 7.16 | 7.12 | 1.01 | 25.62 | 25.50 | 1.00 |
| fp32 | `{'pool': None, 'buf': torch.Size([289, 2112]), 'chunk_k': torch.Size([2036, 128]), 'chunk_score': torch.Size([2036, 128]), 'tail_k': torch.Size([129, 4, 128]), 'tail_score': torch.Size([129, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([512]), 'chunk_src_start': torch.Size([512]), 'n_from_tail': torch.Size([512]), 'tail_logical_base': torch.Size([512]), 'loc': torch.Size([512]), 'write_mask': None}` | 7.04 | 7.00 | 1.01 | 25.63 | 25.68 | 1.00 |
| fp32 | `{'pool': None, 'buf': torch.Size([49, 2112]), 'chunk_k': torch.Size([3060, 128]), 'chunk_score': torch.Size([3060, 128]), 'tail_k': torch.Size([8, 4, 128]), 'tail_score': torch.Size([8, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([768]), 'chunk_src_start': torch.Size([768]), 'n_from_tail': torch.Size([768]), 'tail_logical_base': torch.Size([768]), 'loc': torch.Size([768]), 'write_mask': None}` | 7.32 | 7.32 | 1.00 | 25.54 | 25.42 | 1.00 |
| fp32 | `{'pool': None, 'buf': torch.Size([65, 2112]), 'chunk_k': torch.Size([4096, 128]), 'chunk_score': torch.Size([4096, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1024]), 'chunk_src_start': torch.Size([1024]), 'n_from_tail': torch.Size([1024]), 'tail_logical_base': torch.Size([1024]), 'loc': torch.Size([1024]), 'write_mask': None}` | 7.80 | 7.80 | 1.00 | 25.43 | 25.45 | 1.00 |
| fp32 | `{'pool': None, 'buf': torch.Size([513, 2112]), 'chunk_k': torch.Size([4096, 128]), 'chunk_score': torch.Size([4096, 128]), 'tail_k': torch.Size([17, 4, 128]), 'tail_score': torch.Size([17, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1024]), 'chunk_src_start': torch.Size([1024]), 'n_from_tail': torch.Size([1024]), 'tail_logical_base': torch.Size([1024]), 'loc': torch.Size([1024]), 'write_mask': None}` | 7.80 | 7.80 | 1.00 | 25.55 | 25.62 | 1.00 |
| fp32 | `{'pool': None, 'buf': torch.Size([65, 2112]), 'chunk_k': torch.Size([4048, 128]), 'chunk_score': torch.Size([4048, 128]), 'tail_k': torch.Size([32, 4, 128]), 'tail_score': torch.Size([32, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1024]), 'chunk_src_start': torch.Size([1024]), 'n_from_tail': torch.Size([1024]), 'tail_logical_base': torch.Size([1024]), 'loc': torch.Size([1024]), 'write_mask': None}` | 7.88 | 7.88 | 1.00 | 25.45 | 25.51 | 1.00 |
| fp32 | `{'pool': None, 'buf': torch.Size([97, 2112]), 'chunk_k': torch.Size([6132, 128]), 'chunk_score': torch.Size([6132, 128]), 'tail_k': torch.Size([8, 4, 128]), 'tail_score': torch.Size([8, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([1536]), 'chunk_src_start': torch.Size([1536]), 'n_from_tail': torch.Size([1536]), 'tail_logical_base': torch.Size([1536]), 'loc': torch.Size([1536]), 'write_mask': None}` | 8.72 | 8.68 | 1.00 | 25.58 | 25.60 | 1.00 |
| fp32 | `{'pool': None, 'buf': torch.Size([1025, 2112]), 'chunk_k': torch.Size([8180, 128]), 'chunk_score': torch.Size([8180, 128]), 'tail_k': torch.Size([129, 4, 128]), 'tail_score': torch.Size([129, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([2048]), 'chunk_src_start': torch.Size([2048]), 'n_from_tail': torch.Size([2048]), 'tail_logical_base': torch.Size([2048]), 'loc': torch.Size([2048]), 'write_mask': None}` | 9.44 | 9.44 | 1.00 | 25.48 | 25.55 | 1.00 |
| fp32 | `{'pool': None, 'buf': torch.Size([257, 2112]), 'chunk_k': torch.Size([16384, 128]), 'chunk_score': torch.Size([16384, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([4096]), 'chunk_src_start': torch.Size([4096]), 'n_from_tail': torch.Size([4096]), 'tail_logical_base': torch.Size([4096]), 'loc': torch.Size([4096]), 'write_mask': None}` | 13.48 | 13.48 | 1.00 | 25.37 | 25.60 | 0.99 |
| fp32 | `{'pool': None, 'buf': torch.Size([257, 2112]), 'chunk_k': torch.Size([16360, 128]), 'chunk_score': torch.Size([16360, 128]), 'tail_k': torch.Size([16, 4, 128]), 'tail_score': torch.Size([16, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([4096]), 'chunk_src_start': torch.Size([4096]), 'n_from_tail': torch.Size([4096]), 'tail_logical_base': torch.Size([4096]), 'loc': torch.Size([4096]), 'write_mask': None}` | 13.48 | 13.48 | 1.00 | 25.49 | 25.71 | 0.99 |
| fp32 | `{'pool': None, 'buf': torch.Size([513, 2112]), 'chunk_k': torch.Size([32768, 128]), 'chunk_score': torch.Size([32768, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([8192]), 'chunk_src_start': torch.Size([8192]), 'n_from_tail': torch.Size([8192]), 'tail_logical_base': torch.Size([8192]), 'loc': torch.Size([8192]), 'write_mask': None}` | 20.12 | 20.12 | 1.00 | 25.10 | 25.45 | 0.99 |
| fp32 | `{'pool': None, 'buf': torch.Size([3, 2112]), 'chunk_k': torch.Size([68, 128]), 'chunk_score': torch.Size([68, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([17]), 'chunk_src_start': torch.Size([17]), 'n_from_tail': torch.Size([17]), 'tail_logical_base': torch.Size([17]), 'loc': torch.Size([17]), 'write_mask': None}` | 6.32 | 6.32 | 1.00 | 25.22 | 25.36 | 0.99 |
| fp32 | `{'pool': None, 'buf': torch.Size([3, 2112]), 'chunk_k': torch.Size([128, 128]), 'chunk_score': torch.Size([128, 128]), 'tail_k': torch.Size([1, 4, 128]), 'tail_score': torch.Size([1, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([32]), 'chunk_src_start': torch.Size([32]), 'n_from_tail': torch.Size([32]), 'tail_logical_base': torch.Size([32]), 'loc': torch.Size([32]), 'write_mask': None}` | 6.40 | 6.40 | 1.00 | 25.42 | 25.46 | 1.00 |
| fp32 | `{'pool': None, 'buf': torch.Size([5, 2112]), 'chunk_k': torch.Size([122, 128]), 'chunk_score': torch.Size([122, 128]), 'tail_k': torch.Size([4, 4, 128]), 'tail_score': torch.Size([4, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([32]), 'chunk_src_start': torch.Size([32]), 'n_from_tail': torch.Size([32]), 'tail_logical_base': torch.Size([32]), 'loc': torch.Size([32]), 'write_mask': None}` | 6.40 | 6.40 | 1.00 | 25.55 | 25.14 | 1.02 |
| fp32 | `{'pool': None, 'buf': torch.Size([18, 2112]), 'chunk_k': torch.Size([1016, 128]), 'chunk_score': torch.Size([1016, 128]), 'tail_k': torch.Size([8, 4, 128]), 'tail_score': torch.Size([8, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([257]), 'chunk_src_start': torch.Size([257]), 'n_from_tail': torch.Size([257]), 'tail_logical_base': torch.Size([257]), 'loc': torch.Size([257]), 'write_mask': None}` | 6.68 | 6.68 | 1.00 | 25.22 | 25.09 | 1.01 |
| fp32 | `{'pool': None, 'buf': torch.Size([65, 2112]), 'chunk_k': torch.Size([160, 128]), 'chunk_score': torch.Size([160, 128]), 'tail_k': torch.Size([64, 4, 128]), 'tail_score': torch.Size([64, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([64]), 'chunk_src_start': torch.Size([64]), 'n_from_tail': torch.Size([64]), 'tail_logical_base': torch.Size([64]), 'loc': torch.Size([64]), 'write_mask': None}` | 6.44 | 6.44 | 1.00 | 25.16 | 25.15 | 1.00 |
| fp32 | `{'pool': None, 'buf': torch.Size([33, 2112]), 'chunk_k': torch.Size([464, 128]), 'chunk_score': torch.Size([464, 128]), 'tail_k': torch.Size([32, 4, 128]), 'tail_score': torch.Size([32, 4, 128]), 'ape': torch.Size([4, 128]), 'round_scale': True, 'req_pool_idx': torch.Size([128]), 'chunk_src_start': torch.Size([128]), 'n_from_tail': torch.Size([128]), 'tail_logical_base': torch.Size([128]), 'loc': torch.Size([128]), 'write_mask': None}` | 6.56 | 6.56 | 1.00 | 25.04 | 24.96 | 1.00 |

#### `l2norm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 64])]` | 19.08 | 6.16 | 3.10 | 29.50 | 13.16 | 2.24 |
| bf16 | `[torch.Size([1, 128])]` | 18.68 | 6.16 | 3.03 | 28.71 | 12.98 | 2.21 |
| bf16 | `[torch.Size([1, 256])]` | 18.96 | 6.16 | 3.08 | 29.29 | 13.00 | 2.25 |
| bf16 | `[torch.Size([32, 64])]` | 20.60 | 6.16 | 3.34 | 29.40 | 13.14 | 2.24 |
| bf16 | `[torch.Size([32, 128])]` | 19.52 | 6.04 | 3.23 | 30.00 | 13.09 | 2.29 |
| bf16 | `[torch.Size([32, 256])]` | 20.60 | 6.20 | 3.32 | 31.90 | 13.14 | 2.43 |
| bf16 | `[torch.Size([512, 64])]` | 21.56 | 6.20 | 3.48 | 31.29 | 13.31 | 2.35 |
| bf16 | `[torch.Size([512, 128])]` | 21.20 | 6.24 | 3.40 | 31.59 | 13.60 | 2.32 |
| bf16 | `[torch.Size([512, 256])]` | 21.76 | 6.24 | 3.49 | 31.29 | 13.56 | 2.31 |
| bf16 | `[torch.Size([4096, 64])]` | 22.40 | 6.24 | 3.59 | 31.52 | 13.49 | 2.34 |
| bf16 | `[torch.Size([4096, 128])]` | 23.40 | 6.28 | 3.73 | 30.68 | 17.82 | 1.72 |
| bf16 | `[torch.Size([4096, 256])]` | 27.40 | 6.44 | 4.25 | 31.28 | 13.43 | 2.33 |
| bf16 | `[torch.Size([83, 128])]` | 20.80 | 6.16 | 3.38 | 30.59 | 13.32 | 2.30 |
| bf16 | `[torch.Size([256, 256])]` | 21.32 | 6.20 | 3.44 | 42.94 | 18.66 | 2.30 |
| bf16 | `[torch.Size([3, 1024])]` | 21.56 | 6.20 | 3.48 | 31.74 | 22.54 | 1.41 |

#### `layernorm_modulate`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 77, 2240]), torch.Size([1, 2240]), torch.Size([1, 2240]), 1e-06]` | 25.40 | 6.24 | 4.07 | 38.72 | 12.06 | 3.21 |
| bf16 | `[torch.Size([1, 1024, 2240]), torch.Size([1, 2240]), torch.Size([1, 2240]), 1e-06]` | 41.96 | 7.24 | 5.80 | 40.00 | 12.28 | 3.26 |
| bf16 | `[torch.Size([1, 4096, 2240]), torch.Size([1, 2240]), torch.Size([1, 2240]), 1e-06]` | 74.60 | 13.80 | 5.41 | 67.02 | 12.18 | 5.50 |
| bf16 | `[torch.Size([2, 77, 2240]), torch.Size([2, 2240]), torch.Size([2, 2240]), 1e-06]` | 27.76 | 6.28 | 4.42 | 39.05 | 12.17 | 3.21 |
| bf16 | `[torch.Size([2, 1024, 2240]), torch.Size([2, 2240]), torch.Size([2, 2240]), 1e-06]` | 55.68 | 9.24 | 6.03 | 46.02 | 12.38 | 3.72 |
| bf16 | `[torch.Size([2, 4096, 2240]), torch.Size([2, 2240]), torch.Size([2, 2240]), 1e-06]` | 133.9 | 20.40 | 6.56 | 122.8 | 16.93 | 7.25 |
| bf16 | `[torch.Size([8, 77, 2240]), torch.Size([8, 2240]), torch.Size([8, 2240]), 1e-06]` | 41.52 | 6.56 | 6.33 | 34.62 | 11.84 | 2.92 |
| bf16 | `[torch.Size([8, 1024, 2240]), torch.Size([8, 2240]), torch.Size([8, 2240]), 1e-06]` | 136.6 | 20.92 | 6.53 | 126.8 | 17.06 | 7.43 |
| bf16 | `[torch.Size([8, 4096, 2240]), torch.Size([8, 2240]), torch.Size([8, 2240]), 1e-06]` | 510.9 | 88.32 | 5.78 | 484.8 | 84.34 | 5.75 |

#### `layernorm_scale_shift_gate_select01`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 77, 2240]), None, None, torch.Size([1, 2240]), torch.Size([1, 2240]), torch.Size([1, 2240]), torch.Size([1, 2240]), torch.Size([1, 2240]), torch.Size([1, 2240]), torch.Size([1, 77]), 1e-06]` | 70.62 | 6.64 | 10.64 | 99.27 | 20.25 | 4.90 |
| bf16 | `[torch.Size([1, 1024, 2240]), None, None, torch.Size([1, 2240]), torch.Size([1, 2240]), torch.Size([1, 2240]), torch.Size([1, 2240]), torch.Size([1, 2240]), torch.Size([1, 2240]), torch.Size([1, 1024]), 1e-06]` | 91.24 | 8.28 | 11.02 | 97.05 | 20.43 | 4.75 |
| bf16 | `[torch.Size([1, 4096, 2240]), None, None, torch.Size([1, 2240]), torch.Size([1, 2240]), torch.Size([1, 2240]), torch.Size([1, 2240]), torch.Size([1, 2240]), torch.Size([1, 2240]), torch.Size([1, 4096]), 1e-06]` | 179.1 | 17.24 | 10.39 | 174.5 | 20.67 | 8.44 |
| bf16 | `[torch.Size([2, 77, 2240]), None, None, torch.Size([2, 2240]), torch.Size([2, 2240]), torch.Size([2, 2240]), torch.Size([2, 2240]), torch.Size([2, 2240]), torch.Size([2, 2240]), torch.Size([2, 77]), 1e-06]` | 67.28 | 6.60 | 10.19 | 102.6 | 20.52 | 5.00 |
| bf16 | `[torch.Size([2, 1024, 2240]), None, None, torch.Size([2, 2240]), torch.Size([2, 2240]), torch.Size([2, 2240]), torch.Size([2, 2240]), torch.Size([2, 2240]), torch.Size([2, 2240]), torch.Size([2, 1024]), 1e-06]` | 128.1 | 11.00 | 11.65 | 115.6 | 20.44 | 5.65 |
| bf16 | `[torch.Size([2, 4096, 2240]), None, None, torch.Size([2, 2240]), torch.Size([2, 2240]), torch.Size([2, 2240]), torch.Size([2, 2240]), torch.Size([2, 2240]), torch.Size([2, 2240]), torch.Size([2, 4096]), 1e-06]` | 318.7 | 29.16 | 10.93 | 314.2 | 20.32 | 15.46 |
| bf16 | `[torch.Size([8, 77, 2240]), None, None, torch.Size([8, 2240]), torch.Size([8, 2240]), torch.Size([8, 2240]), torch.Size([8, 2240]), torch.Size([8, 2240]), torch.Size([8, 2240]), torch.Size([8, 77]), 1e-06]` | 88.60 | 7.48 | 11.85 | 102.5 | 20.52 | 5.00 |
| bf16 | `[torch.Size([8, 1024, 2240]), None, None, torch.Size([8, 2240]), torch.Size([8, 2240]), torch.Size([8, 2240]), torch.Size([8, 2240]), torch.Size([8, 2240]), torch.Size([8, 2240]), torch.Size([8, 1024]), 1e-06]` | 325.8 | 29.84 | 10.92 | 321.0 | 20.27 | 15.84 |
| bf16 | `[torch.Size([8, 4096, 2240]), None, None, torch.Size([8, 2240]), torch.Size([8, 2240]), torch.Size([8, 2240]), torch.Size([8, 2240]), torch.Size([8, 2240]), torch.Size([8, 2240]), torch.Size([8, 4096]), 1e-06]` | 1268.2 | 103.7 | 12.23 | 1250.0 | 92.67 | 13.49 |

#### `linear_decode_forward`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | `[torch.Size([1, 8, 1, 128]), torch.Size([1, 8, 1, 128]), torch.Size([1, 8, 1, 128]), torch.Size([3, 8, 128, 128]), torch.Size([8]), torch.Size([1]), 32]` | 66.60 | 6.36 | 10.47 | 72.20 | 18.27 | 3.95 |
| fp32 | `[torch.Size([8, 8, 1, 128]), torch.Size([8, 8, 1, 128]), torch.Size([8, 8, 1, 128]), torch.Size([10, 8, 128, 128]), torch.Size([8]), torch.Size([8]), 32]` | 439.5 | 7.16 | 61.38 | 452.8 | 18.21 | 24.86 |
| fp32 | `[torch.Size([64, 8, 1, 128]), torch.Size([64, 8, 1, 128]), torch.Size([64, 8, 1, 128]), torch.Size([66, 8, 128, 128]), torch.Size([8]), torch.Size([64]), 32]` | 3572.9 | 15.16 | 235.68 | 3547.9 | 18.56 | 191.15 |
| fp32 | `[torch.Size([256, 8, 1, 128]), torch.Size([256, 8, 1, 128]), torch.Size([256, 8, 1, 128]), torch.Size([258, 8, 128, 128]), torch.Size([8]), torch.Size([256]), 32]` | 13914 | 2072.9 | 6.71 | 14230 | 1695.0 | 8.40 |

#### `log_scaling_tau`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp16 | `[torch.Size([1, 16, 128]), torch.Size([1])]` | 10.64 | 6.24 | 1.71 | 14.66 | 10.86 | 1.35 |
| fp16 | `[torch.Size([128, 16, 128]), torch.Size([128])]` | 11.92 | 6.28 | 1.90 | 14.47 | 10.98 | 1.32 |
| fp16 | `[torch.Size([2048, 16, 128]), torch.Size([2048])]` | 25.64 | 7.16 | 3.58 | 20.59 | 11.85 | 1.74 |
| fp16 | `[torch.Size([8192, 16, 128]), torch.Size([8192])]` | 65.76 | 14.84 | 4.43 | 51.96 | 12.02 | 4.32 |
| fp16 | `[torch.Size([1, 128]), torch.Size([1])]` | 9.92 | 6.08 | 1.63 | 14.64 | 11.40 | 1.28 |
| fp16 | `[torch.Size([37, 8, 64]), torch.Size([37])]` | 11.36 | 6.24 | 1.82 | 14.45 | 10.98 | 1.32 |
| fp16 | `[torch.Size([129, 512]), torch.Size([129])]` | 11.76 | 6.24 | 1.88 | 14.21 | 10.99 | 1.29 |

#### `ltx2_split_rotary`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 1, 2048]), torch.Size([1, 16, 1, 64]), torch.Size([1, 16, 1, 64])]` | 41.36 | 6.24 | 6.63 | 65.51 | 10.97 | 5.97 |
| bf16 | `[torch.Size([1, 64, 2048]), torch.Size([1, 16, 64, 64]), torch.Size([1, 16, 64, 64])]` | 43.84 | 6.16 | 7.12 | 71.12 | 11.10 | 6.41 |
| bf16 | `[torch.Size([1, 1024, 2048]), torch.Size([1, 16, 1024, 64]), torch.Size([1, 16, 1024, 64])]` | 69.72 | 6.68 | 10.44 | 65.82 | 11.13 | 5.92 |
| bf16 | `[torch.Size([1, 8192, 2048]), torch.Size([1, 16, 8192, 64]), torch.Size([1, 16, 8192, 64])]` | 201.8 | 32.48 | 6.21 | 205.1 | 15.10 | 13.59 |

#### `mamba_layernorm_gated`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 4096]), torch.Size([4096]), torch.Size([4096]), 1e-05], {'z': torch.Size([1, 4096]), 'group_size': 128})` | 40.92 | 6.08 | 6.73 | 71.72 | 13.25 | 5.41 |
| bf16 | `([torch.Size([8, 4096]), torch.Size([4096]), torch.Size([4096]), 1e-05], {'z': torch.Size([8, 4096]), 'group_size': 128})` | 43.76 | 6.20 | 7.06 | 72.09 | 13.45 | 5.36 |
| bf16 | `([torch.Size([64, 4096]), torch.Size([4096]), torch.Size([4096]), 1e-05], {'z': torch.Size([64, 4096]), 'group_size': 128})` | 43.72 | 6.28 | 6.96 | 71.94 | 14.62 | 4.92 |
| bf16 | `([torch.Size([512, 4096]), torch.Size([4096]), torch.Size([4096]), 1e-05], {'z': torch.Size([512, 4096]), 'group_size': 128})` | 67.28 | 7.32 | 9.19 | 72.40 | 13.21 | 5.48 |
| bf16 | `([torch.Size([4096, 4096]), torch.Size([4096]), torch.Size([4096]), 1e-05], {'z': torch.Size([4096, 4096]), 'group_size': 128})` | 259.0 | 31.76 | 8.16 | 250.4 | 17.22 | 14.54 |
| bf16 | `([torch.Size([1, 64]), torch.Size([64]), torch.Size([64]), 1e-05], {'z': torch.Size([1, 64]), 'group_size': 64})` | 36.52 | 6.08 | 6.01 | 64.76 | 13.04 | 4.97 |
| bf16 | `([torch.Size([37, 256]), torch.Size([256]), torch.Size([256]), 1e-05], {'z': torch.Size([37, 256]), 'group_size': 64})` | 41.32 | 6.20 | 6.66 | 59.84 | 13.18 | 4.54 |
| bf16 | `([torch.Size([83, 512]), torch.Size([512]), torch.Size([512]), 1e-05], {'z': torch.Size([83, 512]), 'group_size': 128})` | 44.00 | 6.24 | 7.05 | 60.33 | 13.22 | 4.56 |
| bf16 | `([torch.Size([4, 1024]), torch.Size([1024]), torch.Size([1024]), 1e-05], {'z': torch.Size([4, 1024]), 'group_size': 1024})` | 49.84 | 6.24 | 7.99 | 61.22 | 13.21 | 4.64 |

#### `memcpy_triton`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([8, 4096]), torch.Size([8, 4096]), 0, torch.Size([1]), torch.Size([1]), True]` | 35.52 | 6.20 | 5.73 | 32.43 | 12.64 | 2.57 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([64, 4096]), 0, torch.Size([1]), torch.Size([1]), True]` | 35.08 | 6.24 | 5.62 | 34.06 | 13.72 | 2.48 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([512, 4096]), 0, torch.Size([1]), torch.Size([1]), True]` | 35.56 | 6.24 | 5.70 | 32.15 | 12.36 | 2.60 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([4096, 4096]), 0, torch.Size([1]), torch.Size([1]), True]` | 52.94 | 10.28 | 5.15 | 39.26 | 12.48 | 3.15 |
| bf16 | `[torch.Size([16384, 4096]), torch.Size([16384, 4096]), 0, torch.Size([1]), torch.Size([1]), True]` | 114.3 | 38.60 | 2.96 | 95.25 | 24.11 | 3.95 |

#### `merge_state`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 32, 128]), torch.Size([1, 32]), torch.Size([1, 32, 128]), torch.Size([1, 32])]` | 68.52 | 6.16 | 11.12 | 96.26 | 15.58 | 6.18 |
| bf16 | `[torch.Size([8, 32, 128]), torch.Size([8, 32]), torch.Size([8, 32, 128]), torch.Size([8, 32])]` | 71.44 | 6.24 | 11.45 | 94.42 | 15.80 | 5.97 |
| bf16 | `[torch.Size([64, 32, 128]), torch.Size([64, 32]), torch.Size([64, 32, 128]), torch.Size([64, 32])]` | 70.04 | 6.28 | 11.15 | 97.18 | 15.94 | 6.10 |
| bf16 | `[torch.Size([512, 32, 128]), torch.Size([512, 32]), torch.Size([512, 32, 128]), torch.Size([512, 32])]` | 67.84 | 7.24 | 9.37 | 96.98 | 15.82 | 6.13 |
| bf16 | `[torch.Size([4096, 32, 128]), torch.Size([4096, 32]), torch.Size([4096, 32, 128]), torch.Size([4096, 32])]` | 167.0 | 31.76 | 5.26 | 156.4 | 16.01 | 9.77 |
| bf16 | `[torch.Size([7, 4, 64]), torch.Size([7, 4]), torch.Size([7, 4, 64]), torch.Size([7, 4])]` | 70.30 | 6.12 | 11.49 | 100.8 | 15.79 | 6.38 |
| bf16 | `[torch.Size([83, 16, 128]), torch.Size([83, 16]), torch.Size([83, 16, 128]), torch.Size([83, 16])]` | 61.08 | 6.20 | 9.85 | 96.05 | 16.00 | 6.00 |
| bf16 | `[torch.Size([3, 32, 512]), torch.Size([3, 32]), torch.Size([3, 32, 512]), torch.Size([3, 32])]` | 60.80 | 6.20 | 9.81 | 98.09 | 15.84 | 6.19 |

#### `mla_kv_pack_quantize_fp8`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'k_nope': torch.Size([1, 1, 512]), 'k_pe': torch.Size([1, 64]), 'v': torch.Size([1, 1, 512]), 'k_scale_inv': 1.0, 'v_scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 25.08 | 6.12 | 4.10 | 43.34 | 13.24 | 3.27 |
| bf16 | `{'k_nope': torch.Size([1, 16, 512]), 'k_pe': torch.Size([1, 64]), 'v': torch.Size([1, 16, 512]), 'k_scale_inv': 1.0, 'v_scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 28.52 | 6.08 | 4.69 | 42.98 | 13.30 | 3.23 |
| bf16 | `{'k_nope': torch.Size([8, 1, 512]), 'k_pe': torch.Size([8, 64]), 'v': torch.Size([8, 1, 512]), 'k_scale_inv': 1.0, 'v_scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 27.84 | 6.12 | 4.55 | 42.98 | 13.26 | 3.24 |
| bf16 | `{'k_nope': torch.Size([8, 16, 512]), 'k_pe': torch.Size([8, 64]), 'v': torch.Size([8, 16, 512]), 'k_scale_inv': 1.0, 'v_scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 30.96 | 6.20 | 4.99 | 42.95 | 13.37 | 3.21 |
| bf16 | `{'k_nope': torch.Size([64, 1, 512]), 'k_pe': torch.Size([64, 64]), 'v': torch.Size([64, 1, 512]), 'k_scale_inv': 1.0, 'v_scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 28.92 | 6.20 | 4.66 | 43.54 | 13.21 | 3.30 |
| bf16 | `{'k_nope': torch.Size([64, 16, 512]), 'k_pe': torch.Size([64, 64]), 'v': torch.Size([64, 16, 512]), 'k_scale_inv': 1.0, 'v_scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 35.08 | 6.32 | 5.55 | 42.99 | 13.36 | 3.22 |
| bf16 | `{'k_nope': torch.Size([512, 1, 512]), 'k_pe': torch.Size([512, 64]), 'v': torch.Size([512, 1, 512]), 'k_scale_inv': 1.0, 'v_scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 31.36 | 6.24 | 5.03 | 43.43 | 13.28 | 3.27 |
| bf16 | `{'k_nope': torch.Size([512, 16, 512]), 'k_pe': torch.Size([512, 64]), 'v': torch.Size([512, 16, 512]), 'k_scale_inv': 1.0, 'v_scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 74.80 | 9.76 | 7.66 | 61.52 | 13.22 | 4.65 |
| bf16 | `{'k_nope': torch.Size([4096, 1, 512]), 'k_pe': torch.Size([4096, 64]), 'v': torch.Size([4096, 1, 512]), 'k_scale_inv': 1.0, 'v_scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 48.44 | 8.40 | 5.77 | 43.52 | 13.28 | 3.28 |
| bf16 | `{'k_nope': torch.Size([4096, 16, 512]), 'k_pe': torch.Size([4096, 64]), 'v': torch.Size([4096, 16, 512]), 'k_scale_inv': 1.0, 'v_scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 385.6 | 40.80 | 9.45 | 375.4 | 37.14 | 10.11 |
| bf16 | `{'k_nope': torch.Size([7, 8, 512]), 'k_pe': torch.Size([7, 64]), 'v': torch.Size([7, 8, 512]), 'k_scale_inv': 1.0, 'v_scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 30.60 | 6.20 | 4.94 | 46.91 | 13.62 | 3.44 |
| bf16 | `{'k_nope': torch.Size([333, 1, 512]), 'k_pe': torch.Size([333, 64]), 'v': torch.Size([333, 1, 512]), 'k_scale_inv': 1.0, 'v_scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 31.92 | 6.20 | 5.15 | 46.80 | 13.49 | 3.47 |
| bf16 | `{'k_nope': torch.Size([256, 8, 512]), 'k_pe': torch.Size([256, 64]), 'v': torch.Size([256, 8, 512]), 'k_scale_inv': 1.0, 'v_scale_inv': 1.0, 'fp8_dtype': torch.float8_e4m3fn}` | 42.64 | 6.40 | 6.66 | 47.88 | 13.63 | 3.51 |

#### `moe_align_block_size`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 8]), 257, 128, torch.Size([1024]), torch.Size([8]), torch.Size([1]), torch.Size([258])], {'pad_sorted_token_ids': True})` | 7687.8 | 6.20 | 1239.97 | 8556.9 | 18.88 | 453.15 |
| bf16 | `([torch.Size([8, 8]), 257, 128, torch.Size([8192]), torch.Size([64]), torch.Size([1]), torch.Size([258])], {'pad_sorted_token_ids': True})` | 9287.0 | 6.20 | 1497.91 | 9337.5 | 18.86 | 495.12 |
| bf16 | `([torch.Size([64, 8]), 257, 128, torch.Size([33278]), torch.Size([260]), torch.Size([1]), torch.Size([258])], {'pad_sorted_token_ids': True})` | 10235 | 6.84 | 1496.38 | 11332 | 19.19 | 590.40 |
| bf16 | `([torch.Size([512, 8]), 257, 128, torch.Size([36862]), torch.Size([288]), torch.Size([1]), torch.Size([258])], {'pad_sorted_token_ids': True})` | 10686 | 10.80 | 989.44 | 11837 | 31.63 | 374.27 |
| bf16 | `([torch.Size([4096, 8]), 257, 128, torch.Size([65534]), torch.Size([512]), torch.Size([1]), torch.Size([258])], {'pad_sorted_token_ids': True})` | 10558 | 18.04 | 585.24 | 11860 | 46.77 | 253.60 |
| bf16 | `([torch.Size([16384, 8]), 257, 128, torch.Size([163838]), torch.Size([1280]), torch.Size([1]), torch.Size([258])], {'pad_sorted_token_ids': True})` | 11204 | 19.84 | 564.74 | 12666 | 47.23 | 268.17 |

#### `moe_align_single_token`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 1]), 16]` | 52.32 | 6.12 | 8.55 | 64.84 | 16.43 | 3.95 |
| bf16 | `[torch.Size([1, 1]), 64]` | 50.36 | 6.12 | 8.23 | 63.95 | 16.27 | 3.93 |
| bf16 | `[torch.Size([1, 4]), 16]` | 134.0 | 6.12 | 21.89 | 146.7 | 16.05 | 9.14 |
| bf16 | `[torch.Size([1, 4]), 64]` | 134.8 | 6.12 | 22.02 | 137.9 | 16.11 | 8.56 |
| bf16 | `[torch.Size([1, 8]), 16]` | 236.0 | 6.08 | 38.82 | 237.1 | 15.97 | 14.84 |
| bf16 | `[torch.Size([1, 8]), 64]` | 236.9 | 6.08 | 38.97 | 235.5 | 16.12 | 14.60 |
| bf16 | `[torch.Size([1, 1]), 128]` | 50.48 | 6.12 | 8.25 | 59.64 | 16.22 | 3.68 |
| bf16 | `[torch.Size([1, 4]), 128]` | 129.9 | 6.12 | 21.23 | 136.9 | 16.24 | 8.43 |
| bf16 | `[torch.Size([1, 8]), 128]` | 228.9 | 6.12 | 37.40 | 236.4 | 16.20 | 14.59 |

#### `moe_fused_gate`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 256]), torch.Size([256]), 8], {'scoring_func': 'sigmoid', 'num_fused_shared_experts': 1, 'renormalize': True, 'routed_scaling_factor': 1.0, 'apply_routed_scaling_factor_on_output': False, 'moe_softcapping': 0.0, 'num_expert_group': 8, 'topk_group': 4})` | 112.8 | 6.24 | 18.08 | 155.6 | 20.21 | 7.70 |
| bf16 | `([torch.Size([8, 256]), torch.Size([256]), 8], {'scoring_func': 'sigmoid', 'num_fused_shared_experts': 1, 'renormalize': True, 'routed_scaling_factor': 1.0, 'apply_routed_scaling_factor_on_output': False, 'moe_softcapping': 0.0, 'num_expert_group': 8, 'topk_group': 4})` | 121.1 | 6.76 | 17.92 | 167.3 | 20.41 | 8.20 |
| bf16 | `([torch.Size([64, 256]), torch.Size([256]), 8], {'scoring_func': 'sigmoid', 'num_fused_shared_experts': 1, 'renormalize': True, 'routed_scaling_factor': 1.0, 'apply_routed_scaling_factor_on_output': False, 'moe_softcapping': 0.0, 'num_expert_group': 8, 'topk_group': 4})` | 129.7 | 6.92 | 18.75 | 162.7 | 20.37 | 7.99 |
| bf16 | `([torch.Size([512, 256]), torch.Size([256]), 8], {'scoring_func': 'sigmoid', 'num_fused_shared_experts': 1, 'renormalize': True, 'routed_scaling_factor': 1.0, 'apply_routed_scaling_factor_on_output': False, 'moe_softcapping': 0.0, 'num_expert_group': 8, 'topk_group': 4})` | 149.8 | 7.12 | 21.04 | 161.2 | 20.40 | 7.90 |
| bf16 | `([torch.Size([4096, 256]), torch.Size([256]), 8], {'scoring_func': 'sigmoid', 'num_fused_shared_experts': 1, 'renormalize': True, 'routed_scaling_factor': 1.0, 'apply_routed_scaling_factor_on_output': False, 'moe_softcapping': 0.0, 'num_expert_group': 8, 'topk_group': 4})` | 300.7 | 11.00 | 27.33 | 285.7 | 20.08 | 14.22 |
| bf16 | `([torch.Size([1, 8]), torch.Size([8]), 2], {'scoring_func': 'sigmoid', 'num_fused_shared_experts': 0, 'renormalize': True, 'routed_scaling_factor': 1.0, 'apply_routed_scaling_factor_on_output': False, 'moe_softcapping': 0.0, 'num_expert_group': 1, 'topk_group': 1})` | 46.48 | 6.08 | 7.64 | 73.17 | 20.29 | 3.61 |
| bf16 | `([torch.Size([37, 256]), torch.Size([256]), 8], {'scoring_func': 'sigmoid', 'num_fused_shared_experts': 1, 'renormalize': True, 'routed_scaling_factor': 2.5, 'apply_routed_scaling_factor_on_output': False, 'moe_softcapping': 0.0, 'num_expert_group': 8, 'topk_group': 4})` | 125.8 | 6.88 | 18.28 | 169.0 | 20.34 | 8.31 |
| bf16 | `([torch.Size([83, 64]), torch.Size([64]), 6], {'scoring_func': 'sqrtsoftplus', 'num_fused_shared_experts': 0, 'renormalize': True, 'routed_scaling_factor': 1.0, 'apply_routed_scaling_factor_on_output': False, 'moe_softcapping': 0.0, 'num_expert_group': 1, 'topk_group': 1})` | 64.44 | 6.12 | 10.53 | 83.69 | 19.97 | 4.19 |
| bf16 | `([torch.Size([17, 32]), torch.Size([32]), 4], {'scoring_func': 'softmax', 'num_fused_shared_experts': 0, 'renormalize': False, 'routed_scaling_factor': 1.0, 'apply_routed_scaling_factor_on_output': False, 'moe_softcapping': 30.0, 'num_expert_group': 1, 'topk_group': 1})` | 48.40 | 6.12 | 7.91 | 65.73 | 19.92 | 3.30 |
| bf16 | `([torch.Size([9, 128]), torch.Size([128]), 6], {'scoring_func': 'sigmoid', 'num_fused_shared_experts': 0, 'renormalize': True, 'routed_scaling_factor': 1.7, 'apply_routed_scaling_factor_on_output': True, 'moe_softcapping': 0.0, 'num_expert_group': 1, 'topk_group': 1})` | 57.96 | 6.08 | 9.53 | 79.35 | 20.20 | 3.93 |

#### `moe_fused_mul_sum`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 8, 4096]), torch.Size([1, 8]), None, None], {'routed_scaling_factor': None, 'is_ep': False})` | 19.84 | 12.48 | 1.59 | 27.32 | 17.63 | 1.55 |
| bf16 | `([torch.Size([8, 8, 4096]), torch.Size([8, 8]), None, None], {'routed_scaling_factor': None, 'is_ep': False})` | 20.60 | 12.64 | 1.63 | 28.19 | 17.64 | 1.60 |
| bf16 | `([torch.Size([64, 8, 4096]), torch.Size([64, 8]), None, None], {'routed_scaling_factor': None, 'is_ep': False})` | 27.56 | 12.52 | 2.20 | 27.09 | 17.69 | 1.53 |
| bf16 | `([torch.Size([512, 8, 4096]), torch.Size([512, 8]), None, None], {'routed_scaling_factor': None, 'is_ep': False})` | 68.44 | 20.48 | 3.34 | 57.59 | 17.40 | 3.31 |
| bf16 | `([torch.Size([4096, 8, 4096]), torch.Size([4096, 8]), None, None], {'routed_scaling_factor': None, 'is_ep': False})` | 464.3 | 101.5 | 4.58 | 445.1 | 78.76 | 5.65 |
| bf16 | `([torch.Size([1, 2, 128]), torch.Size([1, 2]), None, None], {'routed_scaling_factor': None, 'is_ep': False})` | 18.68 | 8.92 | 2.09 | 27.17 | 17.51 | 1.55 |
| bf16 | `([torch.Size([37, 4, 256]), torch.Size([37, 4]), None, None], {'routed_scaling_factor': 2.5, 'is_ep': False})` | 20.60 | 9.84 | 2.09 | 27.03 | 17.58 | 1.54 |
| bf16 | `([torch.Size([83, 6, 512]), torch.Size([83, 6]), torch.Size([83, 6]), None], {'routed_scaling_factor': None, 'is_ep': True})` | 32.16 | 11.48 | 2.80 | 38.98 | 18.00 | 2.17 |
| bf16 | `([torch.Size([64, 4, 256]), torch.Size([64, 4]), torch.Size([64, 4]), torch.Size([16])], {'routed_scaling_factor': None, 'is_ep': False})` | 34.96 | 9.84 | 3.55 | 49.46 | 17.64 | 2.80 |

#### `moe_sum_reduce`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 8, 7168]), 2.5]` | 14.84 | 6.16 | 2.41 | 17.58 | 12.92 | 1.36 |
| bf16 | `[torch.Size([8, 8, 7168]), 2.5]` | 14.96 | 6.20 | 2.41 | 17.95 | 13.01 | 1.38 |
| bf16 | `[torch.Size([64, 8, 7168]), 2.5]` | 24.16 | 6.36 | 3.80 | 19.52 | 12.90 | 1.51 |
| bf16 | `[torch.Size([512, 8, 7168]), 2.5]` | 67.64 | 24.72 | 2.74 | 56.99 | 13.07 | 4.36 |
| bf16 | `[torch.Size([4096, 8, 7168]), 2.5]` | 536.1 | 137.0 | 3.91 | 508.8 | 105.4 | 4.83 |
| bf16 | `[torch.Size([7, 2, 128]), 2.5]` | 14.04 | 6.16 | 2.28 | 18.05 | 12.92 | 1.40 |
| bf16 | `[torch.Size([83, 4, 512]), 2.5]` | 14.68 | 6.20 | 2.37 | 17.27 | 12.98 | 1.33 |
| bf16 | `[torch.Size([3, 8, 2048]), 2.5]` | 14.80 | 6.16 | 2.40 | 17.19 | 12.93 | 1.33 |

#### `moe_topk_sum`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 4, 7168]), torch.Size([1, 7168])]` | 12.16 | 6.16 | 1.97 | 13.30 | 8.56 | 1.55 |
| bf16 | `[torch.Size([1, 8, 7168]), torch.Size([1, 7168])]` | 12.52 | 6.12 | 2.05 | 13.13 | 8.71 | 1.51 |
| bf16 | `[torch.Size([8, 4, 7168]), torch.Size([8, 7168])]` | 12.44 | 6.12 | 2.03 | 13.78 | 8.61 | 1.60 |
| bf16 | `[torch.Size([8, 8, 7168]), torch.Size([8, 7168])]` | 12.96 | 6.24 | 2.08 | 12.84 | 8.62 | 1.49 |
| bf16 | `[torch.Size([64, 4, 7168]), torch.Size([64, 7168])]` | 16.16 | 6.28 | 2.57 | 13.20 | 8.65 | 1.53 |
| bf16 | `[torch.Size([64, 8, 7168]), torch.Size([64, 7168])]` | 21.12 | 6.44 | 3.28 | 15.65 | 9.36 | 1.67 |
| bf16 | `[torch.Size([512, 4, 7168]), torch.Size([512, 7168])]` | 40.08 | 10.80 | 3.71 | 32.59 | 8.84 | 3.69 |
| bf16 | `[torch.Size([512, 8, 7168]), torch.Size([512, 7168])]` | 61.52 | 14.24 | 4.32 | 51.28 | 9.22 | 5.56 |
| bf16 | `[torch.Size([4096, 4, 7168]), torch.Size([4096, 7168])]` | 280.4 | 53.36 | 5.25 | 258.6 | 49.76 | 5.20 |
| bf16 | `[torch.Size([4096, 8, 7168]), torch.Size([4096, 7168])]` | 498.2 | 89.64 | 5.56 | 473.9 | 81.63 | 5.81 |

#### `mrope_fused`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 1024]), torch.Size([1, 256]), torch.Size([4096, 128]), torch.Size([3, 1]), [16, 24, 24], 128, 128]` | 177.4 | 6.12 | 28.99 | 193.9 | 16.79 | 11.55 |
| bf16 | `[torch.Size([128, 1024]), torch.Size([128, 256]), torch.Size([4096, 128]), torch.Size([3, 128]), [16, 24, 24], 128, 128]` | 172.9 | 6.20 | 27.88 | 198.1 | 16.58 | 11.95 |
| bf16 | `[torch.Size([2048, 1024]), torch.Size([2048, 256]), torch.Size([4096, 128]), torch.Size([3, 2048]), [16, 24, 24], 128, 128]` | 163.0 | 7.20 | 22.63 | 193.0 | 16.57 | 11.65 |
| bf16 | `[torch.Size([8192, 1024]), torch.Size([8192, 256]), torch.Size([4096, 128]), torch.Size([3, 8192]), [16, 24, 24], 128, 128]` | 211.6 | 16.16 | 13.09 | 194.2 | 16.77 | 11.58 |

#### `murmur_hash32`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| int32 | `{'seed': torch.Size([1]), 'positions': torch.Size([1]), 'col_indices': torch.Size([1024])}` | 425.7 | 6.20 | 68.66 | 461.1 | 11.15 | 41.35 |
| int32 | `{'seed': torch.Size([8]), 'positions': torch.Size([8]), 'col_indices': torch.Size([1024])}` | 380.5 | 6.08 | 62.58 | 463.4 | 11.23 | 41.28 |
| int32 | `{'seed': torch.Size([64]), 'positions': torch.Size([64]), 'col_indices': torch.Size([1024])}` | 439.8 | 6.24 | 70.48 | 459.6 | 11.49 | 39.98 |
| int32 | `{'seed': torch.Size([512]), 'positions': torch.Size([512]), 'col_indices': torch.Size([1024])}` | 372.4 | 6.28 | 59.31 | 455.2 | 11.48 | 39.65 |
| int32 | `{'seed': torch.Size([4096]), 'positions': torch.Size([4096]), 'col_indices': torch.Size([1024])}` | 892.1 | 8.96 | 99.56 | 1079.1 | 11.37 | 94.92 |
| int32 | `{'seed': torch.Size([1]), 'positions': torch.Size([1]), 'col_indices': torch.Size([8])}` | 424.4 | 6.20 | 68.45 | 429.3 | 11.02 | 38.97 |
| int32 | `{'seed': torch.Size([37]), 'positions': torch.Size([37]), 'col_indices': torch.Size([128])}` | 389.5 | 6.20 | 62.82 | 409.3 | 11.03 | 37.10 |
| int32 | `{'seed': torch.Size([64]), 'positions': torch.Size([64]), 'col_indices': torch.Size([4096])}` | 381.4 | 6.32 | 60.35 | 400.0 | 10.88 | 36.75 |

#### `mxfp8_block_scaled_matmul`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp8 | `{'a': torch.Size([128, 4096]), 'a_scale': torch.Size([128, 128]), 'b': torch.Size([4096, 4096]), 'b_scale': torch.Size([4096, 128]), 'output_dtype': torch.bfloat16}` | 162.0 | 76.88 | 2.11 | 137.2 | 70.17 | 1.96 |
| fp8 | `{'a': torch.Size([128, 4096]), 'a_scale': torch.Size([128, 128]), 'b': torch.Size([7168, 4096]), 'b_scale': torch.Size([7168, 128]), 'output_dtype': torch.bfloat16}` | 271.3 | 93.16 | 2.91 | 249.5 | 83.77 | 2.98 |
| fp8 | `{'a': torch.Size([1024, 4096]), 'a_scale': torch.Size([1024, 128]), 'b': torch.Size([4096, 4096]), 'b_scale': torch.Size([4096, 128]), 'output_dtype': torch.bfloat16}` | 383.5 | 106.7 | 3.59 | 369.3 | 94.97 | 3.89 |
| fp8 | `{'a': torch.Size([1024, 4096]), 'a_scale': torch.Size([1024, 128]), 'b': torch.Size([7168, 4096]), 'b_scale': torch.Size([7168, 128]), 'output_dtype': torch.bfloat16}` | 626.5 | 164.1 | 3.82 | 612.2 | 146.2 | 4.19 |
| fp8 | `{'a': torch.Size([4096, 4096]), 'a_scale': torch.Size([4096, 128]), 'b': torch.Size([4096, 4096]), 'b_scale': torch.Size([4096, 128]), 'output_dtype': torch.bfloat16}` | 1129.8 | 310.4 | 3.64 | 1118.0 | 276.4 | 4.05 |
| fp8 | `{'a': torch.Size([4096, 4096]), 'a_scale': torch.Size([4096, 128]), 'b': torch.Size([7168, 4096]), 'b_scale': torch.Size([7168, 128]), 'output_dtype': torch.bfloat16}` | 1890.9 | 510.2 | 3.71 | 1881.2 | 474.5 | 3.96 |
| fp8 | `{'a': torch.Size([64, 128]), 'a_scale': torch.Size([64, 4]), 'b': torch.Size([128, 128]), 'b_scale': torch.Size([128, 4]), 'output_dtype': torch.bfloat16}` | 53.22 | 10.56 | 5.04 | 72.05 | 23.62 | 3.05 |
| fp8 | `{'a': torch.Size([130, 256]), 'a_scale': torch.Size([130, 8]), 'b': torch.Size([384, 256]), 'b_scale': torch.Size([384, 8]), 'output_dtype': torch.bfloat16}` | 53.40 | 14.28 | 3.74 | 74.56 | 12.31 | 6.06 |

#### `normalize_and_patchify`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | `[torch.Size([1, 3, 448, 448]), torch.Size([3, 1, 1]), torch.Size([3, 1, 1]), 14, 448, 448]` | 12.92 | 6.36 | 2.03 | 10.98 | 95.70 | 0.11 |
| fp32 | `[torch.Size([4, 3, 448, 448]), torch.Size([3, 1, 1]), torch.Size([3, 1, 1]), 14, 448, 448]` | 22.76 | 8.64 | 2.63 | 18.47 | 15.03 | 1.23 |
| fp32 | `[torch.Size([16, 3, 448, 448]), torch.Size([3, 1, 1]), torch.Size([3, 1, 1]), 14, 448, 448]` | 47.08 | 19.08 | 2.47 | 40.27 | 14.98 | 2.69 |

#### `one_pass_rms_norm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 1536]), torch.Size([1536]), 1e-06]` | 26.76 | 6.20 | 4.32 | 38.80 | 11.33 | 3.42 |
| bf16 | `[torch.Size([1, 3072]), torch.Size([3072]), 1e-06]` | 27.00 | 6.20 | 4.35 | 37.63 | 11.28 | 3.34 |
| bf16 | `[torch.Size([64, 1536]), torch.Size([1536]), 1e-06]` | 30.40 | 6.20 | 4.90 | 37.97 | 11.26 | 3.37 |
| bf16 | `[torch.Size([64, 3072]), torch.Size([3072]), 1e-06]` | 31.60 | 6.24 | 5.06 | 37.26 | 11.33 | 3.29 |
| bf16 | `[torch.Size([1024, 1536]), torch.Size([1536]), 1e-06]` | 41.92 | 6.36 | 6.59 | 38.26 | 11.46 | 3.34 |
| bf16 | `[torch.Size([1024, 3072]), torch.Size([3072]), 1e-06]` | 52.32 | 6.64 | 7.88 | 44.56 | 11.41 | 3.91 |
| bf16 | `[torch.Size([16384, 1536]), torch.Size([1536]), 1e-06]` | 176.8 | 33.56 | 5.27 | 166.1 | 28.13 | 5.91 |
| bf16 | `[torch.Size([16384, 3072]), torch.Size([3072]), 1e-06]` | 382.7 | 40.40 | 9.47 | 360.3 | 36.54 | 9.86 |

#### `pack_qkv_destination_major`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([64, 32, 128]), torch.Size([64, 32, 128]), torch.Size([64, 32, 128]), 8, None]` | 10.72 | 6.24 | 1.72 | 9.74 | 12.82 | 0.76 |
| bf16 | `[torch.Size([1024, 32, 128]), torch.Size([1024, 32, 128]), torch.Size([1024, 32, 128]), 8, None]` | 43.56 | 23.04 | 1.89 | 34.26 | 14.17 | 2.42 |
| bf16 | `[torch.Size([4096, 32, 128]), torch.Size([4096, 32, 128]), torch.Size([4096, 32, 128]), 8, None]` | 137.4 | 37.60 | 3.66 | 120.9 | 33.58 | 3.60 |
| bf16 | `[torch.Size([16384, 32, 128]), torch.Size([16384, 32, 128]), torch.Size([16384, 32, 128]), 8, None]` | 463.3 | 134.2 | 3.45 | 453.9 | 128.9 | 3.52 |

#### `pack_topk_ids`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 8]), torch.Size([1, 8])]` | 13.76 | 6.16 | 2.23 | 20.67 | 10.19 | 2.03 |
| bf16 | `[torch.Size([8, 8]), torch.Size([8, 8])]` | 13.88 | 6.16 | 2.25 | 20.50 | 10.33 | 1.98 |
| bf16 | `[torch.Size([64, 8]), torch.Size([64, 8])]` | 14.52 | 6.16 | 2.36 | 20.71 | 10.87 | 1.91 |
| bf16 | `[torch.Size([512, 8]), torch.Size([512, 8])]` | 14.68 | 6.20 | 2.37 | 20.98 | 10.44 | 2.01 |
| bf16 | `[torch.Size([4096, 8]), torch.Size([4096, 8])]` | 15.16 | 6.20 | 2.45 | 20.53 | 10.42 | 1.97 |
| bf16 | `[torch.Size([16384, 8]), torch.Size([16384, 8])]` | 15.44 | 6.20 | 2.49 | 20.48 | 10.22 | 2.00 |

#### `pad_draft_extend_query`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([6, 16, 128]), torch.Size([1, 8, 16, 128]), torch.Size([1]), torch.Size([2])]` | 36.12 | 6.24 | 5.79 | 33.64 | 13.88 | 2.42 |
| bf16 | `[torch.Size([21, 16, 128]), torch.Size([8, 8, 16, 128]), torch.Size([8]), torch.Size([9])]` | 236.2 | 6.24 | 37.85 | 237.1 | 12.83 | 18.48 |
| bf16 | `[torch.Size([257, 16, 128]), torch.Size([64, 8, 16, 128]), torch.Size([64]), torch.Size([65])]` | 1905.4 | 6.28 | 303.40 | 1851.0 | 13.22 | 140.01 |
| bf16 | `[torch.Size([1106, 16, 128]), torch.Size([256, 8, 16, 128]), torch.Size([256]), torch.Size([257])]` | 7681.5 | 7.00 | 1097.36 | 7327.3 | 12.79 | 572.85 |
| bf16 | `[torch.Size([4581, 16, 128]), torch.Size([1024, 8, 16, 128]), torch.Size([1024]), torch.Size([1025])]` | 30532 | 14.92 | 2046.37 | 29437 | 13.32 | 2210.68 |

#### `per_group_transpose`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([128, 128]), torch.Size([9])]` | 270.9 | 6.24 | 43.42 | 286.6 | 10.98 | 26.11 |
| bf16 | `[torch.Size([1024, 128]), torch.Size([9])]` | 267.5 | 6.24 | 42.87 | 289.0 | 10.92 | 26.48 |
| bf16 | `[torch.Size([8192, 128]), torch.Size([9])]` | 266.1 | 18.16 | 14.66 | 287.3 | 10.97 | 26.20 |
| bf16 | `[torch.Size([128, 512]), torch.Size([9])]` | 266.8 | 6.24 | 42.75 | 283.6 | 10.89 | 26.03 |
| bf16 | `[torch.Size([1024, 512]), torch.Size([9])]` | 266.3 | 6.80 | 39.16 | 304.8 | 14.43 | 21.12 |
| bf16 | `[torch.Size([8192, 512]), torch.Size([9])]` | 278.5 | 23.52 | 11.84 | 288.2 | 10.90 | 26.44 |
| bf16 | `[torch.Size([128, 4096]), torch.Size([9])]` | 268.3 | 6.28 | 42.73 | 279.2 | 10.73 | 26.02 |
| bf16 | `[torch.Size([1024, 4096]), torch.Size([9])]` | 267.1 | 8.28 | 32.25 | 264.3 | 10.54 | 25.06 |
| bf16 | `[torch.Size([8192, 4096]), torch.Size([9])]` | 428.7 | 49.20 | 8.71 | 398.9 | 21.65 | 18.42 |

#### `per_tensor_absmax_fp8`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'input': torch.Size([1, 2048]), 'output_s': torch.Size([1])}` | 15.00 | 6.16 | 2.44 | 18.56 | 6.50 | 2.85 |
| bf16 | `{'input': torch.Size([1, 4096]), 'output_s': torch.Size([1])}` | 15.16 | 6.16 | 2.46 | 18.66 | 6.49 | 2.88 |
| bf16 | `{'input': torch.Size([1, 8192]), 'output_s': torch.Size([1])}` | 15.92 | 6.00 | 2.65 | 18.97 | 7.00 | 2.71 |
| bf16 | `{'input': torch.Size([8, 2048]), 'output_s': torch.Size([1])}` | 17.04 | 6.04 | 2.82 | 17.99 | 6.68 | 2.69 |
| bf16 | `{'input': torch.Size([8, 4096]), 'output_s': torch.Size([1])}` | 19.40 | 6.04 | 3.21 | 18.13 | 6.71 | 2.70 |
| bf16 | `{'input': torch.Size([8, 8192]), 'output_s': torch.Size([1])}` | 24.08 | 6.04 | 3.99 | 18.79 | 6.76 | 2.78 |
| bf16 | `{'input': torch.Size([64, 2048]), 'output_s': torch.Size([1])}` | 21.56 | 6.00 | 3.59 | 21.73 | 6.81 | 3.19 |
| bf16 | `{'input': torch.Size([64, 4096]), 'output_s': torch.Size([1])}` | 21.68 | 6.00 | 3.61 | 22.07 | 7.04 | 3.13 |
| bf16 | `{'input': torch.Size([64, 8192]), 'output_s': torch.Size([1])}` | 22.08 | 6.88 | 3.21 | 22.36 | 6.97 | 3.21 |
| bf16 | `{'input': torch.Size([512, 2048]), 'output_s': torch.Size([1])}` | 24.16 | 9.84 | 2.46 | 22.11 | 7.08 | 3.12 |
| bf16 | `{'input': torch.Size([512, 4096]), 'output_s': torch.Size([1])}` | 29.92 | 15.92 | 1.88 | 25.21 | 12.87 | 1.96 |
| bf16 | `{'input': torch.Size([512, 8192]), 'output_s': torch.Size([1])}` | 37.56 | 16.44 | 2.28 | 28.92 | 12.99 | 2.23 |
| bf16 | `{'input': torch.Size([4096, 2048]), 'output_s': torch.Size([1])}` | 44.80 | 28.92 | 1.55 | 37.53 | 25.77 | 1.46 |
| bf16 | `{'input': torch.Size([4096, 4096]), 'output_s': torch.Size([1])}` | 67.24 | 52.68 | 1.28 | 58.42 | 49.30 | 1.19 |
| bf16 | `{'input': torch.Size([4096, 8192]), 'output_s': torch.Size([1])}` | 116.6 | 99.32 | 1.17 | 103.2 | 96.25 | 1.07 |
| bf16 | `{'input': torch.Size([1, 1024]), 'output_s': torch.Size([1])}` | 14.00 | 6.12 | 2.29 | 18.42 | 6.48 | 2.84 |
| bf16 | `{'input': torch.Size([37, 4096]), 'output_s': torch.Size([1])}` | 21.44 | 6.00 | 3.57 | 22.89 | 6.92 | 3.31 |

#### `per_tensor_quant_fp8`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'input': torch.Size([1, 2048]), 'output_q': torch.Size([1, 2048]), 'output_s': torch.Size([1]), 'is_static': False}` | 24.60 | 6.20 | 3.97 | 37.43 | 11.96 | 3.13 |
| bf16 | `{'input': torch.Size([1, 4096]), 'output_q': torch.Size([1, 4096]), 'output_s': torch.Size([1]), 'is_static': False}` | 24.36 | 6.20 | 3.93 | 40.45 | 11.96 | 3.38 |
| bf16 | `{'input': torch.Size([1, 8192]), 'output_q': torch.Size([1, 8192]), 'output_s': torch.Size([1]), 'is_static': False}` | 25.40 | 6.20 | 4.10 | 36.92 | 12.69 | 2.91 |
| bf16 | `{'input': torch.Size([8, 2048]), 'output_q': torch.Size([8, 2048]), 'output_s': torch.Size([1]), 'is_static': False}` | 26.52 | 6.20 | 4.28 | 37.27 | 12.74 | 2.93 |
| bf16 | `{'input': torch.Size([8, 4096]), 'output_q': torch.Size([8, 4096]), 'output_s': torch.Size([1]), 'is_static': False}` | 28.92 | 6.24 | 4.63 | 36.64 | 12.70 | 2.88 |
| bf16 | `{'input': torch.Size([8, 8192]), 'output_q': torch.Size([8, 8192]), 'output_s': torch.Size([1]), 'is_static': False}` | 34.08 | 7.44 | 4.58 | 36.03 | 12.66 | 2.85 |
| bf16 | `{'input': torch.Size([64, 2048]), 'output_q': torch.Size([64, 2048]), 'output_s': torch.Size([1]), 'is_static': False}` | 31.80 | 8.96 | 3.55 | 39.85 | 23.48 | 1.70 |
| bf16 | `{'input': torch.Size([64, 4096]), 'output_q': torch.Size([64, 4096]), 'output_s': torch.Size([1]), 'is_static': False}` | 32.28 | 8.92 | 3.62 | 38.94 | 23.78 | 1.64 |
| bf16 | `{'input': torch.Size([64, 8192]), 'output_q': torch.Size([64, 8192]), 'output_s': torch.Size([1]), 'is_static': False}` | 35.16 | 8.96 | 3.92 | 43.27 | 23.90 | 1.81 |
| bf16 | `{'input': torch.Size([512, 2048]), 'output_q': torch.Size([512, 2048]), 'output_s': torch.Size([1]), 'is_static': False}` | 38.96 | 9.60 | 4.06 | 39.00 | 23.50 | 1.66 |
| bf16 | `{'input': torch.Size([512, 4096]), 'output_q': torch.Size([512, 4096]), 'output_s': torch.Size([1]), 'is_static': False}` | 50.68 | 10.64 | 4.76 | 45.19 | 23.74 | 1.90 |
| bf16 | `{'input': torch.Size([512, 8192]), 'output_q': torch.Size([512, 8192]), 'output_s': torch.Size([1]), 'is_static': False}` | 64.12 | 12.60 | 5.09 | 59.95 | 23.77 | 2.52 |
| bf16 | `{'input': torch.Size([4096, 2048]), 'output_q': torch.Size([4096, 2048]), 'output_s': torch.Size([1]), 'is_static': False}` | 85.12 | 17.44 | 4.88 | 80.62 | 29.37 | 2.74 |
| bf16 | `{'input': torch.Size([4096, 4096]), 'output_q': torch.Size([4096, 4096]), 'output_s': torch.Size([1]), 'is_static': False}` | 134.6 | 24.92 | 5.40 | 129.5 | 29.36 | 4.41 |
| bf16 | `{'input': torch.Size([4096, 8192]), 'output_q': torch.Size([4096, 8192]), 'output_s': torch.Size([1]), 'is_static': False}` | 258.0 | 41.88 | 6.16 | 237.2 | 35.39 | 6.70 |
| bf16 | `{'input': torch.Size([1, 1024]), 'output_q': torch.Size([1, 1024]), 'output_s': torch.Size([1]), 'is_static': False}` | 23.24 | 6.20 | 3.75 | 32.78 | 11.71 | 2.80 |
| bf16 | `{'input': torch.Size([37, 4096]), 'output_q': torch.Size([37, 4096]), 'output_s': torch.Size([1]), 'is_static': False}` | 31.68 | 9.04 | 3.50 | 35.44 | 23.27 | 1.52 |

#### `per_tensor_quant_mla_fp8`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'x': torch.Size([1, 1, 512]), 'eps': 1e-12}` | 24.24 | 6.16 | 3.94 | 35.73 | 91.95 | 0.39 |
| bf16 | `{'x': torch.Size([1, 32, 512]), 'eps': 1e-12}` | 28.52 | 6.16 | 4.63 | 34.88 | 9.22 | 3.78 |
| bf16 | `{'x': torch.Size([1, 512, 512]), 'eps': 1e-12}` | 34.60 | 8.72 | 3.97 | 37.67 | 16.10 | 2.34 |
| bf16 | `{'x': torch.Size([1, 4096, 512]), 'eps': 1e-12}` | 51.56 | 11.76 | 4.38 | 46.03 | 21.49 | 2.14 |
| bf16 | `{'x': torch.Size([16, 1, 512]), 'eps': 1e-12}` | 27.40 | 6.20 | 4.42 | 34.81 | 9.17 | 3.80 |
| bf16 | `{'x': torch.Size([16, 32, 512]), 'eps': 1e-12}` | 34.40 | 8.72 | 3.94 | 37.81 | 16.12 | 2.35 |
| bf16 | `{'x': torch.Size([16, 512, 512]), 'eps': 1e-12}` | 61.44 | 13.44 | 4.57 | 56.47 | 21.54 | 2.62 |
| bf16 | `{'x': torch.Size([16, 4096, 512]), 'eps': 1e-12}` | 233.0 | 36.88 | 6.32 | 219.8 | 33.02 | 6.66 |
| bf16 | `{'x': torch.Size([128, 1, 512]), 'eps': 1e-12}` | 35.52 | 8.56 | 4.15 | 38.82 | 16.64 | 2.33 |
| bf16 | `{'x': torch.Size([128, 32, 512]), 'eps': 1e-12}` | 51.08 | 11.80 | 4.33 | 43.47 | 22.50 | 1.93 |
| bf16 | `{'x': torch.Size([128, 512, 512]), 'eps': 1e-12}` | 233.9 | 36.72 | 6.37 | 219.7 | 33.15 | 6.63 |
| bf16 | `{'x': torch.Size([128, 4096, 512]), 'eps': 1e-12}` | 1963.6 | 298.5 | 6.58 | 1941.9 | 256.1 | 7.58 |
| bf16 | `{'x': torch.Size([1, 7, 512]), 'eps': 1e-12}` | 28.32 | 6.12 | 4.63 | 40.92 | 9.44 | 4.33 |
| bf16 | `{'x': torch.Size([8, 83, 512]), 'eps': 1e-12}` | 34.06 | 9.00 | 3.78 | 42.39 | 16.62 | 2.55 |
| bf16 | `{'x': torch.Size([2, 3, 512]), 'eps': 1e-12}` | 27.08 | 6.16 | 4.40 | 40.85 | 9.44 | 4.33 |

#### `per_token_group_quant_8bit_v2`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'input': torch.Size([1, 2048]), 'output_q': torch.Size([1, 2048]), 'output_s': torch.Size([1, 16]), 'group_size': 128, 'eps': 1e-10, 'min_8bit': -448.0, 'max_8bit': 448.0}` | 24.04 | 6.20 | 3.88 | 38.09 | 6.68 | 5.70 |
| bf16 | `{'input': torch.Size([1, 4096]), 'output_q': torch.Size([1, 4096]), 'output_s': torch.Size([1, 32]), 'group_size': 128, 'eps': 1e-10, 'min_8bit': -448.0, 'max_8bit': 448.0}` | 23.60 | 6.20 | 3.81 | 38.80 | 6.73 | 5.77 |
| bf16 | `{'input': torch.Size([1, 7168]), 'output_q': torch.Size([1, 7168]), 'output_s': torch.Size([1, 56]), 'group_size': 128, 'eps': 1e-10, 'min_8bit': -448.0, 'max_8bit': 448.0}` | 23.52 | 6.20 | 3.79 | 203.6 | 43.60 | 4.67 |
| bf16 | `{'input': torch.Size([8, 2048]), 'output_q': torch.Size([8, 2048]), 'output_s': torch.Size([8, 16]), 'group_size': 128, 'eps': 1e-10, 'min_8bit': -448.0, 'max_8bit': 448.0}` | 23.44 | 6.20 | 3.78 | 37.25 | 6.70 | 5.56 |
| bf16 | `{'input': torch.Size([8, 4096]), 'output_q': torch.Size([8, 4096]), 'output_s': torch.Size([8, 32]), 'group_size': 128, 'eps': 1e-10, 'min_8bit': -448.0, 'max_8bit': 448.0}` | 24.12 | 6.20 | 3.89 | 39.68 | 6.81 | 5.83 |
| bf16 | `{'input': torch.Size([8, 7168]), 'output_q': torch.Size([8, 7168]), 'output_s': torch.Size([8, 56]), 'group_size': 128, 'eps': 1e-10, 'min_8bit': -448.0, 'max_8bit': 448.0}` | 24.28 | 6.24 | 3.89 | 38.75 | 6.79 | 5.71 |
| bf16 | `{'input': torch.Size([64, 2048]), 'output_q': torch.Size([64, 2048]), 'output_s': torch.Size([64, 16]), 'group_size': 128, 'eps': 1e-10, 'min_8bit': -448.0, 'max_8bit': 448.0}` | 24.48 | 6.24 | 3.92 | 37.62 | 6.84 | 5.50 |
| bf16 | `{'input': torch.Size([64, 4096]), 'output_q': torch.Size([64, 4096]), 'output_s': torch.Size([64, 32]), 'group_size': 128, 'eps': 1e-10, 'min_8bit': -448.0, 'max_8bit': 448.0}` | 25.12 | 6.24 | 4.03 | 37.63 | 6.85 | 5.49 |
| bf16 | `{'input': torch.Size([64, 7168]), 'output_q': torch.Size([64, 7168]), 'output_s': torch.Size([64, 56]), 'group_size': 128, 'eps': 1e-10, 'min_8bit': -448.0, 'max_8bit': 448.0}` | 26.56 | 6.24 | 4.26 | 37.62 | 6.85 | 5.49 |
| bf16 | `{'input': torch.Size([512, 2048]), 'output_q': torch.Size([512, 2048]), 'output_s': torch.Size([512, 16]), 'group_size': 128, 'eps': 1e-10, 'min_8bit': -448.0, 'max_8bit': 448.0}` | 31.52 | 6.32 | 4.99 | 37.73 | 6.93 | 5.45 |
| bf16 | `{'input': torch.Size([512, 4096]), 'output_q': torch.Size([512, 4096]), 'output_s': torch.Size([512, 32]), 'group_size': 128, 'eps': 1e-10, 'min_8bit': -448.0, 'max_8bit': 448.0}` | 40.32 | 6.32 | 6.38 | 37.37 | 6.79 | 5.50 |
| bf16 | `{'input': torch.Size([512, 7168]), 'output_q': torch.Size([512, 7168]), 'output_s': torch.Size([512, 56]), 'group_size': 128, 'eps': 1e-10, 'min_8bit': -448.0, 'max_8bit': 448.0}` | 47.04 | 7.36 | 6.39 | 41.41 | 6.77 | 6.12 |
| bf16 | `{'input': torch.Size([4096, 2048]), 'output_q': torch.Size([4096, 2048]), 'output_s': torch.Size([4096, 16]), 'group_size': 128, 'eps': 1e-10, 'min_8bit': -448.0, 'max_8bit': 448.0}` | 75.84 | 11.76 | 6.45 | 68.13 | 7.40 | 9.21 |
| bf16 | `{'input': torch.Size([4096, 4096]), 'output_q': torch.Size([4096, 4096]), 'output_s': torch.Size([4096, 32]), 'group_size': 128, 'eps': 1e-10, 'min_8bit': -448.0, 'max_8bit': 448.0}` | 127.4 | 19.40 | 6.56 | 116.5 | 14.80 | 7.87 |
| bf16 | `{'input': torch.Size([4096, 7168]), 'output_q': torch.Size([4096, 7168]), 'output_s': torch.Size([4096, 56]), 'group_size': 128, 'eps': 1e-10, 'min_8bit': -448.0, 'max_8bit': 448.0}` | 211.3 | 29.28 | 7.22 | 197.6 | 24.57 | 8.04 |
| bf16 | `{'input': torch.Size([1, 512]), 'output_q': torch.Size([1, 512]), 'output_s': torch.Size([1, 4]), 'group_size': 128, 'eps': 1e-10, 'min_8bit': -448.0, 'max_8bit': 448.0}` | 22.64 | 6.24 | 3.63 | 37.39 | 6.80 | 5.50 |
| bf16 | `{'input': torch.Size([37, 2048]), 'output_q': torch.Size([37, 2048]), 'output_s': torch.Size([37, 16]), 'group_size': 128, 'eps': 1e-10, 'min_8bit': -448.0, 'max_8bit': 448.0}` | 24.40 | 6.20 | 3.94 | 37.23 | 6.73 | 5.53 |

#### `per_token_group_quant_fp8`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 2048]), 128]` | 23.20 | 6.20 | 3.74 | 39.25 | 9.18 | 4.28 |
| bf16 | `[torch.Size([1, 4096]), 128]` | 22.80 | 6.08 | 3.75 | 39.69 | 9.21 | 4.31 |
| bf16 | `[torch.Size([1, 8192]), 128]` | 23.72 | 6.24 | 3.80 | 38.43 | 9.08 | 4.23 |
| bf16 | `[torch.Size([8, 2048]), 128]` | 24.16 | 6.24 | 3.87 | 39.29 | 9.08 | 4.33 |
| bf16 | `[torch.Size([8, 4096]), 128]` | 24.24 | 6.24 | 3.88 | 38.52 | 9.15 | 4.21 |
| bf16 | `[torch.Size([8, 8192]), 128]` | 24.48 | 6.24 | 3.92 | 37.96 | 9.11 | 4.17 |
| bf16 | `[torch.Size([64, 2048]), 128]` | 24.68 | 6.24 | 3.96 | 39.77 | 9.15 | 4.35 |
| bf16 | `[torch.Size([64, 4096]), 128]` | 25.08 | 6.24 | 4.02 | 38.99 | 9.12 | 4.27 |
| bf16 | `[torch.Size([64, 8192]), 128]` | 26.80 | 6.28 | 4.27 | 37.26 | 9.17 | 4.06 |
| bf16 | `[torch.Size([512, 2048]), 128]` | 31.44 | 6.28 | 5.01 | 39.16 | 9.21 | 4.25 |
| bf16 | `[torch.Size([512, 4096]), 128]` | 40.08 | 6.40 | 6.26 | 41.88 | 9.24 | 4.53 |
| bf16 | `[torch.Size([512, 8192]), 128]` | 48.56 | 7.36 | 6.60 | 43.18 | 9.36 | 4.61 |
| bf16 | `[torch.Size([4096, 2048]), 128]` | 75.64 | 10.84 | 6.98 | 67.78 | 9.50 | 7.14 |
| bf16 | `[torch.Size([4096, 4096]), 128]` | 127.3 | 15.44 | 8.25 | 117.1 | 9.76 | 11.99 |
| bf16 | `[torch.Size([4096, 8192]), 128]` | 241.5 | 30.92 | 7.81 | 228.4 | 16.25 | 14.05 |
| bf16 | `[torch.Size([7, 128]), 128]` | 23.08 | 6.04 | 3.82 | 37.46 | 10.11 | 3.70 |
| bf16 | `[torch.Size([83, 512]), 128]` | 24.32 | 6.20 | 3.92 | 38.95 | 9.21 | 4.23 |
| bf16 | `[torch.Size([3, 256]), 64]` | 22.28 | 6.04 | 3.69 | 38.81 | 9.32 | 4.17 |

#### `per_token_group_quant_fp8_moe_mn_major`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'A': torch.Size([2048, 2048]), 'expert_offsets': torch.Size([9]), 'problem_sizes': torch.Size([8, 3]), 'group_size': 128}` | 218.1 | 8.24 | 26.46 | 252.8 | 16.92 | 14.94 |
| bf16 | `{'A': torch.Size([2048, 4096]), 'expert_offsets': torch.Size([9]), 'problem_sizes': torch.Size([8, 3]), 'group_size': 128}` | 253.2 | 11.32 | 22.37 | 263.8 | 17.12 | 15.41 |
| bf16 | `{'A': torch.Size([2048, 7168]), 'expert_offsets': torch.Size([9]), 'problem_sizes': torch.Size([8, 3]), 'group_size': 128}` | 317.8 | 15.76 | 20.17 | 301.4 | 16.92 | 17.82 |
| bf16 | `{'A': torch.Size([4096, 2048]), 'expert_offsets': torch.Size([33]), 'problem_sizes': torch.Size([32, 3]), 'group_size': 128}` | 257.3 | 11.48 | 22.41 | 245.6 | 16.71 | 14.70 |
| bf16 | `{'A': torch.Size([4096, 4096]), 'expert_offsets': torch.Size([33]), 'problem_sizes': torch.Size([32, 3]), 'group_size': 128}` | 334.9 | 17.00 | 19.70 | 320.5 | 16.59 | 19.32 |
| bf16 | `{'A': torch.Size([4096, 7168]), 'expert_offsets': torch.Size([33]), 'problem_sizes': torch.Size([32, 3]), 'group_size': 128}` | 446.4 | 25.72 | 17.36 | 432.4 | 22.71 | 19.04 |
| bf16 | `{'A': torch.Size([128, 512]), 'expert_offsets': torch.Size([2]), 'problem_sizes': torch.Size([1, 3]), 'group_size': 128}` | 208.7 | 6.24 | 33.44 | 224.4 | 16.82 | 13.34 |
| bf16 | `{'A': torch.Size([1024, 1024]), 'expert_offsets': torch.Size([5]), 'problem_sizes': torch.Size([4, 3]), 'group_size': 128}` | 207.2 | 6.32 | 32.78 | 221.4 | 16.66 | 13.29 |

#### `per_token_group_quant_int8`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 2048]), 128, torch.int8]` | 25.36 | 6.12 | 4.14 | 35.83 | 15.12 | 2.37 |
| bf16 | `[torch.Size([1, 4096]), 128, torch.int8]` | 25.64 | 6.20 | 4.14 | 35.50 | 15.10 | 2.35 |
| bf16 | `[torch.Size([1, 8192]), 128, torch.int8]` | 25.20 | 6.20 | 4.06 | 35.75 | 15.27 | 2.34 |
| bf16 | `[torch.Size([8, 2048]), 128, torch.int8]` | 24.96 | 6.12 | 4.08 | 36.19 | 15.13 | 2.39 |
| bf16 | `[torch.Size([8, 4096]), 128, torch.int8]` | 25.16 | 6.08 | 4.14 | 36.14 | 15.17 | 2.38 |
| bf16 | `[torch.Size([8, 8192]), 128, torch.int8]` | 25.96 | 6.08 | 4.27 | 36.44 | 15.11 | 2.41 |
| bf16 | `[torch.Size([64, 2048]), 128, torch.int8]` | 26.40 | 6.12 | 4.31 | 36.23 | 15.21 | 2.38 |
| bf16 | `[torch.Size([64, 4096]), 128, torch.int8]` | 27.44 | 6.12 | 4.48 | 36.16 | 15.19 | 2.38 |
| bf16 | `[torch.Size([64, 8192]), 128, torch.int8]` | 29.24 | 6.24 | 4.69 | 36.04 | 15.15 | 2.38 |
| bf16 | `[torch.Size([512, 2048]), 128, torch.int8]` | 31.80 | 6.32 | 5.03 | 35.60 | 15.11 | 2.36 |
| bf16 | `[torch.Size([512, 4096]), 128, torch.int8]` | 40.44 | 6.32 | 6.40 | 35.55 | 15.15 | 2.35 |
| bf16 | `[torch.Size([512, 8192]), 128, torch.int8]` | 53.84 | 7.36 | 7.32 | 44.91 | 15.22 | 2.95 |
| bf16 | `[torch.Size([4096, 2048]), 128, torch.int8]` | 77.72 | 10.64 | 7.30 | 70.45 | 15.27 | 4.61 |
| bf16 | `[torch.Size([4096, 4096]), 128, torch.int8]` | 133.0 | 19.96 | 6.67 | 120.3 | 15.36 | 7.83 |
| bf16 | `[torch.Size([4096, 8192]), 128, torch.int8]` | 252.8 | 36.20 | 6.98 | 241.5 | 19.83 | 12.18 |
| bf16 | `[torch.Size([7, 128]), 128, torch.int8]` | 24.76 | 6.16 | 4.02 | 39.92 | 14.80 | 2.70 |
| bf16 | `[torch.Size([83, 512]), 128, torch.int8]` | 26.44 | 6.20 | 4.26 | 38.57 | 15.06 | 2.56 |
| bf16 | `[torch.Size([256, 4096]), 128, torch.int8]` | 31.88 | 6.28 | 5.08 | 38.40 | 15.30 | 2.51 |
| bf16 | `[torch.Size([3, 256]), 64, torch.int8]` | 24.72 | 6.16 | 4.01 | 38.83 | 14.95 | 2.60 |

#### `per_token_group_quant_mla_masked_fp8`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'x': torch.Size([1, 16, 512]), 'group_size': 128, 'eps': 1e-12}` | 31.96 | 6.12 | 5.22 | 62.66 | 15.38 | 4.07 |
| bf16 | `{'x': torch.Size([1, 128, 512]), 'group_size': 128, 'eps': 1e-12}` | 31.88 | 6.24 | 5.11 | 62.22 | 15.58 | 3.99 |
| bf16 | `{'x': torch.Size([1, 1024, 512]), 'group_size': 128, 'eps': 1e-12}` | 38.02 | 6.28 | 6.05 | 61.94 | 15.72 | 3.94 |
| bf16 | `{'x': torch.Size([8, 16, 512]), 'group_size': 128, 'eps': 1e-12}` | 34.56 | 6.24 | 5.54 | 63.44 | 15.73 | 4.03 |
| bf16 | `{'x': torch.Size([8, 128, 512]), 'group_size': 128, 'eps': 1e-12}` | 37.68 | 6.28 | 6.00 | 63.05 | 15.63 | 4.03 |
| bf16 | `{'x': torch.Size([8, 1024, 512]), 'group_size': 128, 'eps': 1e-12}` | 58.68 | 7.60 | 7.72 | 60.38 | 15.80 | 3.82 |
| bf16 | `{'x': torch.Size([32, 16, 512]), 'group_size': 128, 'eps': 1e-12}` | 39.20 | 6.28 | 6.24 | 62.17 | 15.65 | 3.97 |
| bf16 | `{'x': torch.Size([32, 128, 512]), 'group_size': 128, 'eps': 1e-12}` | 52.72 | 6.40 | 8.24 | 63.27 | 15.76 | 4.02 |
| bf16 | `{'x': torch.Size([32, 1024, 512]), 'group_size': 128, 'eps': 1e-12}` | 145.3 | 14.52 | 10.01 | 135.3 | 15.69 | 8.63 |
| bf16 | `{'x': torch.Size([1, 7, 512]), 'group_size': 128, 'eps': 1e-12}` | 38.04 | 6.20 | 6.14 | 61.87 | 15.66 | 3.95 |
| bf16 | `{'x': torch.Size([4, 300, 512]), 'group_size': 128, 'eps': 1e-12}` | 37.68 | 6.32 | 5.96 | 63.05 | 15.61 | 4.04 |
| bf16 | `{'x': torch.Size([8, 2048, 512]), 'group_size': 128, 'eps': 1e-12}` | 87.72 | 10.16 | 8.63 | 80.57 | 15.67 | 5.14 |

#### `per_token_quant_int8`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 2048])]` | 27.42 | 6.20 | 4.42 | 40.96 | 22.29 | 1.84 |
| bf16 | `[torch.Size([1, 4096])]` | 26.96 | 6.12 | 4.41 | 74.33 | 11.82 | 6.29 |
| bf16 | `[torch.Size([1, 8192])]` | 29.16 | 6.20 | 4.70 | 39.30 | 11.84 | 3.32 |
| bf16 | `[torch.Size([8, 2048])]` | 31.48 | 6.16 | 5.11 | 38.79 | 11.82 | 3.28 |
| bf16 | `[torch.Size([8, 4096])]` | 36.96 | 6.24 | 5.92 | 39.38 | 11.92 | 3.30 |
| bf16 | `[torch.Size([8, 8192])]` | 29.72 | 6.28 | 4.73 | 40.48 | 11.95 | 3.39 |
| bf16 | `[torch.Size([64, 2048])]` | 31.40 | 6.40 | 4.91 | 41.12 | 12.26 | 3.35 |
| bf16 | `[torch.Size([64, 4096])]` | 37.44 | 6.44 | 5.81 | 40.97 | 12.10 | 3.39 |
| bf16 | `[torch.Size([64, 8192])]` | 30.84 | 8.40 | 3.67 | 39.94 | 11.92 | 3.35 |
| bf16 | `[torch.Size([512, 2048])]` | 36.20 | 7.12 | 5.08 | 40.50 | 11.99 | 3.38 |
| bf16 | `[torch.Size([512, 4096])]` | 47.72 | 7.48 | 6.38 | 42.62 | 12.08 | 3.53 |
| bf16 | `[torch.Size([512, 8192])]` | 50.80 | 9.60 | 5.29 | 42.29 | 12.08 | 3.50 |
| bf16 | `[torch.Size([4096, 2048])]` | 67.24 | 12.60 | 5.34 | 60.36 | 11.99 | 5.03 |
| bf16 | `[torch.Size([4096, 4096])]` | 109.9 | 16.56 | 6.64 | 99.12 | 13.79 | 7.19 |
| bf16 | `[torch.Size([4096, 8192])]` | 217.1 | 23.80 | 9.12 | 196.6 | 20.75 | 9.48 |
| bf16 | `[torch.Size([7, 128])]` | 25.44 | 6.20 | 4.10 | 42.63 | 12.28 | 3.47 |
| bf16 | `[torch.Size([83, 512])]` | 27.36 | 7.48 | 3.66 | 41.77 | 12.20 | 3.42 |
| bf16 | `[torch.Size([256, 4096])]` | 41.08 | 6.76 | 6.08 | 42.46 | 12.30 | 3.45 |
| bf16 | `[torch.Size([3, 4736])]` | 29.20 | 6.24 | 4.68 | 43.79 | 12.30 | 3.56 |

#### `per_token_quant_int8_sum`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'x': torch.Size([1, 2048]), 'scale_dtype': torch.float32, 'cal_sum': True}` | 46.76 | 6.08 | 7.69 | 71.52 | 11.16 | 6.41 |
| bf16 | `{'x': torch.Size([1, 4096]), 'scale_dtype': torch.float32, 'cal_sum': True}` | 43.28 | 6.20 | 6.98 | 71.67 | 11.21 | 6.40 |
| bf16 | `{'x': torch.Size([1, 8192]), 'scale_dtype': torch.float32, 'cal_sum': True}` | 43.80 | 6.20 | 7.06 | 74.06 | 11.37 | 6.51 |
| bf16 | `{'x': torch.Size([8, 2048]), 'scale_dtype': torch.float32, 'cal_sum': True}` | 44.98 | 6.08 | 7.40 | 72.19 | 11.25 | 6.42 |
| bf16 | `{'x': torch.Size([8, 4096]), 'scale_dtype': torch.float32, 'cal_sum': True}` | 47.96 | 6.08 | 7.89 | 71.89 | 11.43 | 6.29 |
| bf16 | `{'x': torch.Size([8, 8192]), 'scale_dtype': torch.float32, 'cal_sum': True}` | 44.20 | 6.12 | 7.22 | 73.39 | 11.38 | 6.45 |
| bf16 | `{'x': torch.Size([64, 2048]), 'scale_dtype': torch.float32, 'cal_sum': True}` | 46.56 | 6.12 | 7.61 | 73.15 | 11.58 | 6.31 |
| bf16 | `{'x': torch.Size([64, 4096]), 'scale_dtype': torch.float32, 'cal_sum': True}` | 50.88 | 6.16 | 8.26 | 74.01 | 11.49 | 6.44 |
| bf16 | `{'x': torch.Size([64, 8192]), 'scale_dtype': torch.float32, 'cal_sum': True}` | 50.50 | 6.12 | 8.25 | 71.53 | 11.43 | 6.26 |
| bf16 | `{'x': torch.Size([512, 2048]), 'scale_dtype': torch.float32, 'cal_sum': True}` | 57.04 | 6.20 | 9.20 | 72.69 | 11.50 | 6.32 |
| bf16 | `{'x': torch.Size([512, 4096]), 'scale_dtype': torch.float32, 'cal_sum': True}` | 69.56 | 6.40 | 10.87 | 74.11 | 11.53 | 6.43 |
| bf16 | `{'x': torch.Size([512, 8192]), 'scale_dtype': torch.float32, 'cal_sum': True}` | 92.04 | 8.32 | 11.06 | 87.33 | 11.38 | 7.68 |
| bf16 | `{'x': torch.Size([4096, 2048]), 'scale_dtype': torch.float32, 'cal_sum': True}` | 143.5 | 10.52 | 13.64 | 136.0 | 11.64 | 11.68 |
| bf16 | `{'x': torch.Size([4096, 4096]), 'scale_dtype': torch.float32, 'cal_sum': True}` | 244.4 | 15.12 | 16.17 | 235.3 | 11.29 | 20.84 |
| bf16 | `{'x': torch.Size([4096, 8192]), 'scale_dtype': torch.float32, 'cal_sum': True}` | 501.3 | 22.76 | 22.03 | 490.0 | 16.16 | 30.33 |
| bf16 | `{'x': torch.Size([1, 1024]), 'scale_dtype': torch.float32, 'cal_sum': True}` | 45.34 | 6.08 | 7.46 | 75.94 | 11.43 | 6.64 |
| bf16 | `{'x': torch.Size([37, 4096]), 'scale_dtype': torch.float32, 'cal_sum': True}` | 49.48 | 6.12 | 8.08 | 74.03 | 11.63 | 6.37 |

#### `ple_gate_norm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 4, 2560]), torch.Size([1, 4, 2560]), torch.Size([1, 2560]), torch.Size([10240]), torch.Size([10240]), torch.Size([10240]), 4, 1e-06]` | 148.4 | 6.92 | 21.45 | 183.8 | 20.16 | 9.11 |
| bf16 | `[torch.Size([7, 4, 2560]), torch.Size([7, 4, 2560]), torch.Size([7, 2560]), torch.Size([10240]), torch.Size([10240]), torch.Size([10240]), 4, 1e-06]` | 149.2 | 7.28 | 20.49 | 178.6 | 20.51 | 8.71 |
| bf16 | `[torch.Size([64, 4, 2560]), torch.Size([64, 4, 2560]), torch.Size([64, 2560]), torch.Size([10240]), torch.Size([10240]), torch.Size([10240]), 4, 1e-06]` | 146.1 | 7.84 | 18.64 | 178.8 | 20.50 | 8.72 |
| bf16 | `[torch.Size([1024, 4, 2560]), torch.Size([1024, 4, 2560]), torch.Size([1024, 2560]), torch.Size([10240]), torch.Size([10240]), torch.Size([10240]), 4, 1e-06]` | 300.0 | 33.52 | 8.95 | 291.1 | 25.21 | 11.55 |

#### `ple_prefill_short_conv_`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1024, 10240]), torch.Size([1024, 10240]), torch.Size([1, 10240, 9]), torch.Size([10240, 4]), torch.Size([2]), torch.Size([1]), torch.Size([1])], {'num_prefills': 1, 'max_len': 1024, 'state_len': 9, 'kernel_width': 4, 'dilation': 3, 'null_block_id': -1})` | 476.9 | 65.32 | 7.30 | 463.3 | 65.00 | 7.13 |
| bf16 | `([torch.Size([4096, 10240]), torch.Size([4096, 10240]), torch.Size([4, 10240, 9]), torch.Size([10240, 4]), torch.Size([5]), torch.Size([4]), torch.Size([4])], {'num_prefills': 4, 'max_len': 1024, 'state_len': 9, 'kernel_width': 4, 'dilation': 3, 'null_block_id': -1})` | 1237.8 | 163.1 | 7.59 | 1221.2 | 156.1 | 7.82 |

#### `ple_short_conv_`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 10240]), torch.Size([1, 10240]), torch.Size([1, 10240, 9]), torch.Size([10240, 4]), torch.Size([1])], {'dilation': 3})` | 60.88 | 44.80 | 1.36 | 62.36 | 44.32 | 1.41 |
| bf16 | `([torch.Size([7, 10240]), torch.Size([7, 10240]), torch.Size([7, 10240, 9]), torch.Size([10240, 4]), torch.Size([7])], {'dilation': 3})` | 265.7 | 44.64 | 5.95 | 284.1 | 44.36 | 6.40 |
| bf16 | `([torch.Size([64, 10240]), torch.Size([64, 10240]), torch.Size([64, 10240, 9]), torch.Size([10240, 4]), torch.Size([64])], {'dilation': 3})` | 2178.9 | 52.84 | 41.24 | 2288.0 | 52.44 | 43.63 |
| bf16 | `([torch.Size([1024, 10240]), torch.Size([1024, 10240]), torch.Size([1024, 10240, 9]), torch.Size([10240, 4]), torch.Size([1024])], {'dilation': 3})` | 33780 | 208.8 | 161.81 | 37334 | 202.8 | 184.06 |

#### `post_reorder_cutlass`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([8, 7168]), torch.Size([1, 7168]), torch.Size([1, 8]), torch.Size([1, 8]), torch.Size([1, 8]), 32, 8, 1, 7168, 1.0]` | 281.2 | 6.16 | 45.64 | 321.5 | 14.18 | 22.68 |
| bf16 | `[torch.Size([64, 7168]), torch.Size([8, 7168]), torch.Size([8, 8]), torch.Size([8, 8]), torch.Size([8, 8]), 32, 8, 8, 7168, 1.0]` | 279.2 | 6.20 | 45.04 | 326.1 | 14.16 | 23.04 |
| bf16 | `[torch.Size([512, 7168]), torch.Size([64, 7168]), torch.Size([64, 8]), torch.Size([64, 8]), torch.Size([64, 8]), 32, 8, 64, 7168, 1.0]` | 277.9 | 6.36 | 43.70 | 330.0 | 14.45 | 22.83 |
| bf16 | `[torch.Size([4096, 7168]), torch.Size([512, 7168]), torch.Size([512, 8]), torch.Size([512, 8]), torch.Size([512, 8]), 32, 8, 512, 7168, 1.0]` | 343.2 | 14.80 | 23.19 | 318.3 | 13.76 | 23.13 |
| bf16 | `[torch.Size([16384, 7168]), torch.Size([2048, 7168]), torch.Size([2048, 8]), torch.Size([2048, 8]), torch.Size([2048, 8]), 32, 8, 2048, 7168, 1.0]` | 744.1 | 52.16 | 14.27 | 724.9 | 47.65 | 15.21 |

#### `post_reorder_deepgemm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([8, 7168]), torch.Size([1, 7168]), torch.Size([1, 8]), torch.Size([1, 8]), torch.Size([1, 8]), 8, 1, 7168, 1.0]` | 284.8 | 6.16 | 46.24 | 342.8 | 16.78 | 20.43 |
| bf16 | `[torch.Size([64, 7168]), torch.Size([8, 7168]), torch.Size([8, 8]), torch.Size([8, 8]), torch.Size([8, 8]), 8, 8, 7168, 1.0]` | 287.4 | 6.24 | 46.06 | 377.8 | 17.26 | 21.89 |
| bf16 | `[torch.Size([512, 7168]), torch.Size([64, 7168]), torch.Size([64, 8]), torch.Size([64, 8]), torch.Size([64, 8]), 8, 64, 7168, 1.0]` | 284.8 | 6.28 | 45.35 | 409.5 | 17.15 | 23.87 |
| bf16 | `[torch.Size([4096, 7168]), torch.Size([512, 7168]), torch.Size([512, 8]), torch.Size([512, 8]), torch.Size([512, 8]), 8, 512, 7168, 1.0]` | 361.0 | 15.16 | 23.81 | 409.0 | 17.06 | 23.97 |
| bf16 | `[torch.Size([16384, 7168]), torch.Size([2048, 7168]), torch.Size([2048, 8]), torch.Size([2048, 8]), torch.Size([2048, 8]), 8, 2048, 7168, 1.0]` | 784.7 | 83.48 | 9.40 | 795.0 | 34.79 | 22.85 |

#### `pre_reorder_cutlass`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 7168]), torch.Size([8, 7168]), torch.Size([1, 8]), torch.Size([1, 8]), torch.Size([1]), 32, 8, 1, 7168]` | 120.6 | 6.24 | 19.33 | 119.4 | 13.63 | 8.76 |
| bf16 | `[torch.Size([8, 7168]), torch.Size([64, 7168]), torch.Size([8, 8]), torch.Size([8, 8]), torch.Size([1]), 32, 8, 8, 7168]` | 121.2 | 6.24 | 19.42 | 122.3 | 13.66 | 8.95 |
| bf16 | `[torch.Size([64, 7168]), torch.Size([512, 7168]), torch.Size([64, 8]), torch.Size([64, 8]), torch.Size([1]), 32, 8, 64, 7168]` | 125.9 | 6.92 | 18.20 | 129.9 | 13.76 | 9.44 |
| bf16 | `[torch.Size([512, 7168]), torch.Size([4096, 7168]), torch.Size([512, 8]), torch.Size([512, 8]), torch.Size([1]), 32, 8, 512, 7168]` | 246.3 | 16.44 | 14.98 | 243.0 | 13.75 | 17.68 |
| bf16 | `[torch.Size([2048, 7168]), torch.Size([16384, 7168]), torch.Size([2048, 8]), torch.Size([2048, 8]), torch.Size([1]), 32, 8, 2048, 7168]` | 805.1 | 57.64 | 13.97 | 784.1 | 38.66 | 20.28 |

#### `qk_gemma_rmsnorm_rope`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 4096]), torch.Size([1, 1024]), torch.Size([128]), torch.Size([128]), torch.Size([1]), torch.Size([4096, 128]), 1e-06, 128, 128], {'is_neox_style': True})` | 192.4 | 6.20 | 31.02 | 225.7 | 17.04 | 13.25 |
| bf16 | `([torch.Size([8, 4096]), torch.Size([8, 1024]), torch.Size([128]), torch.Size([128]), torch.Size([8]), torch.Size([4096, 128]), 1e-06, 128, 128], {'is_neox_style': True})` | 176.3 | 6.20 | 28.43 | 232.4 | 17.21 | 13.50 |
| bf16 | `([torch.Size([64, 4096]), torch.Size([64, 1024]), torch.Size([128]), torch.Size([128]), torch.Size([64]), torch.Size([4096, 128]), 1e-06, 128, 128], {'is_neox_style': True})` | 176.7 | 6.24 | 28.32 | 233.5 | 17.28 | 13.51 |
| bf16 | `([torch.Size([512, 4096]), torch.Size([512, 1024]), torch.Size([128]), torch.Size([128]), torch.Size([512]), torch.Size([4096, 128]), 1e-06, 128, 128], {'is_neox_style': True})` | 173.8 | 6.60 | 26.34 | 227.6 | 17.02 | 13.37 |
| bf16 | `([torch.Size([4096, 4096]), torch.Size([4096, 1024]), torch.Size([128]), torch.Size([128]), torch.Size([4096]), torch.Size([4096, 128]), 1e-06, 128, 128], {'is_neox_style': True})` | 439.4 | 23.68 | 18.56 | 442.7 | 20.77 | 21.32 |

#### `qk_head_layernorm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 128, 32, 128]), torch.Size([1, 128, 32, 128]), 1e-06]` | 28.40 | 6.40 | 4.44 | 27.41 | 13.96 | 1.96 |
| bf16 | `[torch.Size([1, 1024, 32, 128]), torch.Size([1, 1024, 32, 128]), 1e-06]` | 100.3 | 15.04 | 6.67 | 91.09 | 13.95 | 6.53 |
| bf16 | `[torch.Size([1, 4360, 32, 128]), torch.Size([1, 4360, 32, 128]), 1e-06]` | 341.8 | 48.04 | 7.11 | 335.2 | 44.23 | 7.58 |
| bf16 | `[torch.Size([1, 16384, 32, 128]), torch.Size([1, 16384, 32, 128]), 1e-06]` | 1365.0 | 170.3 | 8.01 | 1347.2 | 158.7 | 8.49 |

#### `qkv_lora_b`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([512, 96]), torch.Size([4, 6144, 32])], {'batch_info': None, 'output_offset': torch.Size([4]), 'max_qkv_out_dim': 4096, 'base_output': torch.Size([512, 6144])})` | 2167.4 | 56.04 | 38.68 | 2063.5 | 50.25 | 41.06 |
| bf16 | `([torch.Size([1024, 192]), torch.Size([2, 6144, 64])], {'batch_info': None, 'output_offset': torch.Size([4]), 'max_qkv_out_dim': 4096, 'base_output': torch.Size([1024, 6144])})` | 1102.2 | 76.20 | 14.47 | 1053.1 | 69.09 | 15.24 |
| bf16 | `([torch.Size([5, 48]), torch.Size([1, 128, 16])], {'batch_info': None, 'output_offset': torch.Size([4]), 'max_qkv_out_dim': 64, 'base_output': torch.Size([5, 128])})` | 293.8 | 41.72 | 7.04 | 272.8 | 41.92 | 6.51 |
| bf16 | `([torch.Size([22, 48]), torch.Size([2, 256, 16])], {'batch_info': None, 'output_offset': torch.Size([4]), 'max_qkv_out_dim': 128, 'base_output': torch.Size([22, 256])})` | 915.4 | 41.40 | 22.11 | 816.4 | 41.91 | 19.48 |
| bf16 | `([torch.Size([13, 96]), torch.Size([2, 512, 32])], {'batch_info': None, 'output_offset': torch.Size([4]), 'max_qkv_out_dim': 256, 'base_output': torch.Size([13, 512])})` | 541.0 | 40.48 | 13.36 | 534.1 | 42.08 | 12.69 |

#### `qsa_compress_norm_mrope_store_groups`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([4, 1, 1, 128]), torch.Size([1, 4]), torch.Size([1]), torch.Size([1]), torch.Size([1]), torch.Size([1, 1, 1, 128]), torch.Size([128]), torch.Size([4, 64]), 4, 1e-06, 64, [11, 11, 10], True]` | 302.6 | 6.20 | 48.80 | 286.0 | 26.54 | 10.78 |
| bf16 | `[torch.Size([28, 1, 1, 128]), torch.Size([7, 4]), torch.Size([7]), torch.Size([7]), torch.Size([7]), torch.Size([7, 1, 1, 128]), torch.Size([128]), torch.Size([4, 64]), 4, 1e-06, 64, [11, 11, 10], True]` | 1926.8 | 6.20 | 310.77 | 2071.1 | 26.18 | 79.12 |
| bf16 | `[torch.Size([256, 1, 1, 128]), torch.Size([64, 4]), torch.Size([64]), torch.Size([64]), torch.Size([64]), torch.Size([64, 1, 1, 128]), torch.Size([128]), torch.Size([4, 64]), 4, 1e-06, 64, [11, 11, 10], True]` | 17515 | 6.24 | 2806.95 | 19241 | 26.26 | 732.67 |
| bf16 | `[torch.Size([4096, 1, 1, 128]), torch.Size([1024, 4]), torch.Size([1024]), torch.Size([1024]), torch.Size([1024]), torch.Size([1024, 1, 1, 128]), torch.Size([128]), torch.Size([4, 64]), 4, 1e-06, 64, [11, 11, 10], True]` | 280844 | 6.56 | 42811.55 | 305023 | 26.60 | 11468.77 |

#### `qsa_mqa_paged`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 4, 128]), torch.Size([512, 1, 1, 128]), torch.Size([1, 512]), torch.Size([1]), torch.Size([1]), torch.Size([1]), 4, 512]` | 198.6 | 6.20 | 32.03 | 223.4 | 24.68 | 9.05 |
| bf16 | `[torch.Size([7, 4, 128]), torch.Size([14336, 1, 1, 128]), torch.Size([7, 2048]), torch.Size([7]), torch.Size([7]), torch.Size([7]), 4, 2048]` | 209.7 | 6.72 | 31.21 | 228.8 | 25.08 | 9.12 |
| bf16 | `[torch.Size([64, 4, 128]), torch.Size([131072, 1, 1, 128]), torch.Size([64, 2048]), torch.Size([64]), torch.Size([64]), torch.Size([64]), 4, 2048]` | 235.0 | 16.08 | 14.61 | 233.8 | 25.83 | 9.05 |

#### `qsa_sparse_paged_attention`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 3, 256]), torch.Size([512, 1, 1, 256]), torch.Size([512, 1, 1, 256]), torch.Size([1, 512]), torch.Size([1, 512]), torch.Size([1]), 0.0625, None, torch.Size([1, 3, 256])]` | 212.4 | 149.5 | 1.42 | 211.3 | 142.8 | 1.48 |
| bf16 | `[torch.Size([7, 3, 256]), torch.Size([14336, 1, 1, 256]), torch.Size([14336, 1, 1, 256]), torch.Size([7, 2048]), torch.Size([7, 2048]), torch.Size([7]), 0.0625, None, torch.Size([7, 3, 256])]` | 302.0 | 610.1 | 0.50 | 269.7 | 564.4 | 0.48 |
| bf16 | `[torch.Size([64, 3, 256]), torch.Size([131072, 1, 1, 256]), torch.Size([131072, 1, 1, 256]), torch.Size([64, 2048]), torch.Size([64, 2048]), torch.Size([64]), 0.0625, None, torch.Size([64, 3, 256])]` | 1468.3 | 616.8 | 2.38 | 1457.9 | 583.8 | 2.50 |

#### `qsa_store_kv_cache_rows`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([2, 1, 1, 256]), torch.Size([2, 1, 1, 256]), torch.Size([1]), torch.Size([1, 1, 256]), torch.Size([1, 1, 256])]` | 121.2 | 6.16 | 19.68 | 138.2 | 17.26 | 8.01 |
| bf16 | `[torch.Size([8, 1, 1, 256]), torch.Size([8, 1, 1, 256]), torch.Size([7]), torch.Size([7, 1, 256]), torch.Size([7, 1, 256])]` | 120.3 | 6.20 | 19.40 | 135.0 | 17.56 | 7.69 |
| bf16 | `[torch.Size([65, 1, 1, 256]), torch.Size([65, 1, 1, 256]), torch.Size([64]), torch.Size([64, 1, 256]), torch.Size([64, 1, 256])]` | 121.1 | 6.24 | 19.41 | 136.9 | 17.25 | 7.94 |
| bf16 | `[torch.Size([1025, 1, 1, 256]), torch.Size([1025, 1, 1, 256]), torch.Size([1024]), torch.Size([1024, 1, 256]), torch.Size([1024, 1, 256])]` | 123.4 | 6.28 | 19.64 | 135.7 | 17.89 | 7.59 |

#### `quantize_fp4_indexer`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'x': torch.Size([16, 128])}` | 244.3 | 6.12 | 39.92 | 258.3 | 11.57 | 22.33 |
| bf16 | `{'x': torch.Size([128, 128])}` | 245.3 | 6.20 | 39.56 | 248.1 | 13.91 | 17.84 |
| bf16 | `{'x': torch.Size([1024, 128])}` | 229.5 | 6.20 | 37.01 | 237.8 | 11.49 | 20.69 |
| bf16 | `{'x': torch.Size([8192, 128])}` | 195.7 | 6.28 | 31.16 | 227.1 | 11.32 | 20.07 |
| bf16 | `{'x': torch.Size([65536, 128])}` | 546.0 | 12.56 | 43.47 | 539.5 | 11.78 | 45.82 |
| bf16 | `{'x': torch.Size([7, 128])}` | 205.2 | 6.08 | 33.74 | 262.1 | 11.75 | 22.31 |
| bf16 | `{'x': torch.Size([333, 128])}` | 230.2 | 6.20 | 37.14 | 272.1 | 11.80 | 23.05 |
| bf16 | `{'x': torch.Size([256, 128])}` | 205.9 | 6.24 | 33.00 | 271.3 | 11.78 | 23.04 |

#### `quantize_k_cache_fast`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'k_nope': torch.Size([1, 512]), 'k_rope': torch.Size([1, 64]), 'group_size': 128}` | 144.5 | 6.20 | 23.31 | 172.0 | 10.08 | 17.07 |
| bf16 | `{'k_nope': torch.Size([128, 512]), 'k_rope': torch.Size([128, 64]), 'group_size': 128}` | 131.7 | 6.24 | 21.11 | 179.8 | 10.12 | 17.77 |
| bf16 | `{'k_nope': torch.Size([2048, 512]), 'k_rope': torch.Size([2048, 64]), 'group_size': 128}` | 132.8 | 6.36 | 20.87 | 180.5 | 9.04 | 19.95 |
| bf16 | `{'k_nope': torch.Size([8192, 512]), 'k_rope': torch.Size([8192, 64]), 'group_size': 128}` | 149.4 | 8.96 | 16.68 | 182.6 | 9.22 | 19.81 |
| bf16 | `{'k_nope': torch.Size([37, 512]), 'k_rope': torch.Size([37, 64]), 'group_size': 128}` | 132.5 | 6.24 | 21.23 | 186.9 | 10.17 | 18.38 |
| bf16 | `{'k_nope': torch.Size([256, 512]), 'k_rope': torch.Size([256, 64]), 'group_size': 128}` | 134.0 | 6.24 | 21.47 | 185.4 | 10.25 | 18.08 |
| bf16 | `{'k_nope': torch.Size([4096, 512]), 'k_rope': torch.Size([4096, 64]), 'group_size': 128}` | 131.5 | 6.92 | 19.00 | 168.3 | 8.89 | 18.94 |

#### `quantize_k_cache_fast_separate`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'k_nope': torch.Size([1, 512]), 'k_rope': torch.Size([1, 64]), 'group_size': 128}` | 147.7 | 6.20 | 23.82 | 176.3 | 20.27 | 8.70 |
| bf16 | `{'k_nope': torch.Size([128, 512]), 'k_rope': torch.Size([128, 64]), 'group_size': 128}` | 149.5 | 6.24 | 23.96 | 185.7 | 13.98 | 13.28 |
| bf16 | `{'k_nope': torch.Size([2048, 512]), 'k_rope': torch.Size([2048, 64]), 'group_size': 128}` | 135.5 | 6.32 | 21.44 | 189.2 | 14.77 | 12.81 |
| bf16 | `{'k_nope': torch.Size([8192, 512]), 'k_rope': torch.Size([8192, 64]), 'group_size': 128}` | 149.0 | 8.12 | 18.35 | 185.3 | 14.85 | 12.48 |
| bf16 | `{'k_nope': torch.Size([37, 512]), 'k_rope': torch.Size([37, 64]), 'group_size': 128}` | 136.0 | 6.24 | 21.80 | 185.9 | 14.09 | 13.20 |
| bf16 | `{'k_nope': torch.Size([256, 512]), 'k_rope': torch.Size([256, 64]), 'group_size': 128}` | 150.9 | 6.20 | 24.34 | 185.9 | 13.66 | 13.61 |
| bf16 | `{'k_nope': torch.Size([4096, 512]), 'k_rope': torch.Size([4096, 64]), 'group_size': 128}` | 149.1 | 6.44 | 23.16 | 159.3 | 14.63 | 10.89 |

#### `qwen4_grouped_gemma_rmsnorm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 10240]), torch.Size([10240]), 4, 1e-06]` | 27.92 | 6.20 | 4.50 | 39.23 | 12.35 | 3.18 |
| bf16 | `[torch.Size([7, 10240]), torch.Size([10240]), 4, 1e-06]` | 30.28 | 6.24 | 4.85 | 39.24 | 12.32 | 3.19 |
| bf16 | `[torch.Size([64, 10240]), torch.Size([10240]), 4, 1e-06]` | 34.64 | 6.36 | 5.45 | 40.35 | 12.55 | 3.22 |
| bf16 | `[torch.Size([1024, 10240]), torch.Size([10240]), 4, 1e-06]` | 86.08 | 13.84 | 6.22 | 78.10 | 12.37 | 6.31 |
| bf16 | `[torch.Size([16384, 10240]), torch.Size([10240]), 4, 1e-06]` | 1151.5 | 149.3 | 7.71 | 1127.2 | 132.5 | 8.51 |

#### `qwen4_hc_combine_norm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 10240]), torch.Size([1, 2560]), torch.Size([1, 4]), torch.Size([10240]), 1e-06, 4]` | 44.12 | 6.24 | 7.07 | 68.35 | 20.01 | 3.42 |
| bf16 | `[torch.Size([7, 10240]), torch.Size([7, 2560]), torch.Size([7, 4]), torch.Size([10240]), 1e-06, 4]` | 45.56 | 6.24 | 7.30 | 70.49 | 20.19 | 3.49 |
| bf16 | `[torch.Size([64, 10240]), torch.Size([64, 2560]), torch.Size([64, 4]), torch.Size([10240]), 1e-06, 4]` | 49.84 | 6.44 | 7.74 | 68.59 | 20.28 | 3.38 |
| bf16 | `[torch.Size([1024, 10240]), torch.Size([1024, 2560]), torch.Size([1024, 4]), torch.Size([10240]), 1e-06, 4]` | 122.4 | 21.44 | 5.71 | 113.3 | 20.26 | 5.59 |
| bf16 | `[torch.Size([16384, 10240]), torch.Size([16384, 2560]), torch.Size([16384, 4]), torch.Size([10240]), 1e-06, 4]` | 1535.6 | 280.0 | 5.48 | 1514.7 | 249.6 | 6.07 |

#### `qwen4_hc_gate_reduce`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 10240]), torch.Size([1, 10240]), 4]` | 12.56 | 6.20 | 2.03 | 13.25 | 14.09 | 0.94 |
| bf16 | `[torch.Size([7, 10240]), torch.Size([7, 10240]), 4]` | 12.56 | 6.20 | 2.03 | 12.36 | 13.87 | 0.89 |
| bf16 | `[torch.Size([64, 10240]), torch.Size([64, 10240]), 4]` | 13.24 | 6.24 | 2.12 | 12.16 | 13.95 | 0.87 |
| bf16 | `[torch.Size([1024, 10240]), torch.Size([1024, 10240]), 4]` | 36.80 | 15.16 | 2.43 | 30.04 | 13.96 | 2.15 |
| bf16 | `[torch.Size([16384, 10240]), torch.Size([16384, 10240]), 4]` | 387.9 | 182.6 | 2.12 | 379.0 | 163.0 | 2.33 |

#### `qwen4_hc_inject_combine`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 4]), torch.Size([1, 2560]), torch.Size([1, 10240]), 4]` | 16.36 | 6.20 | 2.64 | 22.92 | 15.51 | 1.48 |
| bf16 | `[torch.Size([7, 4]), torch.Size([7, 2560]), torch.Size([7, 10240]), 4]` | 17.20 | 6.20 | 2.77 | 23.91 | 15.72 | 1.52 |
| bf16 | `[torch.Size([64, 4]), torch.Size([64, 2560]), torch.Size([64, 10240]), 4]` | 18.36 | 6.40 | 2.87 | 23.71 | 15.86 | 1.50 |
| bf16 | `[torch.Size([1024, 4]), torch.Size([1024, 2560]), torch.Size([1024, 10240]), 4]` | 41.24 | 31.28 | 1.32 | 34.69 | 18.54 | 1.87 |
| bf16 | `[torch.Size([16384, 4]), torch.Size([16384, 2560]), torch.Size([16384, 10240]), 4]` | 398.2 | 488.1 | 0.82 | 382.9 | 433.0 | 0.88 |

#### `qwen4_hc_scale_silu`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 320]), 4]` | 8.92 | 6.20 | 1.44 | 7.70 | 10.72 | 0.72 |
| bf16 | `[torch.Size([7, 320]), 4]` | 8.40 | 6.20 | 1.35 | 7.91 | 10.89 | 0.73 |
| bf16 | `[torch.Size([64, 320]), 4]` | 8.56 | 6.20 | 1.38 | 8.02 | 10.91 | 0.73 |
| bf16 | `[torch.Size([1024, 320]), 4]` | 9.04 | 6.28 | 1.44 | 8.08 | 10.97 | 0.74 |
| bf16 | `[torch.Size([16384, 320]), 4]` | 21.32 | 14.92 | 1.43 | 16.37 | 10.97 | 1.49 |

#### `qwen4_qsa_all_blocks`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1]), 512]` | 14.44 | 6.20 | 2.33 | 18.70 | 10.34 | 1.81 |
| bf16 | `[torch.Size([7]), 512]` | 15.24 | 6.20 | 2.46 | 18.63 | 10.40 | 1.79 |
| bf16 | `[torch.Size([64]), 512]` | 15.42 | 6.20 | 2.49 | 19.57 | 11.21 | 1.75 |

#### `qwen4_qsa_partial_rope`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 4, 128]), torch.Size([3, 1]), torch.Size([4, 64]), torch.Size([32]), 64, True]` | 53.58 | 6.12 | 8.76 | 82.94 | 14.43 | 5.75 |
| bf16 | `[torch.Size([7, 4, 128]), torch.Size([3, 7]), torch.Size([10, 64]), torch.Size([32]), 64, True]` | 72.14 | 6.20 | 11.64 | 100.7 | 14.60 | 6.90 |
| bf16 | `[torch.Size([64, 4, 128]), torch.Size([3, 64]), torch.Size([67, 64]), torch.Size([32]), 64, True]` | 72.64 | 6.20 | 11.72 | 103.2 | 14.67 | 7.03 |

#### `qwen4_qsa_topk`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 640]), torch.Size([1]), torch.Size([1]), 512]` | 6526.9 | 71.28 | 91.57 | 6831.2 | 79.91 | 85.49 |
| bf16 | `[torch.Size([7, 640]), torch.Size([7]), torch.Size([7]), 512]` | 36808 | 104.0 | 353.79 | 36953 | 112.2 | 329.39 |
| bf16 | `[torch.Size([64, 640]), torch.Size([64]), torch.Size([64]), 512]` | 320096 | 98.96 | 3234.57 | 323447 | 90.56 | 3571.51 |

#### `recompute_w_u`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 64, 4, 128]), torch.Size([1, 64, 16, 128]), torch.Size([1, 64, 16]), torch.Size([1, 64, 16]), torch.Size([1, 64, 16, 64]), None]` | 93.00 | 6.24 | 14.90 | 116.3 | 21.43 | 5.42 |
| bf16 | `[torch.Size([1, 256, 4, 128]), torch.Size([1, 256, 16, 128]), torch.Size([1, 256, 16]), torch.Size([1, 256, 16]), torch.Size([1, 256, 16, 64]), None]` | 407.5 | 6.40 | 63.67 | 470.6 | 21.09 | 22.32 |
| bf16 | `[torch.Size([1, 1024, 4, 128]), torch.Size([1, 1024, 16, 128]), torch.Size([1, 1024, 16]), torch.Size([1, 1024, 16]), torch.Size([1, 1024, 16, 64]), None]` | 1695.6 | 8.40 | 201.86 | 1874.8 | 21.78 | 86.08 |
| bf16 | `[torch.Size([1, 4096, 4, 128]), torch.Size([1, 4096, 16, 128]), torch.Size([1, 4096, 16]), torch.Size([1, 4096, 16]), torch.Size([1, 4096, 16, 64]), None]` | 6782.0 | 34.32 | 197.61 | 7716.6 | 38.02 | 202.98 |

#### `relu2`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 2048])]` | 11.96 | 6.16 | 1.94 | 16.74 | 10.93 | 1.53 |
| bf16 | `[torch.Size([1, 4096])]` | 11.56 | 6.12 | 1.89 | 16.34 | 11.02 | 1.48 |
| bf16 | `[torch.Size([1, 8192])]` | 12.00 | 6.20 | 1.94 | 16.43 | 10.98 | 1.50 |
| bf16 | `[torch.Size([8, 2048])]` | 12.32 | 6.20 | 1.99 | 16.72 | 10.95 | 1.53 |
| bf16 | `[torch.Size([8, 4096])]` | 12.40 | 6.20 | 2.00 | 16.44 | 11.03 | 1.49 |
| bf16 | `[torch.Size([8, 8192])]` | 12.48 | 6.20 | 2.01 | 16.03 | 10.99 | 1.46 |
| bf16 | `[torch.Size([64, 2048])]` | 12.64 | 6.24 | 2.03 | 16.32 | 10.98 | 1.49 |
| bf16 | `[torch.Size([64, 4096])]` | 13.20 | 6.24 | 2.12 | 16.85 | 11.03 | 1.53 |
| bf16 | `[torch.Size([64, 8192])]` | 13.36 | 6.32 | 2.11 | 16.35 | 10.99 | 1.49 |
| bf16 | `[torch.Size([512, 2048])]` | 15.52 | 6.24 | 2.49 | 16.48 | 11.05 | 1.49 |
| bf16 | `[torch.Size([512, 4096])]` | 20.40 | 6.56 | 3.11 | 18.11 | 11.08 | 1.63 |
| bf16 | `[torch.Size([512, 8192])]` | 27.84 | 7.60 | 3.66 | 24.16 | 11.10 | 2.18 |
| bf16 | `[torch.Size([4096, 2048])]` | 45.16 | 11.64 | 3.88 | 38.75 | 11.08 | 3.50 |
| bf16 | `[torch.Size([4096, 4096])]` | 76.44 | 18.76 | 4.07 | 69.46 | 11.21 | 6.20 |
| bf16 | `[torch.Size([4096, 8192])]` | 153.1 | 34.92 | 4.38 | 134.4 | 20.05 | 6.70 |

#### `reshape_and_cache_flash`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'key': torch.Size([16, 8, 128]), 'value': torch.Size([16, 8, 128]), 'key_cache': torch.Size([4, 16, 8, 128]), 'value_cache': torch.Size([4, 16, 8, 128]), 'slot_mapping': torch.Size([16]), 'swa_slot_mapping': None, 'k_scale': None, 'v_scale': None}` | 140.2 | 6.24 | 22.46 | 131.2 | 14.71 | 8.92 |
| bf16 | `{'key': torch.Size([128, 8, 128]), 'value': torch.Size([128, 8, 128]), 'key_cache': torch.Size([9, 16, 8, 128]), 'value_cache': torch.Size([9, 16, 8, 128]), 'slot_mapping': torch.Size([128]), 'swa_slot_mapping': None, 'k_scale': None, 'v_scale': None}` | 128.8 | 6.32 | 20.38 | 129.3 | 14.58 | 8.87 |
| bf16 | `{'key': torch.Size([1024, 8, 128]), 'value': torch.Size([1024, 8, 128]), 'key_cache': torch.Size([65, 16, 8, 128]), 'value_cache': torch.Size([65, 16, 8, 128]), 'slot_mapping': torch.Size([1024]), 'swa_slot_mapping': None, 'k_scale': None, 'v_scale': None}` | 139.1 | 6.40 | 21.73 | 128.9 | 14.76 | 8.73 |
| bf16 | `{'key': torch.Size([4096, 8, 128]), 'value': torch.Size([4096, 8, 128]), 'key_cache': torch.Size([257, 16, 8, 128]), 'value_cache': torch.Size([257, 16, 8, 128]), 'slot_mapping': torch.Size([4096]), 'swa_slot_mapping': None, 'k_scale': None, 'v_scale': None}` | 171.0 | 11.04 | 15.49 | 155.4 | 14.85 | 10.46 |
| bf16 | `{'key': torch.Size([16, 8, 64]), 'value': torch.Size([16, 8, 64]), 'key_cache': torch.Size([4, 16, 8, 64]), 'value_cache': torch.Size([4, 16, 8, 64]), 'slot_mapping': torch.Size([16]), 'swa_slot_mapping': None, 'k_scale': None, 'v_scale': None}` | 139.5 | 6.20 | 22.50 | 129.7 | 14.78 | 8.77 |
| bf16 | `{'key': torch.Size([333, 8, 96]), 'value': torch.Size([333, 8, 96]), 'key_cache': torch.Size([21, 16, 8, 96]), 'value_cache': torch.Size([21, 16, 8, 96]), 'slot_mapping': torch.Size([333]), 'swa_slot_mapping': None, 'k_scale': None, 'v_scale': None}` | 139.6 | 6.28 | 22.22 | 129.5 | 14.59 | 8.87 |

#### `residual_gate_add`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 3072]), torch.Size([1, 3072]), torch.Size([1, 3072])]` | 22.80 | 6.20 | 3.68 | 33.77 | 13.01 | 2.60 |
| bf16 | `[torch.Size([1, 3072]), torch.Size([1, 3072]), torch.Size([1, 3072])]` | 22.12 | 6.20 | 3.57 | 34.06 | 13.20 | 2.58 |
| bf16 | `[torch.Size([64, 3072]), torch.Size([64, 3072]), torch.Size([64, 3072])]` | 21.96 | 6.24 | 3.52 | 33.24 | 13.14 | 2.53 |
| bf16 | `[torch.Size([64, 3072]), torch.Size([64, 3072]), torch.Size([1, 3072])]` | 24.08 | 6.24 | 3.86 | 34.05 | 14.37 | 2.37 |
| bf16 | `[torch.Size([1024, 3072]), torch.Size([1024, 3072]), torch.Size([1024, 3072])]` | 49.08 | 8.80 | 5.58 | 64.66 | 16.00 | 4.04 |
| bf16 | `[torch.Size([1024, 3072]), torch.Size([1024, 3072]), torch.Size([1, 3072])]` | 48.00 | 7.32 | 6.56 | 128.5 | 14.71 | 8.74 |
| bf16 | `[torch.Size([16384, 3072]), torch.Size([16384, 3072]), torch.Size([16384, 3072])]` | 549.2 | 93.92 | 5.85 | 527.3 | 69.04 | 7.64 |
| bf16 | `[torch.Size([16384, 3072]), torch.Size([16384, 3072]), torch.Size([1, 3072])]` | 462.9 | 82.22 | 5.63 | 438.7 | 45.69 | 9.60 |

#### `rmsnorm_hf`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 128]), torch.Size([128]), 1e-06]` | 20.32 | 6.08 | 3.34 | 34.57 | 15.18 | 2.28 |
| bf16 | `[torch.Size([1, 4096]), torch.Size([4096]), 1e-06]` | 23.24 | 6.12 | 3.80 | 36.08 | 14.66 | 2.46 |
| bf16 | `[torch.Size([1, 7168]), torch.Size([7168]), 1e-06]` | 25.32 | 6.20 | 4.08 | 35.34 | 14.81 | 2.39 |
| bf16 | `[torch.Size([8, 128]), torch.Size([128]), 1e-06]` | 23.64 | 6.16 | 3.84 | 34.89 | 15.14 | 2.30 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([4096]), 1e-06]` | 28.64 | 6.20 | 4.62 | 35.12 | 14.71 | 2.39 |
| bf16 | `[torch.Size([8, 7168]), torch.Size([7168]), 1e-06]` | 32.52 | 6.16 | 5.28 | 34.68 | 14.96 | 2.32 |
| bf16 | `[torch.Size([64, 128]), torch.Size([128]), 1e-06]` | 23.76 | 6.12 | 3.88 | 35.80 | 15.34 | 2.33 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([4096]), 1e-06]` | 29.04 | 6.24 | 4.65 | 34.24 | 14.85 | 2.31 |
| bf16 | `[torch.Size([64, 7168]), torch.Size([7168]), 1e-06]` | 34.72 | 6.24 | 5.56 | 34.67 | 14.97 | 2.32 |
| bf16 | `[torch.Size([512, 128]), torch.Size([128]), 1e-06]` | 24.84 | 6.20 | 4.01 | 36.17 | 15.25 | 2.37 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([4096]), 1e-06]` | 43.82 | 6.56 | 6.68 | 39.65 | 14.92 | 2.66 |
| bf16 | `[torch.Size([512, 7168]), torch.Size([7168]), 1e-06]` | 53.84 | 7.16 | 7.52 | 46.34 | 15.38 | 3.01 |
| bf16 | `[torch.Size([4096, 128]), torch.Size([128]), 1e-06]` | 26.56 | 6.16 | 4.31 | 35.90 | 15.59 | 2.30 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([4096]), 1e-06]` | 114.2 | 17.52 | 6.52 | 103.3 | 15.17 | 6.81 |
| bf16 | `[torch.Size([4096, 7168]), torch.Size([7168]), 1e-06]` | 184.4 | 31.44 | 5.87 | 171.5 | 17.84 | 9.61 |

#### `rmsnorm_scale`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([8, 2048]), torch.Size([2048]), torch.Size([8, 2048]), 1e-06]` | 30.44 | 6.20 | 4.91 | 47.45 | 8.01 | 5.93 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([4096]), torch.Size([8, 4096]), 1e-06]` | 31.52 | 6.12 | 5.15 | 46.55 | 8.11 | 5.74 |
| bf16 | `[torch.Size([64, 2048]), torch.Size([2048]), torch.Size([64, 2048]), 1e-06]` | 30.88 | 6.24 | 4.95 | 44.89 | 8.12 | 5.53 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([4096]), torch.Size([64, 4096]), 1e-06]` | 33.60 | 6.20 | 5.42 | 46.20 | 8.18 | 5.65 |
| bf16 | `[torch.Size([1024, 2048]), torch.Size([2048]), torch.Size([1024, 2048]), 1e-06]` | 48.12 | 7.52 | 6.40 | 47.64 | 8.18 | 5.82 |
| bf16 | `[torch.Size([1024, 4096]), torch.Size([4096]), torch.Size([1024, 4096]), 1e-06]` | 63.80 | 9.32 | 6.85 | 53.26 | 8.26 | 6.45 |
| bf16 | `[torch.Size([8192, 2048]), torch.Size([2048]), torch.Size([8192, 2048]), 1e-06]` | 143.7 | 23.00 | 6.25 | 130.7 | 18.30 | 7.14 |
| bf16 | `[torch.Size([8192, 4096]), torch.Size([4096]), torch.Size([8192, 4096]), 1e-06]` | 262.7 | 35.64 | 7.37 | 247.9 | 30.83 | 8.04 |

#### `rmsnorm_scale_shift`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 77, 2048]), torch.Size([2048]), torch.Size([1, 1, 2048]), torch.Size([1, 1, 2048]), 1e-06]` | 37.88 | 6.16 | 6.15 | 53.66 | 15.50 | 3.46 |
| bf16 | `[torch.Size([1, 1024, 2048]), torch.Size([2048]), torch.Size([1, 1, 2048]), torch.Size([1, 1, 2048]), 1e-06]` | 57.52 | 8.40 | 6.85 | 52.75 | 15.76 | 3.35 |
| bf16 | `[torch.Size([1, 4096, 2048]), torch.Size([2048]), torch.Size([1, 1, 2048]), torch.Size([1, 1, 2048]), 1e-06]` | 99.44 | 13.24 | 7.51 | 89.35 | 14.74 | 6.06 |
| bf16 | `[torch.Size([2, 77, 2048]), torch.Size([2048]), torch.Size([2, 1, 2048]), torch.Size([2, 1, 2048]), 1e-06]` | 41.68 | 6.28 | 6.64 | 51.31 | 15.76 | 3.26 |
| bf16 | `[torch.Size([2, 1024, 2048]), torch.Size([2048]), torch.Size([2, 1, 2048]), torch.Size([2, 1, 2048]), 1e-06]` | 74.24 | 9.88 | 7.51 | 64.47 | 14.69 | 4.39 |
| bf16 | `[torch.Size([2, 4096, 2048]), torch.Size([2048]), torch.Size([2, 1, 2048]), torch.Size([2, 1, 2048]), 1e-06]` | 171.6 | 19.60 | 8.75 | 166.9 | 15.21 | 10.97 |
| bf16 | `[torch.Size([8, 77, 2048]), torch.Size([2048]), torch.Size([8, 1, 2048]), torch.Size([8, 1, 2048]), 1e-06]` | 51.92 | 7.48 | 6.94 | 52.44 | 15.85 | 3.31 |
| bf16 | `[torch.Size([8, 1024, 2048]), torch.Size([2048]), torch.Size([8, 1, 2048]), torch.Size([8, 1, 2048]), 1e-06]` | 171.0 | 19.68 | 8.69 | 167.1 | 15.23 | 10.97 |
| bf16 | `[torch.Size([8, 4096, 2048]), torch.Size([2048]), torch.Size([8, 1, 2048]), torch.Size([8, 1, 2048]), 1e-06]` | 670.3 | 66.44 | 10.09 | 644.9 | 64.56 | 9.99 |

#### `rmsnorm_tanh_residual`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([8, 2048]), torch.Size([8, 2048]), torch.Size([8, 2048]), torch.Size([2048]), 1e-06]` | 38.60 | 6.24 | 6.19 | 66.87 | 13.57 | 4.93 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([8, 4096]), torch.Size([8, 4096]), torch.Size([4096]), 1e-06]` | 41.64 | 6.24 | 6.67 | 65.11 | 13.64 | 4.77 |
| bf16 | `[torch.Size([64, 2048]), torch.Size([64, 2048]), torch.Size([64, 2048]), torch.Size([2048]), 1e-06]` | 39.80 | 6.24 | 6.38 | 63.87 | 13.67 | 4.67 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([64, 4096]), torch.Size([64, 4096]), torch.Size([4096]), 1e-06]` | 43.28 | 6.28 | 6.89 | 64.27 | 13.59 | 4.73 |
| bf16 | `[torch.Size([1024, 2048]), torch.Size([1024, 2048]), torch.Size([1024, 2048]), torch.Size([2048]), 1e-06]` | 64.96 | 9.20 | 7.06 | 63.96 | 13.54 | 4.72 |
| bf16 | `[torch.Size([1024, 4096]), torch.Size([1024, 4096]), torch.Size([1024, 4096]), torch.Size([4096]), 1e-06]` | 87.48 | 12.52 | 6.99 | 76.99 | 13.54 | 5.69 |
| bf16 | `[torch.Size([8192, 2048]), torch.Size([8192, 2048]), torch.Size([8192, 2048]), torch.Size([2048]), 1e-06]` | 216.4 | 31.44 | 6.88 | 207.4 | 26.60 | 7.80 |
| bf16 | `[torch.Size([8192, 4096]), torch.Size([8192, 4096]), torch.Size([8192, 4096]), torch.Size([4096]), 1e-06]` | 399.3 | 54.40 | 7.34 | 384.2 | 49.33 | 7.79 |

#### `rotary_embedding`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 16, 128]), torch.Size([1, 64]), torch.Size([1, 64]), False]` | 30.26 | 6.24 | 4.85 | 54.50 | 13.13 | 4.15 |
| bf16 | `[torch.Size([64, 16, 128]), torch.Size([64, 64]), torch.Size([64, 64]), False]` | 35.72 | 6.20 | 5.76 | 55.32 | 13.15 | 4.21 |
| bf16 | `[torch.Size([1024, 16, 128]), torch.Size([1024, 64]), torch.Size([1024, 64]), False]` | 57.28 | 6.68 | 8.57 | 53.40 | 13.10 | 4.08 |
| bf16 | `[torch.Size([8192, 16, 128]), torch.Size([8192, 64]), torch.Size([8192, 64]), False]` | 186.5 | 20.72 | 9.00 | 181.0 | 13.19 | 13.72 |
| bf16 | `[torch.Size([32768, 16, 128]), torch.Size([32768, 64]), torch.Size([32768, 64]), False]` | 852.7 | 72.44 | 11.77 | 828.9 | 50.15 | 16.53 |
| bf16 | `[torch.Size([37, 16, 128]), torch.Size([37, 64]), torch.Size([37, 64]), False]` | 35.72 | 6.20 | 5.76 | 60.60 | 13.51 | 4.49 |
| bf16 | `[torch.Size([1024, 8, 128]), torch.Size([1024, 64]), torch.Size([1024, 64]), False]` | 45.32 | 6.36 | 7.13 | 64.91 | 13.54 | 4.79 |
| bf16 | `[torch.Size([4096, 16, 64]), torch.Size([4096, 32]), torch.Size([4096, 32]), False]` | 68.48 | 8.20 | 8.35 | 62.53 | 13.38 | 4.67 |

#### `scale_residual_rmsnorm_scale_shift`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 77, 2048]), torch.Size([1, 77, 2048]), torch.Size([1, 1, 2048]), torch.Size([2048]), torch.Size([1, 1, 2048]), torch.Size([1, 1, 2048]), 1e-06]` | 42.36 | 6.28 | 6.75 | 60.67 | 16.28 | 3.73 |
| bf16 | `[torch.Size([1, 1024, 2048]), torch.Size([1, 1024, 2048]), torch.Size([1, 1, 2048]), torch.Size([2048]), torch.Size([1, 1, 2048]), torch.Size([1, 1, 2048]), 1e-06]` | 60.36 | 7.88 | 7.66 | 60.52 | 16.33 | 3.70 |
| bf16 | `[torch.Size([1, 4096, 2048]), torch.Size([1, 4096, 2048]), torch.Size([1, 1, 2048]), torch.Size([2048]), torch.Size([1, 1, 2048]), torch.Size([1, 1, 2048]), 1e-06]` | 115.0 | 18.92 | 6.08 | 106.9 | 16.41 | 6.51 |
| bf16 | `[torch.Size([2, 77, 2048]), torch.Size([2, 77, 2048]), torch.Size([2, 1, 2048]), torch.Size([2048]), torch.Size([2, 1, 2048]), torch.Size([2, 1, 2048]), 1e-06]` | 47.24 | 6.20 | 7.62 | 62.42 | 16.58 | 3.76 |
| bf16 | `[torch.Size([2, 1024, 2048]), torch.Size([2, 1024, 2048]), torch.Size([2, 1, 2048]), torch.Size([2048]), torch.Size([2, 1, 2048]), torch.Size([2, 1, 2048]), 1e-06]` | 86.76 | 11.80 | 7.35 | 77.80 | 16.45 | 4.73 |
| bf16 | `[torch.Size([2, 4096, 2048]), torch.Size([2, 4096, 2048]), torch.Size([2, 1, 2048]), torch.Size([2048]), torch.Size([2, 1, 2048]), torch.Size([2, 1, 2048]), 1e-06]` | 210.9 | 31.80 | 6.63 | 206.4 | 27.99 | 7.37 |
| bf16 | `[torch.Size([8, 77, 2048]), torch.Size([8, 77, 2048]), torch.Size([8, 1, 2048]), torch.Size([2048]), torch.Size([8, 1, 2048]), torch.Size([8, 1, 2048]), 1e-06]` | 61.04 | 6.72 | 9.08 | 61.54 | 16.38 | 3.76 |
| bf16 | `[torch.Size([8, 1024, 2048]), torch.Size([8, 1024, 2048]), torch.Size([8, 1, 2048]), torch.Size([2048]), torch.Size([8, 1, 2048]), torch.Size([8, 1, 2048]), 1e-06]` | 210.8 | 32.12 | 6.56 | 206.3 | 27.36 | 7.54 |
| bf16 | `[torch.Size([8, 4096, 2048]), torch.Size([8, 4096, 2048]), torch.Size([8, 1, 2048]), torch.Size([2048]), torch.Size([8, 1, 2048]), torch.Size([8, 1, 2048]), 1e-06]` | 806.1 | 115.3 | 6.99 | 793.4 | 104.3 | 7.61 |

#### `scatter_to_padded`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([433, 16, 128]), torch.Size([1024]), 1, 1024]` | 84.72 | 6.52 | 12.99 | 87.99 | 12.19 | 7.22 |
| bf16 | `[torch.Size([2006, 16, 128]), torch.Size([4096]), 4, 1024]` | 90.32 | 9.84 | 9.18 | 93.06 | 12.17 | 7.65 |
| bf16 | `[torch.Size([6860, 16, 128]), torch.Size([16384]), 16, 1024]` | 128.4 | 23.84 | 5.39 | 125.2 | 18.17 | 6.89 |
| bf16 | `[torch.Size([30224, 16, 128]), torch.Size([65536]), 64, 1024]` | 325.2 | 80.84 | 4.02 | 316.5 | 71.28 | 4.44 |

#### `selective_state_update`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([64, 32, 128, 128]), torch.Size([64, 32, 128]), torch.Size([64, 32, 128]), torch.Size([32, 128, 128]), torch.Size([64, 8, 128]), torch.Size([64, 8, 128])], {'D': torch.Size([32, 128]), 'z': torch.Size([64, 32, 128]), 'dt_bias': torch.Size([32, 128]), 'dt_softplus': True})` | 494.6 | 43.96 | 11.25 | 490.4 | 41.90 | 11.71 |
| bf16 | `([torch.Size([256, 64, 64, 128]), torch.Size([256, 64, 64]), torch.Size([256, 64, 64]), torch.Size([64, 64, 128]), torch.Size([256, 8, 128]), torch.Size([256, 8, 128])], {'D': torch.Size([64, 64]), 'z': torch.Size([256, 64, 64]), 'dt_bias': torch.Size([64, 64]), 'dt_softplus': True})` | 1962.9 | 120.8 | 16.24 | 1945.5 | 98.56 | 19.74 |
| bf16 | `([torch.Size([1, 4, 16, 8]), torch.Size([1, 4, 16]), torch.Size([1, 4, 16]), torch.Size([4, 16, 8]), torch.Size([1, 1, 8]), torch.Size([1, 1, 8])], {'D': torch.Size([4, 16]), 'z': torch.Size([1, 4, 16]), 'dt_bias': torch.Size([4, 16]), 'dt_softplus': True})` | 119.3 | 18.08 | 6.60 | 136.9 | 41.52 | 3.30 |
| bf16 | `([torch.Size([5, 8, 64, 16]), torch.Size([5, 8, 64]), torch.Size([5, 8, 64]), torch.Size([8, 64, 16]), torch.Size([5, 2, 16]), torch.Size([5, 2, 16])], {'D': torch.Size([8, 64]), 'z': torch.Size([5, 8, 64]), 'dt_bias': torch.Size([8, 64]), 'dt_softplus': True})` | 119.5 | 17.80 | 6.71 | 149.1 | 41.96 | 3.55 |
| bf16 | `([torch.Size([3, 16, 128, 32]), torch.Size([3, 16, 128]), torch.Size([3, 16, 128]), torch.Size([16, 128, 32]), torch.Size([3, 4, 32]), torch.Size([3, 4, 32])], {'D': torch.Size([16, 128]), 'z': None, 'dt_bias': torch.Size([16, 128]), 'dt_softplus': False})` | 94.48 | 16.28 | 5.80 | 123.3 | 40.44 | 3.05 |
| bf16 | `([torch.Size([2, 8, 32, 16]), torch.Size([2, 8, 32]), torch.Size([2, 8, 32]), torch.Size([8, 32, 16]), torch.Size([2, 2, 16]), torch.Size([2, 2, 16])], {'D': None, 'z': None, 'dt_bias': None, 'dt_softplus': False})` | 76.12 | 13.64 | 5.58 | 106.9 | 37.82 | 2.83 |

#### `seqlens_expand`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1]), torch.Size([1]), 6, 6]` | 93.56 | 6.16 | 15.19 | 104.9 | 12.38 | 8.47 |
| bf16 | `[torch.Size([8]), torch.Size([8]), 42, 8]` | 94.16 | 6.20 | 15.19 | 104.7 | 12.74 | 8.22 |
| bf16 | `[torch.Size([64]), torch.Size([64]), 310, 8]` | 98.48 | 6.20 | 15.88 | 110.7 | 12.38 | 8.94 |
| bf16 | `[torch.Size([512]), torch.Size([512]), 2302, 8]` | 97.26 | 6.20 | 15.69 | 111.8 | 12.61 | 8.87 |
| bf16 | `[torch.Size([4096]), torch.Size([4096]), 18667, 8]` | 97.32 | 11.60 | 8.39 | 111.4 | 12.60 | 8.85 |

#### `set_mla_kv_buffer`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([65536, 576]), torch.Size([1]), torch.Size([1, 512]), torch.Size([1, 64])]` | 48.52 | 6.24 | 7.78 | 24.91 | 15.77 | 1.58 |
| bf16 | `[torch.Size([65536, 576]), torch.Size([8]), torch.Size([8, 512]), torch.Size([8, 64])]` | 52.12 | 6.20 | 8.41 | 26.81 | 15.65 | 1.71 |
| bf16 | `[torch.Size([65536, 576]), torch.Size([64]), torch.Size([64, 512]), torch.Size([64, 64])]` | 52.08 | 6.20 | 8.40 | 27.00 | 15.60 | 1.73 |
| bf16 | `[torch.Size([65536, 576]), torch.Size([512]), torch.Size([512, 512]), torch.Size([512, 64])]` | 53.52 | 6.24 | 8.58 | 28.26 | 15.82 | 1.79 |
| bf16 | `[torch.Size([65536, 576]), torch.Size([4096]), torch.Size([4096, 512]), torch.Size([4096, 64])]` | 58.80 | 6.88 | 8.55 | 33.08 | 15.74 | 2.10 |
| bf16 | `[torch.Size([65536, 576]), torch.Size([16384]), torch.Size([16384, 512]), torch.Size([16384, 64])]` | 83.52 | 15.56 | 5.37 | 54.40 | 15.79 | 3.45 |

#### `set_mla_kv_buffer_fp8_quant`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'kv_buffer': torch.Size([64, 288]), 'loc': torch.Size([16]), 'cache_k_nope': torch.Size([16, 512]), 'cache_k_rope': torch.Size([16, 64]), 'fp8_dtype': torch.float8_e4m3fn}` | 19.16 | 6.16 | 3.11 | 20.43 | 10.07 | 2.03 |
| bf16 | `{'kv_buffer': torch.Size([256, 288]), 'loc': torch.Size([128]), 'cache_k_nope': torch.Size([128, 512]), 'cache_k_rope': torch.Size([128, 64]), 'fp8_dtype': torch.float8_e4m3fn}` | 20.04 | 6.24 | 3.21 | 20.06 | 10.07 | 1.99 |
| bf16 | `{'kv_buffer': torch.Size([2048, 288]), 'loc': torch.Size([1024]), 'cache_k_nope': torch.Size([1024, 512]), 'cache_k_rope': torch.Size([1024, 64]), 'fp8_dtype': torch.float8_e4m3fn}` | 21.32 | 6.28 | 3.39 | 19.14 | 10.04 | 1.91 |
| bf16 | `{'kv_buffer': torch.Size([8192, 288]), 'loc': torch.Size([4096]), 'cache_k_nope': torch.Size([4096, 512]), 'cache_k_rope': torch.Size([4096, 64]), 'fp8_dtype': torch.float8_e4m3fn}` | 29.48 | 7.52 | 3.92 | 20.84 | 10.05 | 2.07 |
| bf16 | `{'kv_buffer': torch.Size([32768, 288]), 'loc': torch.Size([16384]), 'cache_k_nope': torch.Size([16384, 512]), 'cache_k_rope': torch.Size([16384, 64]), 'fp8_dtype': torch.float8_e4m3fn}` | 64.24 | 12.96 | 4.96 | 49.26 | 10.13 | 4.86 |
| bf16 | `{'kv_buffer': torch.Size([666, 288]), 'loc': torch.Size([333]), 'cache_k_nope': torch.Size([333, 512]), 'cache_k_rope': torch.Size([333, 64]), 'fp8_dtype': torch.float8_e4m3fn}` | 20.32 | 6.24 | 3.26 | 19.85 | 10.15 | 1.96 |
| bf16 | `{'kv_buffer': torch.Size([4096, 288]), 'loc': torch.Size([2048]), 'cache_k_nope': torch.Size([2048, 512]), 'cache_k_rope': torch.Size([2048, 64]), 'fp8_dtype': torch.float8_e4m3fn}` | 23.12 | 6.44 | 3.59 | 20.43 | 10.12 | 2.02 |
| bf16 | `{'kv_buffer': torch.Size([16384, 288]), 'loc': torch.Size([8192]), 'cache_k_nope': torch.Size([8192, 512]), 'cache_k_rope': torch.Size([8192, 64]), 'fp8_dtype': torch.float8_e4m3fn}` | 40.24 | 8.80 | 4.57 | 31.17 | 10.12 | 3.08 |

#### `set_token_filter`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([16, 1024]), [24958, 3065, 23666, 180, 30510, 27529, 16945, 308, 10941, 20396, 21878, 24546, 26239, 2290, 558, 20992], 8, True, True]` | 69.84 | 6.04 | 11.56 | 73.04 | 11.67 | 6.26 |
| bf16 | `[torch.Size([16, 1024]), [24958, 3065, 23666, 180, 30510, 27529, 16945, 308, 10941, 20396, 21878, 24546, 26239, 2290, 558, 20992, 8184, 15890, 2889, 31852, 1989, 4252, 28224, 31355, 3846, 20370, 28182, 24360, 25272, 26548, 18674, 8322, 21212, 22221, 18826, 14804, 5582, 1993, 15073, 14899, 8123, 29095, 9251, 29083, 26010, 25196, 29541, 17087, 8600, 2999, 25337, 9380, 23853, 22773, 8762, 19203, 17669, 1379, 19938, 25164, 24386, 14502, 27948, 16209, 24616, 1751, 13207, 21389, 30244, 7275, 15448, 27919, 5256, 24063, 31792, 11324, 27417, 11418, 12844, 13291, 8366, 32399, 27068, 16083, 804, 19311, 11537, 9624, 11997, 3308, 3584, 31857, 19545, 4605, 8729, 18687, 4847, 21241, 30618, 7111, 17122, 753, 5051, 16722, 10346, 11524, 5826, 29649, 9429, 26338, 21890, 21960, 5315, 18829, 16681, 5500, 11946, 5732, 23274, 14400, 19560, 30687, 15510, 24064, 2073, 13988, 20511, 5277, 11346, 10029, 5215, 12439, 31325, 14130, 25656, 22957, 14198, 23106, 28657, 32155, 10258, 26445, 18897, 21857, 29952, 2399, 15963, 6, 3719, 17163, 5810, 21115, 11516, 5644, 2805, 9803, 20694, 23862, 6752, 634, 25676, 17475, 20598, 21747, 30424, 6599, 11696, 1074, 14626, 31583, 19918, 15441, 24123, 29006, 10595, 12836, 27233, 23220, 26308, 15403, 28976, 4953, 26953, 24962, 25472, 26994, 7265, 11693, 19642, 16363, 23866, 20415, 16208, 1067, 13901, 18650, 25922, 17096, 10375, 26047, 25681, 4461, 24176, 24081, 13243, 30955, 20805, 26251, 4324, 18051, 13145, 7467, 31069, 21557, 20429, 25579, 32106, 16651, 2969, 21847, 11480, 26756, 12930, 10244, 7927, 2447, 25460, 22640, 5975, 7131, 16439, 20642, 28061, 26131, 452, 3259, 32294, 31393, 20136, 4152, 16447, 1405, 26071, 6678, 19602, 3934, 6290, 277, 5893, 32552, 22477, 7036, 2095, 1081, 25375, 14650, 26167, 28288, 15596, 386, 27509, 30377, 415, 29583, 7442, 11601, 10727, 5538, 30169, 9695, 11408, 24180, 28553, 26538, 2593, 15218, 23612, 31941, 18079, 22268, 9816, 4738, 32436, 21289, 10429, 30197, 5393, 3457, 25002, 20667, 5113, 19443, 10405, 27475, 29189, 27147, 7660, 20226, 21077, 22934, 18739, 14623, 30577, 16833, 10576, 17947, 28781, 8681, 28240, 20189, 3567, 20138, 9582, 28098, 14745, 30189, 25304, 28154, 5176, 2075, 25613, 27896, 3123, 7712, 7372, 19160, 2608, 4895, 31616, 3625, 29675, 24698, 5498, 23237, 4470, 21975, 18250, 15002, 29295, 26535, 2129, 21732, 26324, 12377, 150, 28402, 6121, 7308, 28966, 32168, 26619, 21172, 644, 7847, 31568, 32241, 2312, 12759, 20204, 4245, 21924, 12454, 24661, 32075, 7318, 24252, 2074, 19568, 13794, 4999, 12470, 25285, 3342, 15512, 5705, 6670, 5337, 106, 17282, 29925, 8953, 17362, 14191, 11099, 1606, 23241, 29808, 888, 24923, 5356, 3361, 1177, 12331, 18409, 18132, 3448, 32581, 28006, 27319, 31138, 27888, 25307, 23607, 5301, 25807, 20765, 13196, 3262, 22325, 17205, 22772, 11520, 4654, 23012, 20917, 13470, 4538, 5258, 4574, 28815, 14069, 31797, 11514, 18533, 4623, 27946, 21364, 7556, 5130, 20580, 7969, 12803, 25680, 14737, 6939, 4275, 18449, 23334, 21578, 9441, 12114, 17738, 25717, 9545, 27088, 2918, 9561, 6750, 15397, 4450, 146, 11839, 12051, 3687, 29950, 7554, 5098, 27369, 3368, 32377, 32439, 18, 30892, 10808, 3550, 31058, 25942, 20501, 18656, 27693, 23984, 8558, 15831, 11017, 16966, 26228, 6651, 866, 31272, 9907, 28689, 6055, 1965, 6954, 20134, 15914, 10162, 21653, 24549, 24682, 2609, 833, 10860, 32256, 23436, 23779, 5284, 11900, 22548, 19322, 13471, 11134, 18304, 14387, 12541, 13734, 22216, 17006, 8416, 27089, 16801, 6728, 19841, 19832, 29112, 12601, 14632, 14751, 19795, 18726, 9860, 2214, 27980, 28923, 30196, 13987, 31674, 16371, 20049, 2062, 14538, 29572, 11269, 18350, 9425, 32505, 17893, 22755, 9578, 12288, 2248, 29999, 11023, 5417, 6419, 24649, 24101, 15564, 15035, 1680, 10751, 2961, 1468, 13784, 8991, 3227, 8968, 2550, 5927, 22225, 30085, 29715, 19137, 3611, 18541, 29979, 7205, 14402, 22149, 27100, 17803, 3980, 15185, 21583, 9557, 13760, 2390, 12778, 3386, 1252, 11567, 14610, 956, 25674, 30885, 8690, 9225, 1344, 29943, 18082, 15057, 21317, 8585, 20235, 32114, 14229, 4688, 23410, 27578, 18939, 29107, 27442, 13541, 26622, 30239, 641, 10555, 29102, 23502, 9009, 24456, 25318, 25793, 26404, 5839, 19037, 18012, 11082, 10801, 6989, 7009, 9367, 16112, 26158, 8349, 10514, 17553, 20006, 14061, 31829, 32671, 12198, 25972, 30445, 28738, 16158, 9516, 25574, 18196, 7509, 3080, 19324, 16668, 13073, 9394, 30835, 6168, 3839, 21122, 17929, 12135, 16875, 12134, 14707, 20337, 27630, 26573, 7983, 22427, 10182, 17951, 8354, 31712, 6616, 32483, 11169, 23032, 24121, 11788, 32409, 19769, 7731, 10305, 7838, 28785, 428, 29922, 24686, 8126, 26561, 27906, 17927, 14925, 26297, 26880, 32462, 19077, 19728, 499, 23375, 20797, 18645, 4149, 9935, 25419, 9202, 7187, 8453, 22101, 22139, 22540, 25918, 9600, 10996, 32139, 6774, 31688, 18689, 21550, 635, 16922, 27447, 9420, 25929, 31281, 5335, 10846, 28309, 1988, 28024, 343, 6177, 25948, 30633, 8779, 22080, 30976, 32094, 15979, 32314, 9709, 24215, 6751, 5637, 20264, 13290, 31578, 1736, 28586, 30774, 4700, 25037, 3976, 9089, 3301, 32413, 29037, 17729, 21446, 2476, 6262, 7110, 4431, 32061, 19941, 28020, 8115, 29511, 15626, 11908, 10400, 21456, 3810, 531, 29716, 25145, 27354, 355, 9043, 18114, 21287, 20202, 27458, 13037, 8643, 10231, 9602, 5091, 16817, 12525, 5430, 32359, 8823, 18182, 20090, 11976, 27531, 27037, 18806, 15140, 29697, 5207, 17617, 16549, 14094, 27276, 16394, 22285, 10675, 32446, 17047, 7063, 26145, 19087, 23788, 27483, 6423, 15313, 12720, 5402, 7060, 11627, 8092, 21824, 22412, 664, 3099, 14209, 16710, 11015, 7103, 15148, 6561, 32518, 31991, 718, 13324, 20366, 1825, 630, 30294, 15843, 29627, 29603, 948, 13123, 12027, 19072, 6718, 3997, 5897, 12348, 30781, 30699, 24331, 5365, 5909, 21661, 26303, 31719, 23480, 10535, 14895, 14823, 12006, 23724, 32535, 16671, 13562, 16748, 2232, 2878, 17948, 24512, 12639, 12388, 17114, 342, 30732, 23605, 3271, 10540, 27870, 6146, 28090, 53, 14732, 13911, 29169, 28900, 25378, 4193, 23792, 15794, 5099, 6791, 25431, 29064, 28725, 17823, 16036, 18185, 12643, 1116, 27363, 16963, 30487, 11424, 3708, 10186, 18878, 2643, 14942, 19314, 14324, 24902, 1290, 15110, 21970, 28524, 29483, 16978, 31937, 29023, 27598, 29027, 30563, 3986, 22652, 29132, 20897, 29180, 7498, 2891, 23319, 9361, 22508, 28449, 29582, 28058, 12374, 21935, 27396, 2559, 15348, 25737, 18112, 13946, 24301, 30310, 27997, 18248, 17730, 13154, 17543, 16211, 1359, 29389, 8099, 9378, 16019, 16486, 24412, 16871, 15450, 8747, 21696, 15822, 29445, 11970, 6937, 27961, 16024, 20116, 484, 677, 3803, 22100, 10430, 30134, 29972, 32497, 15288, 9146, 18781, 21842, 24002, 31048, 21549, 13132, 10747, 18807, 29272, 26588, 29828, 2122, 16594, 9238, 15244, 17746, 28142, 9070, 22243, 18983, 3346, 11339, 20854, 9828, 21915, 14448, 2625, 12791, 19373, 21626, 8315, 2451, 28649, 28409, 21937, 14522, 14357, 7283, 29907, 2100, 2814, 25996, 13951, 4644, 18096, 29507, 12300, 25306, 9543, 30932], 8, True, True]` | 76.04 | 6.72 | 11.32 | 109.5 | 20.82 | 5.26 |
| bf16 | `[torch.Size([16, 4752]), [1918, 11667, 56126, 144683, 33926, 8806, 14233, 152018, 9717, 44930, 73026, 67181, 72291, 107121, 20040, 67685], 8, True, True]` | 68.04 | 6.04 | 11.26 | 73.58 | 11.67 | 6.30 |
| bf16 | `[torch.Size([16, 4752]), [1918, 11667, 56126, 144683, 33926, 8806, 14233, 152018, 9717, 44930, 73026, 67181, 72291, 107121, 20040, 67685, 71528, 127252, 88475, 195, 19709, 39807, 4194, 99032, 108910, 66941, 93454, 120735, 84448, 98044, 74612, 120376, 11452, 42459, 64094, 34716, 8046, 86277, 98879, 6101, 108795, 20030, 71821, 145840, 117618, 93397, 82095, 33585, 472, 891, 102169, 22935, 146477, 59107, 150336, 7503, 28077, 1230, 126148, 128325, 25710, 99490, 100366, 42386, 87912, 102017, 122027, 106401, 113420, 109453, 16182, 84620, 68232, 99064, 89484, 35081, 146249, 90982, 1920, 67495, 59774, 113866, 118246, 108639, 88984, 137965, 151311, 21213, 69589, 91911, 148978, 103359, 113985, 104080, 15391, 53056, 44911, 33097, 15148, 71405, 75630, 19438, 90377, 6289, 50418, 34136, 103558, 49324, 28909, 53969, 120386, 83628, 19299, 313, 25579, 15127, 90186, 8294, 105524, 72716, 32056, 94692, 3014, 91701, 107585, 32319, 22895, 122645, 48082, 65096, 63593, 45274, 53173, 93601, 77748, 87559, 3158, 3123, 17007, 123738, 99706, 46396, 141681, 124688, 43056, 45879, 114815, 93443, 119287, 140498, 147678, 103690, 24012, 26871, 93441, 63248, 93522, 44244, 12098, 22539, 141612, 19182, 120942, 8097, 132484, 69960, 98478, 23747, 88954, 48243, 128990, 17212, 16927, 22380, 28963, 56817, 7201, 67345, 5632, 22652, 13348, 97894, 136373, 96539, 35624, 102312, 114293, 56766, 29802, 105632, 115954, 127829, 21648, 70016, 99571, 48095, 32146, 94493, 36837, 163, 79809, 47007, 74118, 75874, 64487, 97394, 33161, 102545, 140468, 73585, 17931, 151885, 136409, 53014, 50109, 37973, 115946, 52501, 36167, 133472, 67712, 1295, 101690, 138769, 96247, 14530, 145646, 53276, 767, 110001, 729, 135371, 57749, 118512, 126818, 86672, 110034, 28000, 117636, 83300, 91359, 55181, 132529, 88749, 109154, 113293, 140718, 1405, 34877, 129299, 56877, 72985, 118859, 102514, 13399, 50581, 126007, 78430, 25092, 115265, 11053, 109256, 44001, 38095, 41546, 128649, 81579, 37916, 40861, 39390, 129478, 100840, 98297, 143085, 125313, 142449, 105008, 41538, 63635, 112750, 52152, 35581, 148746, 3008, 138013, 119369, 56479, 129178, 91498, 109673, 48091, 25614, 102789, 108647, 47721, 129813, 87164, 49141, 76651, 18399, 63799, 102784, 31881, 137508, 44688, 16558, 130415, 35214, 17476, 42826, 54699, 72613, 44102, 125319, 31323, 15023, 59660, 93092, 10180, 117050, 138061, 145800, 144631, 5961, 7272, 120724, 112204, 67439, 96304, 136547, 5043, 22984, 36226, 35984, 140842, 117896, 151994, 107391, 18963, 108961, 70405, 44983, 104126, 9540, 138098, 10833, 9489, 127372, 92862, 62172, 92897, 58054, 114340, 32070, 50066, 80263, 127132, 149441, 82816, 113482, 57396, 98641, 57951, 29974, 105558, 151738, 137252, 145492, 10050, 5797, 45758, 77482, 129562, 151475, 148373, 96145, 73705, 47250, 81902, 7844, 66017, 124309, 140517, 18902, 87110, 68867, 61422, 99476, 151039, 8050, 43401, 124050, 87011, 119931, 54678, 96463, 33329, 1089, 103911, 69634, 3568, 14717, 97267, 35611, 124179, 88408, 77900, 608, 58269, 131836, 30282, 102708, 91230, 16369, 55165, 118972, 101722, 131864, 9962, 4970, 125813, 61049, 24400, 102433, 33119, 143751, 30042, 110689, 72190, 54658, 135833, 18536, 36016, 63443, 138675, 10885, 133445, 37998, 55316, 150382, 49842, 3693, 51541, 16253, 60344, 57415, 24413, 150561, 104677, 103450, 65425, 128217, 1039, 491, 144426, 91073, 138330, 149063, 136748, 8363, 90991, 87101, 122448, 48021, 57486, 136809, 114968, 9349, 137020, 105243, 86420, 147224, 43719, 95376, 9484, 24904, 106903, 67337, 122734, 112957, 85681, 9343, 81325, 131884, 136918, 137815, 150588, 53773, 107453, 97011, 34775, 106873, 45276, 534, 6942, 126856, 15588, 28509, 71900, 65245, 74123, 58954, 13694, 5656, 118605, 13620, 11702, 106801, 66060, 114741, 83409, 23702, 136065, 50784, 32094, 393, 120896, 12149, 35763, 83731, 110756, 13336, 137572, 111740, 95304, 42452, 66186, 64865, 31233, 28711, 6024, 130711, 107557, 61821, 106809, 73077, 82269, 150809, 5680, 126264, 149884, 4942, 151805, 55357, 106387, 320, 1581, 112299, 49079, 135200, 52001, 132754, 127172, 11725, 133505, 119191, 55020, 53438, 94645, 2517, 126309, 140908, 131565, 57487, 35185, 32759, 59775, 131706, 101941, 26805, 108047, 87434, 144005, 19767, 49163, 131783, 55638, 108176, 123162, 118610, 121939, 68060, 68764, 130957, 57909, 92832, 137835, 126933, 58771, 16266, 140671, 79432, 16521, 89110, 134496, 118396, 33200, 46263, 57024, 73404, 105251, 105609, 39067, 49334, 88355, 46413, 105209, 109344, 11470, 16008, 36252, 39276, 35393, 46235, 5373, 101051, 88132, 29033, 5555, 88270, 18853, 45627, 119204, 101584, 30173, 73099, 47157, 23234, 10393, 67130, 142121, 31031, 107596, 92019, 32410, 111092, 86576, 108220, 31436, 54204, 61960, 15342, 111044, 7812, 11390, 74549, 40716, 92100, 37754, 147056, 110627, 134528, 115730, 71595, 55853, 37210, 48685, 13852, 91667, 130007, 133251, 9612, 72796, 62452, 86947, 93863, 40052, 80729, 51004, 133725, 122371, 78051, 142913, 131314, 56557, 118576, 132110, 144489, 3192, 28605, 135338, 54570, 33485, 120003, 55700, 55661, 34521, 114245, 103306, 3208, 94965, 75547, 86901, 111735, 30639, 134421, 142299, 81047, 53117, 89014, 31892, 110327, 20874, 8608, 126219, 21779, 6594, 101043, 70650, 97738, 82842, 123439, 11380, 141959, 34203, 39446, 36806, 90909, 4870, 21291, 149225, 136216, 32054, 130417, 136779, 149749, 96374, 104967, 48267, 10281, 43567, 27625, 33631, 130082, 109450, 13139, 15546, 44234, 130662, 147284, 10936, 63006, 57392, 82910, 80405, 110087, 443, 35619, 142338, 26241, 143302, 103581, 17919, 83796, 18941, 88139, 30727, 29366, 75634, 76035, 110536, 113911, 141718, 12644, 147472, 105194, 41944, 18063, 10579, 78370, 81659, 104137, 74370, 127368, 151519, 43830, 80906, 130450, 55129, 25220, 81962, 30083, 22063, 97277, 56106, 42533, 28777, 119177, 43458, 133125, 137201, 106793, 92585, 78507, 101172, 127788, 6050, 126358, 100119, 45145, 53751, 8266, 42809, 6413, 108132, 109246, 9463, 44471, 80648, 40231, 52616, 114024, 83256, 18247, 123056, 91054, 71531, 47922, 93500, 131903, 96359, 66092, 120107, 8074, 143895, 20119, 97916, 20951, 78609, 30744, 127198, 143955, 113723, 145194, 30602, 24714, 28171, 5065, 134046, 137691, 6625, 21771, 96259, 84976, 9883, 70186, 10853, 60572, 103535, 102950, 94364, 71654, 94, 72199, 20246, 137069, 126751, 31000, 71002, 43023, 91720, 35951, 53400, 113158, 55231, 46376, 97388, 109207, 113060, 91751, 50523, 147998, 61566, 47905, 10354, 150319, 95204, 55658, 150171, 68667, 145602, 77038, 12520, 144486, 59623, 109543, 262, 25625, 107621, 88170, 123052, 48175, 117531, 111514, 52411, 128179, 76311, 38242, 53040, 110604, 70126, 17556, 52454, 97976, 18700, 109124, 42610, 91550, 14166, 62031, 47511, 144317, 100177, 93046, 143288, 106552, 32755, 103629, 7152, 138747, 73417, 8450, 131272, 35036, 82543, 19797, 136014, 138368, 92430, 143132, 62514, 55266, 12656, 38020, 140838, 65540, 71616, 58331, 57387, 117137, 148601, 13325, 115028, 134990, 7719, 140017, 44287, 126722, 64423, 49731, 64015, 41270, 115340, 45564, 134246, 72183, 122592, 139050, 88885, 74287, 103769, 71468, 116112, 55528, 47342, 6872, 15843, 73472, 79166, 101536, 40242, 140843, 14780, 47827, 93907, 16532, 8642, 129044, 52169, 82065, 113679, 121711, 144114, 59741, 114748, 87076, 43664, 51885, 65724, 29288, 123302, 145796, 124323, 17330, 81090, 65395, 146194, 3820, 127661, 132047, 128345, 9467, 63339, 13497, 17947, 142563, 141047, 91197, 29313, 42508, 66685, 2752, 59143, 95563, 96812, 129147, 131327, 46327, 112250, 132233, 30328, 108779, 88895, 119268], 8, True, True]` | 83.92 | 6.52 | 12.87 | 108.6 | 20.93 | 5.19 |

#### `sgemm_lora_a`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([512, 4096]), torch.Size([4, 32, 4096])], {'batch_info': None, 'stack_num': 1})` | 642.5 | 12.28 | 52.32 | 670.5 | 24.71 | 27.13 |
| bf16 | `([torch.Size([1024, 4096]), torch.Size([2, 64, 4096])], {'batch_info': None, 'stack_num': 1})` | 342.9 | 12.88 | 26.62 | 335.7 | 24.78 | 13.55 |
| bf16 | `([torch.Size([5, 64]), torch.Size([1, 16, 64])], {'batch_info': None, 'stack_num': 1})` | 87.22 | 7.96 | 10.96 | 86.69 | 24.80 | 3.50 |
| bf16 | `([torch.Size([22, 128]), torch.Size([2, 16, 128])], {'batch_info': None, 'stack_num': 1})` | 265.6 | 8.08 | 32.88 | 265.1 | 24.48 | 10.83 |
| bf16 | `([torch.Size([13, 256]), torch.Size([2, 96, 256])], {'batch_info': None, 'stack_num': 3})` | 163.1 | 8.24 | 19.80 | 152.4 | 24.35 | 6.26 |

#### `sgemm_lora_b`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([512, 32]), torch.Size([4, 4096, 32])], {'batch_info': None, 'base_output': torch.Size([512, 4096])})` | 954.8 | 7.48 | 127.65 | 859.5 | 18.55 | 46.34 |
| bf16 | `([torch.Size([1024, 64]), torch.Size([2, 4096, 64])], {'batch_info': None, 'base_output': torch.Size([1024, 4096])})` | 485.6 | 10.16 | 47.80 | 448.0 | 18.57 | 24.13 |
| bf16 | `([torch.Size([5, 16]), torch.Size([1, 64, 16])], {'batch_info': None, 'base_output': torch.Size([5, 64])})` | 127.5 | 6.20 | 20.56 | 117.9 | 18.38 | 6.42 |
| bf16 | `([torch.Size([22, 16]), torch.Size([2, 128, 16])], {'batch_info': None, 'base_output': torch.Size([22, 128])})` | 366.3 | 6.16 | 59.46 | 356.0 | 18.73 | 19.01 |
| bf16 | `([torch.Size([13, 32]), torch.Size([2, 256, 32])], {'batch_info': None, 'base_output': torch.Size([13, 256])})` | 233.6 | 6.20 | 37.68 | 227.4 | 18.66 | 12.19 |

#### `sglang_fl_rotary_embedding`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1]), torch.Size([1, 4096]), torch.Size([1, 1024]), 128, torch.Size([8192, 128])], {'is_neox': True})` | 74.28 | 6.24 | 11.90 | 112.7 | 13.46 | 8.38 |
| bf16 | `([torch.Size([8]), torch.Size([8, 4096]), torch.Size([8, 1024]), 128, torch.Size([8192, 128])], {'is_neox': True})` | 74.60 | 6.24 | 11.96 | 112.5 | 13.58 | 8.29 |
| bf16 | `([torch.Size([64]), torch.Size([64, 4096]), torch.Size([64, 1024]), 128, torch.Size([8192, 128])], {'is_neox': True})` | 76.00 | 6.24 | 12.18 | 113.6 | 13.63 | 8.33 |
| bf16 | `([torch.Size([512]), torch.Size([512, 4096]), torch.Size([512, 1024]), 128, torch.Size([8192, 128])], {'is_neox': True})` | 89.00 | 6.64 | 13.40 | 128.1 | 13.63 | 9.40 |
| bf16 | `([torch.Size([4096]), torch.Size([4096, 4096]), torch.Size([4096, 1024]), 128, torch.Size([8192, 128])], {'is_neox': True})` | 247.0 | 17.16 | 14.39 | 255.9 | 13.70 | 18.68 |

#### `sigmoid_gate_mul`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 1024]), torch.Size([1, 1024])]` | 15.04 | 6.16 | 2.44 | 20.69 | 11.75 | 1.76 |
| bf16 | `[torch.Size([1, 4096]), torch.Size([1, 4096])]` | 13.80 | 6.16 | 2.24 | 20.46 | 11.82 | 1.73 |
| bf16 | `[torch.Size([1, 8192]), torch.Size([1, 8192])]` | 14.00 | 6.16 | 2.27 | 20.10 | 11.81 | 1.70 |
| bf16 | `[torch.Size([8, 1024]), torch.Size([8, 1024])]` | 14.04 | 6.16 | 2.28 | 21.03 | 11.98 | 1.76 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([8, 4096])]` | 14.32 | 6.20 | 2.31 | 21.19 | 11.87 | 1.79 |
| bf16 | `[torch.Size([8, 8192]), torch.Size([8, 8192])]` | 14.36 | 6.24 | 2.30 | 21.22 | 11.92 | 1.78 |
| bf16 | `[torch.Size([64, 1024]), torch.Size([64, 1024])]` | 14.44 | 6.20 | 2.33 | 21.02 | 11.92 | 1.76 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([64, 4096])]` | 15.24 | 6.16 | 2.47 | 20.74 | 11.71 | 1.77 |
| bf16 | `[torch.Size([64, 8192]), torch.Size([64, 8192])]` | 17.08 | 6.16 | 2.77 | 21.42 | 11.75 | 1.82 |
| bf16 | `[torch.Size([512, 1024]), torch.Size([512, 1024])]` | 17.08 | 6.20 | 2.75 | 20.85 | 11.88 | 1.76 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([512, 4096])]` | 28.08 | 6.96 | 4.03 | 24.59 | 11.61 | 2.12 |
| bf16 | `[torch.Size([512, 8192]), torch.Size([512, 8192])]` | 37.52 | 9.64 | 3.89 | 30.84 | 11.72 | 2.63 |
| bf16 | `[torch.Size([4096, 1024]), torch.Size([4096, 1024])]` | 37.04 | 9.44 | 3.92 | 30.99 | 11.67 | 2.66 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([4096, 4096])]` | 109.2 | 23.08 | 4.73 | 94.30 | 18.93 | 4.98 |
| bf16 | `[torch.Size([4096, 8192]), torch.Size([4096, 8192])]` | 227.6 | 37.64 | 6.05 | 207.2 | 35.28 | 5.87 |

#### `sigmoid_gate_mul_broadcast`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 1024]), torch.Size([1, 1])]` | 16.04 | 6.12 | 2.62 | 23.65 | 12.44 | 1.90 |
| bf16 | `[torch.Size([1, 4096]), torch.Size([1, 1])]` | 14.80 | 6.08 | 2.43 | 22.99 | 12.64 | 1.82 |
| bf16 | `[torch.Size([1, 8192]), torch.Size([1, 1])]` | 14.96 | 6.08 | 2.46 | 21.87 | 12.58 | 1.74 |
| bf16 | `[torch.Size([8, 1024]), torch.Size([8, 1])]` | 15.20 | 6.12 | 2.48 | 22.51 | 12.58 | 1.79 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([8, 1])]` | 15.36 | 6.12 | 2.51 | 21.40 | 12.50 | 1.71 |
| bf16 | `[torch.Size([8, 8192]), torch.Size([8, 1])]` | 15.44 | 6.12 | 2.52 | 21.75 | 12.51 | 1.74 |
| bf16 | `[torch.Size([64, 1024]), torch.Size([64, 1])]` | 15.44 | 6.12 | 2.52 | 21.45 | 12.57 | 1.71 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([64, 1])]` | 15.96 | 6.12 | 2.61 | 21.40 | 12.63 | 1.69 |
| bf16 | `[torch.Size([64, 8192]), torch.Size([64, 1])]` | 16.84 | 6.20 | 2.72 | 21.84 | 12.70 | 1.72 |
| bf16 | `[torch.Size([512, 1024]), torch.Size([512, 1])]` | 16.80 | 6.16 | 2.73 | 21.68 | 12.76 | 1.70 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([512, 1])]` | 25.32 | 6.68 | 3.79 | 22.46 | 12.89 | 1.74 |
| bf16 | `[torch.Size([512, 8192]), torch.Size([512, 1])]` | 33.92 | 9.00 | 3.77 | 24.43 | 12.75 | 1.92 |
| bf16 | `[torch.Size([4096, 1024]), torch.Size([4096, 1])]` | 33.32 | 8.20 | 4.06 | 24.48 | 12.65 | 1.93 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([4096, 1])]` | 65.68 | 21.68 | 3.03 | 55.72 | 12.83 | 4.34 |
| bf16 | `[torch.Size([4096, 8192]), torch.Size([4096, 1])]` | 131.6 | 40.36 | 3.26 | 121.3 | 23.19 | 5.23 |

#### `sigmoid_gate_topk_renorm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 131]), 5, 3, 1.5, torch.Size([]), torch.Size([128])]` | 50.16 | 6.20 | 8.09 | 73.13 | 21.83 | 3.35 |
| bf16 | `[torch.Size([8, 131]), 5, 3, 1.5, torch.Size([]), torch.Size([128])]` | 55.12 | 6.16 | 8.95 | 82.19 | 21.92 | 3.75 |
| bf16 | `[torch.Size([64, 131]), 5, 3, 1.5, torch.Size([]), torch.Size([128])]` | 63.26 | 6.24 | 10.14 | 81.59 | 22.70 | 3.59 |
| bf16 | `[torch.Size([512, 131]), 5, 3, 1.5, torch.Size([]), torch.Size([128])]` | 70.92 | 6.28 | 11.29 | 79.33 | 22.17 | 3.58 |
| bf16 | `[torch.Size([4096, 131]), 5, 3, 1.5, torch.Size([]), torch.Size([128])]` | 94.32 | 9.36 | 10.08 | 84.30 | 21.93 | 3.84 |
| bf16 | `[torch.Size([1, 33]), 3, 1, 1.5, torch.Size([]), torch.Size([32])]` | 46.94 | 6.20 | 7.57 | 76.86 | 21.30 | 3.61 |
| bf16 | `[torch.Size([83, 65]), 6, 1, 1.5, torch.Size([]), torch.Size([64])]` | 66.08 | 6.24 | 10.59 | 77.90 | 22.38 | 3.48 |
| bf16 | `[torch.Size([9, 260]), 12, 4, 1.5, torch.Size([]), torch.Size([256])]` | 59.72 | 7.88 | 7.58 | 81.47 | 21.92 | 3.72 |

#### `silu_and_mul`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 8192])]` | 14.16 | 6.24 | 2.27 | 22.44 | 9.60 | 2.34 |
| bf16 | `[torch.Size([8, 8192])]` | 15.44 | 6.24 | 2.47 | 23.29 | 9.91 | 2.35 |
| bf16 | `[torch.Size([64, 8192])]` | 16.92 | 6.24 | 2.71 | 24.32 | 10.00 | 2.43 |
| bf16 | `[torch.Size([512, 8192])]` | 32.20 | 7.00 | 4.60 | 26.24 | 10.04 | 2.62 |
| bf16 | `[torch.Size([4096, 8192])]` | 112.8 | 31.60 | 3.57 | 97.73 | 17.59 | 5.55 |
| bf16 | `[torch.Size([1, 2048])]` | 14.92 | 6.24 | 2.39 | 22.30 | 9.87 | 2.26 |
| bf16 | `[torch.Size([1, 16384])]` | 14.24 | 6.24 | 2.28 | 22.15 | 9.77 | 2.27 |
| bf16 | `[torch.Size([8, 2048])]` | 15.20 | 6.24 | 2.44 | 24.78 | 9.83 | 2.52 |
| bf16 | `[torch.Size([8, 16384])]` | 15.68 | 6.24 | 2.51 | 24.17 | 9.83 | 2.46 |
| bf16 | `[torch.Size([64, 2048])]` | 15.56 | 6.12 | 2.54 | 23.18 | 9.97 | 2.32 |
| bf16 | `[torch.Size([64, 16384])]` | 19.08 | 6.32 | 3.02 | 23.32 | 9.84 | 2.37 |
| bf16 | `[torch.Size([512, 2048])]` | 18.60 | 6.32 | 2.94 | 23.93 | 9.94 | 2.41 |
| bf16 | `[torch.Size([512, 16384])]` | 43.08 | 9.80 | 4.40 | 35.96 | 9.96 | 3.61 |
| bf16 | `[torch.Size([4096, 2048])]` | 44.28 | 12.20 | 3.63 | 36.87 | 11.43 | 3.23 |
| bf16 | `[torch.Size([4096, 16384])]` | 215.5 | 59.78 | 3.61 | 212.0 | 32.92 | 6.44 |

#### `silu_and_mul_masked`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([4, 256, 4096]), torch.Size([4])]` | 167.8 | 6.68 | 25.11 | 183.3 | 15.65 | 11.71 |
| bf16 | `[torch.Size([8, 256, 4096]), torch.Size([8])]` | 363.2 | 9.24 | 39.31 | 372.3 | 17.05 | 21.84 |
| bf16 | `[torch.Size([32, 256, 4096]), torch.Size([32])]` | 1538.6 | 26.72 | 57.58 | 1390.5 | 17.00 | 81.77 |
| bf16 | `[torch.Size([4, 16, 32]), torch.Size([4])]` | 146.6 | 6.04 | 24.27 | 172.1 | 15.85 | 10.86 |
| bf16 | `[torch.Size([8, 128, 256]), torch.Size([8])]` | 342.0 | 6.12 | 55.88 | 413.5 | 16.53 | 25.02 |

#### `silu_and_mul_masked_post_per_tensor_quant`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'input': torch.Size([4, 256, 8192]), 'masked_m': torch.Size([4]), 'scale': torch.Size([1])}` | 198.4 | 10.48 | 18.94 | 220.6 | 13.45 | 16.40 |
| bf16 | `{'input': torch.Size([8, 256, 8192]), 'masked_m': torch.Size([8]), 'scale': torch.Size([1])}` | 447.3 | 15.28 | 29.27 | 410.4 | 13.52 | 30.35 |
| bf16 | `{'input': torch.Size([32, 256, 8192]), 'masked_m': torch.Size([32]), 'scale': torch.Size([1])}` | 1686.7 | 48.88 | 34.51 | 1539.4 | 43.30 | 35.55 |
| bf16 | `{'input': torch.Size([4, 256, 64]), 'masked_m': torch.Size([4]), 'scale': torch.Size([1])}` | 231.4 | 6.24 | 37.09 | 199.3 | 13.34 | 14.94 |
| bf16 | `{'input': torch.Size([8, 256, 512]), 'masked_m': torch.Size([8]), 'scale': torch.Size([1])}` | 454.9 | 6.24 | 72.89 | 394.2 | 13.35 | 29.53 |
| bf16 | `{'input': torch.Size([16, 256, 2048]), 'masked_m': torch.Size([16]), 'scale': torch.Size([1])}` | 879.7 | 10.48 | 83.94 | 765.3 | 13.35 | 57.31 |

#### `silu_and_mul_routed`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 2048]), torch.Size([1]), None], {'use_interleaved': True})` | 21.24 | 6.20 | 3.43 | 33.93 | 22.23 | 1.53 |
| bf16 | `([torch.Size([1, 8192]), torch.Size([1]), None], {'use_interleaved': True})` | 21.12 | 6.20 | 3.41 | 34.46 | 22.12 | 1.56 |
| bf16 | `([torch.Size([8, 2048]), torch.Size([8]), None], {'use_interleaved': True})` | 21.84 | 6.24 | 3.50 | 34.99 | 22.19 | 1.58 |
| bf16 | `([torch.Size([8, 8192]), torch.Size([8]), None], {'use_interleaved': True})` | 22.04 | 6.44 | 3.42 | 36.02 | 22.28 | 1.62 |
| bf16 | `([torch.Size([64, 2048]), torch.Size([64]), None], {'use_interleaved': True})` | 22.16 | 6.24 | 3.55 | 34.97 | 22.52 | 1.55 |
| bf16 | `([torch.Size([64, 8192]), torch.Size([64]), None], {'use_interleaved': True})` | 23.68 | 6.24 | 3.79 | 33.53 | 22.68 | 1.48 |
| bf16 | `([torch.Size([512, 2048]), torch.Size([512]), None], {'use_interleaved': True})` | 25.68 | 6.28 | 4.09 | 29.62 | 22.25 | 1.33 |
| bf16 | `([torch.Size([512, 8192]), torch.Size([512]), None], {'use_interleaved': True})` | 38.56 | 7.48 | 5.16 | 30.63 | 22.12 | 1.38 |
| bf16 | `([torch.Size([4096, 2048]), torch.Size([4096]), None], {'use_interleaved': True})` | 63.60 | 10.60 | 6.00 | 56.59 | 22.23 | 2.55 |
| bf16 | `([torch.Size([4096, 8192]), torch.Size([4096]), None], {'use_interleaved': True})` | 190.4 | 30.40 | 6.26 | 174.4 | 22.96 | 7.60 |

#### `silu_mul_dynamic_tensorwise_quant`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'input': torch.Size([64, 4096]), 'output': torch.Size([64, 2048]), 'scale': torch.Size([1]), 'num_tokens_tensor': torch.Size([1]), 'expected_num_tokens': 64, 'intermediate_size': 2048}` | 75.48 | 8.64 | 8.74 | 71.67 | 22.31 | 3.21 |
| bf16 | `{'input': torch.Size([512, 4096]), 'output': torch.Size([512, 2048]), 'scale': torch.Size([1]), 'num_tokens_tensor': torch.Size([1]), 'expected_num_tokens': 512, 'intermediate_size': 2048}` | 74.18 | 9.56 | 7.76 | 71.25 | 22.17 | 3.21 |
| bf16 | `{'input': torch.Size([4096, 4096]), 'output': torch.Size([4096, 2048]), 'scale': torch.Size([1]), 'num_tokens_tensor': torch.Size([1]), 'expected_num_tokens': 4096, 'intermediate_size': 2048}` | 142.7 | 23.44 | 6.09 | 131.6 | 22.07 | 5.96 |
| bf16 | `{'input': torch.Size([128, 1024]), 'output': torch.Size([128, 512]), 'scale': torch.Size([1]), 'num_tokens_tensor': torch.Size([1]), 'expected_num_tokens': 128, 'intermediate_size': 512}` | 67.16 | 8.44 | 7.96 | 67.72 | 22.55 | 3.00 |
| bf16 | `{'input': torch.Size([1024, 2048]), 'output': torch.Size([1024, 1024]), 'scale': torch.Size([1]), 'num_tokens_tensor': torch.Size([1]), 'expected_num_tokens': 1024, 'intermediate_size': 1024}` | 69.08 | 9.68 | 7.14 | 70.90 | 22.33 | 3.17 |
| bf16 | `{'input': torch.Size([256, 4096]), 'output': torch.Size([256, 2048]), 'scale': torch.Size([1]), 'num_tokens_tensor': torch.Size([1]), 'expected_num_tokens': 256, 'intermediate_size': 2048}` | 70.00 | 8.96 | 7.81 | 72.96 | 22.22 | 3.28 |

#### `silu_mul_static_tensorwise_quant`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'input': torch.Size([1, 4096]), 'output': torch.Size([1, 2048]), 'scale': torch.Size([1]), 'num_tokens_tensor': torch.Size([1]), 'expected_num_tokens': 1, 'intermediate_size': 2048}` | 62.48 | 6.20 | 10.08 | 58.86 | 12.71 | 4.63 |
| bf16 | `{'input': torch.Size([8, 4096]), 'output': torch.Size([8, 2048]), 'scale': torch.Size([1]), 'num_tokens_tensor': torch.Size([1]), 'expected_num_tokens': 8, 'intermediate_size': 2048}` | 57.88 | 6.16 | 9.40 | 59.14 | 12.71 | 4.65 |
| bf16 | `{'input': torch.Size([64, 4096]), 'output': torch.Size([64, 2048]), 'scale': torch.Size([1]), 'num_tokens_tensor': torch.Size([1]), 'expected_num_tokens': 64, 'intermediate_size': 2048}` | 58.56 | 6.24 | 9.38 | 59.04 | 12.88 | 4.58 |
| bf16 | `{'input': torch.Size([512, 4096]), 'output': torch.Size([512, 2048]), 'scale': torch.Size([1]), 'num_tokens_tensor': torch.Size([1]), 'expected_num_tokens': 512, 'intermediate_size': 2048}` | 60.04 | 6.40 | 9.38 | 60.39 | 12.76 | 4.73 |
| bf16 | `{'input': torch.Size([4096, 4096]), 'output': torch.Size([4096, 2048]), 'scale': torch.Size([1]), 'num_tokens_tensor': torch.Size([1]), 'expected_num_tokens': 4096, 'intermediate_size': 2048}` | 107.5 | 14.96 | 7.19 | 96.59 | 12.71 | 7.60 |
| bf16 | `{'input': torch.Size([31, 4096]), 'output': torch.Size([31, 2048]), 'scale': torch.Size([1]), 'num_tokens_tensor': torch.Size([1]), 'expected_num_tokens': 31, 'intermediate_size': 2048}` | 58.34 | 6.20 | 9.41 | 58.59 | 12.90 | 4.54 |
| bf16 | `{'input': torch.Size([512, 2048]), 'output': torch.Size([512, 1024]), 'scale': torch.Size([1]), 'num_tokens_tensor': torch.Size([1]), 'expected_num_tokens': 512, 'intermediate_size': 1024}` | 58.44 | 6.24 | 9.37 | 60.82 | 12.94 | 4.70 |
| bf16 | `{'input': torch.Size([2048, 8192]), 'output': torch.Size([2048, 4096]), 'scale': torch.Size([1]), 'num_tokens_tensor': torch.Size([1]), 'expected_num_tokens': 2048, 'intermediate_size': 4096}` | 106.5 | 14.84 | 7.18 | 96.89 | 12.74 | 7.61 |

#### `softcap_inplace_logits`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | `[torch.Size([1, 4096]), 30.0]` | 10.04 | 6.24 | 1.61 | 10.83 | 7.87 | 1.38 |
| fp32 | `[torch.Size([1, 32000]), 30.0]` | 10.04 | 6.20 | 1.62 | 10.87 | 8.58 | 1.27 |
| fp32 | `[torch.Size([1, 128256]), 30.0]` | 10.40 | 6.24 | 1.67 | 13.65 | 7.97 | 1.71 |
| fp32 | `[torch.Size([8, 4096]), 30.0]` | 10.24 | 6.24 | 1.64 | 15.02 | 8.57 | 1.75 |
| fp32 | `[torch.Size([8, 32000]), 30.0]` | 10.44 | 6.32 | 1.65 | 16.67 | 8.25 | 2.02 |
| fp32 | `[torch.Size([8, 128256]), 30.0]` | 12.64 | 6.60 | 1.92 | 16.98 | 8.74 | 1.94 |
| fp32 | `[torch.Size([64, 4096]), 30.0]` | 10.76 | 6.32 | 1.70 | 10.88 | 7.90 | 1.38 |
| fp32 | `[torch.Size([64, 32000]), 30.0]` | 16.28 | 7.40 | 2.20 | 10.95 | 7.95 | 1.38 |
| fp32 | `[torch.Size([64, 128256]), 30.0]` | 40.08 | 16.00 | 2.51 | 31.50 | 10.57 | 2.98 |
| fp32 | `[torch.Size([512, 4096]), 30.0]` | 15.68 | 7.48 | 2.10 | 11.02 | 7.99 | 1.38 |
| fp32 | `[torch.Size([512, 32000]), 30.0]` | 66.28 | 26.22 | 2.53 | 57.77 | 22.02 | 2.62 |
| fp32 | `[torch.Size([512, 128256]), 30.0]` | 280.9 | 116.9 | 2.40 | 260.6 | 79.20 | 3.29 |
| fp32 | `[torch.Size([1, 17]), 30.0]` | 9.96 | 6.16 | 1.62 | 10.62 | 7.80 | 1.36 |
| fp32 | `[torch.Size([37, 1024]), 30.0]` | 10.08 | 6.24 | 1.62 | 10.93 | 7.96 | 1.37 |
| fp32 | `[torch.Size([4, 32000]), 30.0]` | 10.44 | 6.24 | 1.67 | 10.86 | 7.89 | 1.38 |

#### `softcap_out`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 4096]), 30.0]` | 12.24 | 6.20 | 1.97 | 16.15 | 10.32 | 1.56 |
| bf16 | `[torch.Size([1, 32000]), 30.0]` | 12.60 | 6.24 | 2.02 | 16.74 | 10.25 | 1.63 |
| bf16 | `[torch.Size([1, 128256]), 30.0]` | 12.80 | 6.16 | 2.08 | 16.87 | 10.31 | 1.64 |
| bf16 | `[torch.Size([8, 4096]), 30.0]` | 11.88 | 6.12 | 1.94 | 16.71 | 10.24 | 1.63 |
| bf16 | `[torch.Size([8, 32000]), 30.0]` | 12.92 | 6.28 | 2.06 | 16.63 | 10.23 | 1.63 |
| bf16 | `[torch.Size([8, 128256]), 30.0]` | 15.12 | 6.56 | 2.30 | 16.35 | 10.33 | 1.58 |
| bf16 | `[torch.Size([64, 4096]), 30.0]` | 13.24 | 6.28 | 2.11 | 16.35 | 10.26 | 1.59 |
| bf16 | `[torch.Size([64, 32000]), 30.0]` | 20.72 | 7.76 | 2.67 | 16.13 | 10.29 | 1.57 |
| bf16 | `[torch.Size([64, 128256]), 30.0]` | 47.32 | 20.28 | 2.33 | 41.36 | 11.46 | 3.61 |
| bf16 | `[torch.Size([512, 4096]), 30.0]` | 20.56 | 7.80 | 2.64 | 16.97 | 10.32 | 1.64 |
| bf16 | `[torch.Size([512, 32000]), 30.0]` | 79.52 | 35.44 | 2.24 | 73.10 | 20.07 | 3.64 |
| bf16 | `[torch.Size([512, 128256]), 30.0]` | 352.8 | 99.12 | 3.56 | 330.2 | 88.58 | 3.73 |
| bf16 | `[torch.Size([1, 17]), 30.0]` | 11.76 | 6.16 | 1.91 | 16.20 | 10.16 | 1.59 |
| bf16 | `[torch.Size([37, 1024]), 30.0]` | 12.28 | 6.12 | 2.01 | 16.57 | 10.38 | 1.60 |
| bf16 | `[torch.Size([4, 32000]), 30.0]` | 12.48 | 6.28 | 1.99 | 16.76 | 10.42 | 1.61 |

#### `state_passing`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([8, 16, 32, 8192]), torch.Size([8, 32, 16, 256]), None]` | 410.0 | 30.00 | 13.67 | 411.5 | 50.21 | 8.20 |
| bf16 | `[torch.Size([32, 4, 64, 8192]), torch.Size([32, 64, 4, 256]), None]` | 467.8 | 69.64 | 6.72 | 440.8 | 50.39 | 8.75 |
| bf16 | `[torch.Size([1, 1, 4, 16]), torch.Size([1, 4, 1, 8]), None]` | 17.96 | 6.16 | 2.92 | 38.30 | 23.00 | 1.67 |
| bf16 | `[torch.Size([2, 3, 8, 32]), torch.Size([2, 8, 3, 16]), torch.Size([2, 8, 32])]` | 55.48 | 6.76 | 8.21 | 93.61 | 23.17 | 4.04 |
| bf16 | `[torch.Size([3, 5, 16, 64]), torch.Size([3, 16, 5, 32]), None]` | 105.4 | 7.40 | 14.25 | 158.1 | 23.17 | 6.82 |

#### `state_scatter_with_mask`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | `[torch.Size([8, 512, 16, 128]), torch.Size([8, 8, 4, 16, 128]), torch.Size([8]), torch.Size([8])]` | 94.88 | 6.12 | 15.50 | 90.10 | 13.98 | 6.45 |
| fp32 | `[torch.Size([8, 512, 16, 128]), torch.Size([8, 64, 4, 16, 128]), torch.Size([64]), torch.Size([64])]` | 100.1 | 6.60 | 15.16 | 93.64 | 13.99 | 6.69 |
| fp32 | `[torch.Size([8, 512, 16, 128]), torch.Size([8, 256, 4, 16, 128]), torch.Size([256]), torch.Size([256])]` | 125.7 | 10.52 | 11.95 | 115.5 | 14.23 | 8.12 |

#### `step_a_q`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([512, 128, 128]), torch.Size([4, 32768, 32])], {'batch_info': None, 'full_K_per_head': 256})` | 26798 | 11.40 | 2350.74 | 29273 | 20.29 | 1442.82 |
| bf16 | `([torch.Size([1024, 128, 64]), torch.Size([2, 24576, 16])], {'batch_info': None, 'full_K_per_head': 192})` | 13162 | 11.16 | 1179.41 | 14845 | 19.55 | 759.31 |

#### `step_a_v`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([512, 128, 512]), torch.Size([4, 32, 512])], {'batch_info': None})` | 24464 | 18.16 | 1347.11 | 23556 | 16.24 | 1450.86 |
| bf16 | `([torch.Size([1024, 128, 512]), torch.Size([2, 16, 512])], {'batch_info': None})` | 10472 | 27.28 | 383.88 | 11844 | 22.96 | 515.84 |

#### `step_b_q`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([512, 128, 32]), torch.Size([4, 32, 512])], {'batch_info': None, 'base_output': torch.Size([512, 128, 512])})` | 29325 | 35.32 | 830.28 | 55436 | 33.28 | 1665.60 |
| bf16 | `([torch.Size([1024, 128, 16]), torch.Size([2, 16, 512])], {'batch_info': None, 'base_output': torch.Size([1024, 128, 512])})` | 14930 | 96.96 | 153.98 | 16680 | 94.39 | 176.71 |

#### `step_b_v`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([512, 128, 32]), torch.Size([4, 32768, 32])], {'batch_info': None, 'base_output': torch.Size([512, 128, 128]), 'qk_nope_head_dim': 128, 'v_head_dim': 128})` | 36614 | 16.66 | 2197.74 | 42123 | 19.19 | 2194.72 |
| bf16 | `([torch.Size([1024, 128, 16]), torch.Size([2, 24576, 16])], {'batch_info': None, 'base_output': torch.Size([1024, 128, 128]), 'qk_nope_head_dim': 64, 'v_head_dim': 128})` | 20491 | 28.72 | 713.48 | 20748 | 26.86 | 772.51 |

#### `store_cache_4d`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([4096, 64, 8, 128]), torch.Size([4096, 64, 8, 128]), torch.Size([1, 8, 128]), torch.Size([1, 8, 128]), torch.Size([1]), 64]` | 438.2 | 6.12 | 71.60 | 415.0 | 17.05 | 24.35 |
| bf16 | `[torch.Size([4096, 64, 8, 128]), torch.Size([4096, 64, 8, 128]), torch.Size([8, 8, 128]), torch.Size([8, 8, 128]), torch.Size([8]), 64]` | 437.1 | 6.24 | 70.05 | 416.2 | 16.73 | 24.88 |
| bf16 | `[torch.Size([4096, 64, 8, 128]), torch.Size([4096, 64, 8, 128]), torch.Size([64, 8, 128]), torch.Size([64, 8, 128]), torch.Size([64]), 64]` | 436.5 | 6.24 | 69.95 | 416.5 | 17.09 | 24.37 |
| bf16 | `[torch.Size([4096, 64, 8, 128]), torch.Size([4096, 64, 8, 128]), torch.Size([512, 8, 128]), torch.Size([512, 8, 128]), torch.Size([512]), 64]` | 440.9 | 6.40 | 68.90 | 420.1 | 16.90 | 24.86 |
| bf16 | `[torch.Size([4096, 64, 8, 128]), torch.Size([4096, 64, 8, 128]), torch.Size([4096, 8, 128]), torch.Size([4096, 8, 128]), torch.Size([4096]), 64]` | 471.8 | 11.96 | 39.45 | 450.5 | 16.74 | 26.91 |

#### `store_sf_interleaved`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| uint8 | `{'sf_in': torch.Size([1, 8, 4]), 'sf_out': torch.Size([256, 8, 32, 4, 4]), 'loc': torch.Size([1]), 'page_size': 128}` | 17.72 | 6.20 | 2.86 | 29.12 | 7.42 | 3.92 |
| uint8 | `{'sf_in': torch.Size([8, 8, 4]), 'sf_out': torch.Size([256, 8, 32, 4, 4]), 'loc': torch.Size([8]), 'page_size': 128}` | 19.44 | 6.04 | 3.22 | 29.12 | 6.63 | 4.39 |
| uint8 | `{'sf_in': torch.Size([64, 8, 4]), 'sf_out': torch.Size([256, 8, 32, 4, 4]), 'loc': torch.Size([64]), 'page_size': 128}` | 22.16 | 6.20 | 3.57 | 27.83 | 6.57 | 4.23 |
| uint8 | `{'sf_in': torch.Size([512, 8, 4]), 'sf_out': torch.Size([256, 8, 32, 4, 4]), 'loc': torch.Size([512]), 'page_size': 128}` | 22.64 | 6.44 | 3.52 | 28.14 | 8.27 | 3.40 |
| uint8 | `{'sf_in': torch.Size([4096, 8, 4]), 'sf_out': torch.Size([256, 8, 32, 4, 4]), 'loc': torch.Size([4096]), 'page_size': 128}` | 23.40 | 6.60 | 3.55 | 29.31 | 8.14 | 3.60 |
| uint8 | `{'sf_in': torch.Size([16384, 8, 4]), 'sf_out': torch.Size([256, 8, 32, 4, 4]), 'loc': torch.Size([16384]), 'page_size': 128}` | 26.24 | 8.36 | 3.14 | 29.38 | 8.25 | 3.56 |
| uint8 | `{'sf_in': torch.Size([37, 8, 4]), 'sf_out': torch.Size([256, 8, 32, 4, 4]), 'loc': torch.Size([37]), 'page_size': 128}` | 20.72 | 6.20 | 3.34 | 29.34 | 6.67 | 4.40 |

#### `swiglu_oai_mxfp8_quant`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'gate_up': torch.Size([1, 2048]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 68.20 | 6.20 | 11.00 | 99.87 | 10.03 | 9.96 |
| bf16 | `{'gate_up': torch.Size([1, 8192]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 62.60 | 6.20 | 10.10 | 95.89 | 10.36 | 9.26 |
| bf16 | `{'gate_up': torch.Size([1, 24576]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 63.36 | 6.20 | 10.22 | 95.45 | 10.41 | 9.17 |
| bf16 | `{'gate_up': torch.Size([8, 2048]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 61.68 | 6.20 | 9.95 | 96.19 | 10.33 | 9.31 |
| bf16 | `{'gate_up': torch.Size([8, 8192]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 62.36 | 6.24 | 9.99 | 96.02 | 10.27 | 9.35 |
| bf16 | `{'gate_up': torch.Size([8, 24576]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 71.52 | 6.20 | 11.54 | 93.94 | 18.72 | 5.02 |
| bf16 | `{'gate_up': torch.Size([64, 2048]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 72.76 | 6.20 | 11.74 | 98.32 | 10.32 | 9.52 |
| bf16 | `{'gate_up': torch.Size([64, 8192]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 72.36 | 6.28 | 11.52 | 96.06 | 10.39 | 9.24 |
| bf16 | `{'gate_up': torch.Size([64, 24576]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 69.40 | 6.32 | 10.98 | 97.77 | 10.32 | 9.47 |
| bf16 | `{'gate_up': torch.Size([512, 2048]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 70.96 | 6.28 | 11.30 | 95.12 | 10.19 | 9.33 |
| bf16 | `{'gate_up': torch.Size([512, 8192]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 86.76 | 8.96 | 9.68 | 93.58 | 10.27 | 9.11 |
| bf16 | `{'gate_up': torch.Size([512, 24576]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 165.6 | 14.96 | 11.07 | 150.3 | 11.36 | 13.23 |
| bf16 | `{'gate_up': torch.Size([4096, 2048]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 128.5 | 11.48 | 11.20 | 114.8 | 10.28 | 11.17 |
| bf16 | `{'gate_up': torch.Size([4096, 8192]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 351.2 | 27.56 | 12.74 | 337.1 | 25.08 | 13.44 |
| bf16 | `{'gate_up': torch.Size([4096, 24576]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 1054.0 | 72.72 | 14.49 | 1032.3 | 73.06 | 14.13 |
| bf16 | `{'gate_up': torch.Size([7, 256]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 71.34 | 6.12 | 11.66 | 99.79 | 10.43 | 9.57 |
| bf16 | `{'gate_up': torch.Size([333, 2048]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 80.56 | 6.28 | 12.83 | 97.21 | 10.21 | 9.52 |
| bf16 | `{'gate_up': torch.Size([256, 1024]), 'alpha': 1.702, 'beta': 1.0, 'limit': None}` | 77.80 | 6.24 | 12.47 | 95.68 | 10.26 | 9.32 |

#### `swiglu_oai_split`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 2048]), 1.702, 1.0, None, None]` | 17.20 | 6.08 | 2.83 | 31.69 | 9.73 | 3.26 |
| bf16 | `[torch.Size([1, 8192]), 1.702, 1.0, None, None]` | 17.12 | 6.16 | 2.78 | 32.39 | 9.84 | 3.29 |
| bf16 | `[torch.Size([1, 24576]), 1.702, 1.0, None, None]` | 17.76 | 6.20 | 2.86 | 31.94 | 9.73 | 3.28 |
| bf16 | `[torch.Size([8, 2048]), 1.702, 1.0, None, None]` | 20.24 | 6.16 | 3.29 | 32.37 | 9.66 | 3.35 |
| bf16 | `[torch.Size([8, 8192]), 1.702, 1.0, None, None]` | 21.08 | 6.20 | 3.40 | 32.34 | 9.72 | 3.33 |
| bf16 | `[torch.Size([8, 24576]), 1.702, 1.0, None, None]` | 21.12 | 6.12 | 3.45 | 32.61 | 9.71 | 3.36 |
| bf16 | `[torch.Size([64, 2048]), 1.702, 1.0, None, None]` | 20.60 | 6.24 | 3.30 | 32.61 | 9.69 | 3.37 |
| bf16 | `[torch.Size([64, 8192]), 1.702, 1.0, None, None]` | 23.00 | 6.12 | 3.76 | 32.07 | 9.77 | 3.28 |
| bf16 | `[torch.Size([64, 24576]), 1.702, 1.0, None, None]` | 31.12 | 6.28 | 4.96 | 33.57 | 9.87 | 3.40 |
| bf16 | `[torch.Size([512, 2048]), 1.702, 1.0, None, None]` | 26.40 | 6.20 | 4.26 | 34.51 | 9.91 | 3.48 |
| bf16 | `[torch.Size([512, 8192]), 1.702, 1.0, None, None]` | 41.36 | 6.76 | 6.12 | 34.51 | 9.92 | 3.48 |
| bf16 | `[torch.Size([512, 24576]), 1.702, 1.0, None, None]` | 79.76 | 11.60 | 6.88 | 70.52 | 9.86 | 7.15 |
| bf16 | `[torch.Size([4096, 2048]), 1.702, 1.0, None, None]` | 59.52 | 10.00 | 5.95 | 51.99 | 9.98 | 5.21 |
| bf16 | `[torch.Size([4096, 8192]), 1.702, 1.0, None, None]` | 185.2 | 22.72 | 8.15 | 172.9 | 19.57 | 8.83 |
| bf16 | `[torch.Size([4096, 24576]), 1.702, 1.0, None, None]` | 595.2 | 58.96 | 10.09 | 573.7 | 51.76 | 11.08 |

#### `timestep_embedding`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | `{'t': torch.Size([1]), 'dim': 256, 'flip_sin_to_cos': False, 'downscale_freq_shift': 0.0, 'scale': 1.0, 'max_period': 10000}` | 20.80 | 6.08 | 3.42 | 35.90 | 9.05 | 3.97 |
| fp32 | `{'t': torch.Size([1]), 'dim': 1024, 'flip_sin_to_cos': False, 'downscale_freq_shift': 0.0, 'scale': 1.0, 'max_period': 10000}` | 22.56 | 6.08 | 3.71 | 35.73 | 9.05 | 3.95 |
| fp32 | `{'t': torch.Size([8]), 'dim': 256, 'flip_sin_to_cos': False, 'downscale_freq_shift': 0.0, 'scale': 1.0, 'max_period': 10000}` | 23.48 | 6.08 | 3.86 | 35.60 | 8.94 | 3.98 |
| fp32 | `{'t': torch.Size([8]), 'dim': 1024, 'flip_sin_to_cos': False, 'downscale_freq_shift': 0.0, 'scale': 1.0, 'max_period': 10000}` | 25.40 | 6.08 | 4.18 | 36.09 | 9.10 | 3.97 |
| fp32 | `{'t': torch.Size([64]), 'dim': 256, 'flip_sin_to_cos': False, 'downscale_freq_shift': 0.0, 'scale': 1.0, 'max_period': 10000}` | 25.64 | 6.20 | 4.14 | 35.68 | 9.04 | 3.95 |
| fp32 | `{'t': torch.Size([64]), 'dim': 1024, 'flip_sin_to_cos': False, 'downscale_freq_shift': 0.0, 'scale': 1.0, 'max_period': 10000}` | 26.16 | 6.12 | 4.27 | 36.26 | 9.10 | 3.99 |
| fp32 | `{'t': torch.Size([512]), 'dim': 256, 'flip_sin_to_cos': False, 'downscale_freq_shift': 0.0, 'scale': 1.0, 'max_period': 10000}` | 26.32 | 6.28 | 4.19 | 36.24 | 9.07 | 3.99 |
| fp32 | `{'t': torch.Size([512]), 'dim': 1024, 'flip_sin_to_cos': False, 'downscale_freq_shift': 0.0, 'scale': 1.0, 'max_period': 10000}` | 28.96 | 6.24 | 4.64 | 35.75 | 9.12 | 3.92 |
| fp32 | `{'t': torch.Size([16]), 'dim': 320, 'flip_sin_to_cos': False, 'downscale_freq_shift': 0.0, 'scale': 1.0, 'max_period': 10000}` | 24.32 | 6.20 | 3.92 | 36.24 | 9.11 | 3.98 |
| fp32 | `{'t': torch.Size([256]), 'dim': 2048, 'flip_sin_to_cos': False, 'downscale_freq_shift': 0.0, 'scale': 1.0, 'max_period': 10000}` | 28.68 | 6.36 | 4.51 | 35.82 | 8.43 | 4.25 |
| fp32 | `{'t': torch.Size([2048]), 'dim': 512, 'flip_sin_to_cos': False, 'downscale_freq_shift': 0.0, 'scale': 1.0, 'max_period': 10000}` | 29.76 | 6.56 | 4.54 | 35.81 | 9.18 | 3.90 |

#### `tiny_k_gemm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 128]), torch.Size([1536, 128]), torch.bfloat16]` | 14.72 | 6.08 | 2.42 | 24.45 | 13.15 | 1.86 |
| bf16 | `[torch.Size([1, 128]), torch.Size([3072, 128]), torch.bfloat16]` | 14.88 | 6.12 | 2.43 | 24.35 | 13.17 | 1.85 |
| bf16 | `[torch.Size([2, 128]), torch.Size([1536, 128]), torch.bfloat16]` | 14.56 | 6.12 | 2.38 | 24.37 | 13.19 | 1.85 |
| bf16 | `[torch.Size([2, 128]), torch.Size([3072, 128]), torch.bfloat16]` | 14.84 | 6.20 | 2.39 | 24.79 | 13.27 | 1.87 |
| bf16 | `[torch.Size([4, 128]), torch.Size([1536, 128]), torch.bfloat16]` | 14.48 | 6.20 | 2.34 | 24.84 | 13.32 | 1.87 |
| bf16 | `[torch.Size([4, 128]), torch.Size([3072, 128]), torch.bfloat16]` | 15.12 | 6.24 | 2.42 | 24.51 | 13.21 | 1.86 |
| bf16 | `[torch.Size([8, 128]), torch.Size([1536, 128]), torch.bfloat16]` | 14.76 | 6.24 | 2.37 | 24.88 | 13.28 | 1.87 |
| bf16 | `[torch.Size([8, 128]), torch.Size([3072, 128]), torch.bfloat16]` | 15.16 | 6.24 | 2.43 | 24.20 | 13.35 | 1.81 |
| bf16 | `[torch.Size([16, 128]), torch.Size([1536, 128]), torch.bfloat16]` | 14.76 | 6.24 | 2.37 | 24.18 | 13.09 | 1.85 |
| bf16 | `[torch.Size([16, 128]), torch.Size([3072, 128]), torch.bfloat16]` | 15.20 | 6.24 | 2.44 | 24.23 | 13.24 | 1.83 |

#### `tiny_n_gemm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 7168]), torch.Size([512, 7168]), torch.bfloat16]` | 30.28 | 8.20 | 3.69 | 87.64 | 12.84 | 6.82 |
| bf16 | `[torch.Size([1, 7168]), torch.Size([1536, 7168]), torch.bfloat16]` | 43.36 | 12.56 | 3.45 | 34.62 | 12.77 | 2.71 |
| bf16 | `[torch.Size([2, 7168]), torch.Size([512, 7168]), torch.bfloat16]` | 30.32 | 13.40 | 2.26 | 25.71 | 28.88 | 0.89 |
| bf16 | `[torch.Size([2, 7168]), torch.Size([1536, 7168]), torch.bfloat16]` | 41.24 | 13.80 | 2.99 | 35.46 | 28.53 | 1.24 |
| bf16 | `[torch.Size([4, 7168]), torch.Size([512, 7168]), torch.bfloat16]` | 29.48 | 13.24 | 2.23 | 25.36 | 28.79 | 0.88 |
| bf16 | `[torch.Size([4, 7168]), torch.Size([1536, 7168]), torch.bfloat16]` | 42.44 | 13.72 | 3.09 | 34.61 | 28.51 | 1.21 |
| bf16 | `[torch.Size([8, 7168]), torch.Size([512, 7168]), torch.bfloat16]` | 31.56 | 14.52 | 2.17 | 25.46 | 28.46 | 0.89 |
| bf16 | `[torch.Size([8, 7168]), torch.Size([1536, 7168]), torch.bfloat16]` | 40.96 | 14.52 | 2.82 | 35.00 | 28.64 | 1.22 |
| bf16 | `[torch.Size([16, 7168]), torch.Size([512, 7168]), torch.bfloat16]` | 31.96 | 14.88 | 2.15 | 25.40 | 28.82 | 0.88 |
| bf16 | `[torch.Size([16, 7168]), torch.Size([1536, 7168]), torch.bfloat16]` | 40.40 | 15.04 | 2.69 | 34.60 | 28.57 | 1.21 |

#### `tma_align_input_scale`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 56])]` | 4.88 | 4.88 | 1.00 | 0.05 | 0.08 | 0.68 |
| bf16 | `[torch.Size([8, 56])]` | 4.84 | 4.84 | 1.00 | 0.05 | 0.08 | 0.62 |
| bf16 | `[torch.Size([64, 56])]` | 4.84 | 4.84 | 1.00 | 0.05 | 0.08 | 0.62 |
| bf16 | `[torch.Size([512, 56])]` | 4.84 | 4.84 | 1.00 | 0.05 | 0.08 | 0.57 |
| bf16 | `[torch.Size([4096, 56])]` | 4.84 | 4.84 | 1.00 | 0.05 | 0.08 | 0.62 |
| bf16 | `[torch.Size([16384, 56])]` | 4.84 | 4.84 | 1.00 | 0.05 | 0.08 | 0.61 |

#### `to_mxfp8`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'x': torch.Size([1, 1024])}` | 36.04 | 6.24 | 5.78 | 69.21 | 13.07 | 5.30 |
| bf16 | `{'x': torch.Size([1, 4096])}` | 45.12 | 6.04 | 7.47 | 69.68 | 13.08 | 5.33 |
| bf16 | `{'x': torch.Size([1, 8192])}` | 46.16 | 6.20 | 7.45 | 68.62 | 13.03 | 5.26 |
| bf16 | `{'x': torch.Size([8, 1024])}` | 46.04 | 6.20 | 7.43 | 69.47 | 13.25 | 5.24 |
| bf16 | `{'x': torch.Size([8, 4096])}` | 45.70 | 6.20 | 7.37 | 71.23 | 13.26 | 5.37 |
| bf16 | `{'x': torch.Size([8, 8192])}` | 46.04 | 6.16 | 7.47 | 70.45 | 13.15 | 5.36 |
| bf16 | `{'x': torch.Size([64, 1024])}` | 46.56 | 6.20 | 7.51 | 70.01 | 13.29 | 5.27 |
| bf16 | `{'x': torch.Size([64, 4096])}` | 45.92 | 6.20 | 7.41 | 69.94 | 13.24 | 5.28 |
| bf16 | `{'x': torch.Size([64, 8192])}` | 45.00 | 6.20 | 7.26 | 70.51 | 13.15 | 5.36 |
| bf16 | `{'x': torch.Size([512, 1024])}` | 45.20 | 6.16 | 7.34 | 72.28 | 13.25 | 5.46 |
| bf16 | `{'x': torch.Size([512, 4096])}` | 59.84 | 6.60 | 9.07 | 71.04 | 13.40 | 5.30 |
| bf16 | `{'x': torch.Size([512, 8192])}` | 76.64 | 8.92 | 8.59 | 70.88 | 13.23 | 5.36 |
| bf16 | `{'x': torch.Size([4096, 1024])}` | 76.56 | 8.96 | 8.54 | 70.61 | 13.20 | 5.35 |
| bf16 | `{'x': torch.Size([4096, 4096])}` | 197.5 | 21.24 | 9.30 | 189.4 | 16.88 | 11.22 |
| bf16 | `{'x': torch.Size([4096, 8192])}` | 372.8 | 36.52 | 10.21 | 360.5 | 31.40 | 11.48 |
| bf16 | `{'x': torch.Size([1, 128])}` | 45.88 | 6.20 | 7.40 | 70.05 | 13.13 | 5.33 |
| bf16 | `{'x': torch.Size([37, 512])}` | 51.92 | 6.24 | 8.32 | 71.63 | 13.31 | 5.38 |

#### `top_k_renorm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | `{'probs': torch.Size([1, 111]), 'top_k': 1}` | 42.16 | 6.24 | 6.76 | 56.72 | 11.07 | 5.12 |
| fp32 | `{'probs': torch.Size([7, 111]), 'top_k': 10}` | 44.72 | 6.24 | 7.17 | 46.72 | 11.08 | 4.22 |
| fp32 | `{'probs': torch.Size([8, 32000]), 'top_k': 100}` | 239.2 | 13.32 | 17.95 | 228.2 | 27.81 | 8.21 |
| fp32 | `{'probs': torch.Size([32, 128256]), 'top_k': 500}` | 411.5 | 20.68 | 19.90 | 382.8 | 29.37 | 13.03 |
| fp32 | `{'probs': torch.Size([4, 4096]), 'top_k': 4096}` | 60.76 | 6.20 | 9.80 | 68.78 | 11.65 | 5.90 |
| fp32 | `{'probs': torch.Size([16, 4096]), 'top_k': 64}` | 61.76 | 9.16 | 6.74 | 68.70 | 11.55 | 5.95 |
| fp32 | `{'probs': torch.Size([64, 32000]), 'top_k': 32}` | 277.4 | 17.24 | 16.09 | 259.8 | 29.01 | 8.96 |
| fp32 | `{'probs': torch.Size([2, 7]), 'top_k': 7}` | 32.12 | 6.08 | 5.28 | 65.79 | 11.53 | 5.71 |

#### `top_p_renorm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | `[torch.Size([1, 32000]), 0.9]` | 91.04 | 48.56 | 1.87 | 80.29 | 44.82 | 1.79 |
| fp32 | `[torch.Size([1, 131072]), 0.9]` | 112.0 | 165.3 | 0.68 | 101.2 | 159.6 | 0.63 |
| fp32 | `[torch.Size([8, 32000]), 0.9]` | 320.2 | 59.28 | 5.40 | 308.5 | 56.08 | 5.50 |
| fp32 | `[torch.Size([8, 131072]), 0.9]` | 707.1 | 200.4 | 3.53 | 693.0 | 196.8 | 3.52 |
| fp32 | `[torch.Size([64, 32000]), 0.9]` | 363.9 | 68.12 | 5.34 | 343.2 | 64.05 | 5.36 |
| fp32 | `[torch.Size([64, 131072]), 0.9]` | 986.3 | 229.2 | 4.30 | 973.3 | 222.0 | 4.38 |
| fp32 | `[torch.Size([256, 32000]), 0.9]` | 1043.4 | 75.36 | 13.85 | 1019.5 | 66.97 | 15.22 |
| fp32 | `[torch.Size([256, 131072]), 0.9]` | 4058.4 | 402.2 | 10.09 | 4038.9 | 354.4 | 11.40 |

#### `topk_sigmoid`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 8]), torch.Size([1, 8]), torch.Size([1, 256])], {'renormalize': True, 'routed_scaling_factor': 2.5})` | 34.36 | 6.16 | 5.58 | 35.02 | 11.79 | 2.97 |
| bf16 | `([torch.Size([8, 8]), torch.Size([8, 8]), torch.Size([8, 256])], {'renormalize': True, 'routed_scaling_factor': 2.5})` | 37.80 | 6.08 | 6.22 | 37.69 | 11.91 | 3.16 |
| bf16 | `([torch.Size([64, 8]), torch.Size([64, 8]), torch.Size([64, 256])], {'renormalize': True, 'routed_scaling_factor': 2.5})` | 39.56 | 6.16 | 6.42 | 36.73 | 11.95 | 3.07 |
| bf16 | `([torch.Size([512, 8]), torch.Size([512, 8]), torch.Size([512, 256])], {'renormalize': True, 'routed_scaling_factor': 2.5})` | 45.72 | 6.24 | 7.33 | 39.87 | 11.89 | 3.35 |
| bf16 | `([torch.Size([4096, 8]), torch.Size([4096, 8]), torch.Size([4096, 256])], {'renormalize': True, 'routed_scaling_factor': 2.5})` | 97.30 | 7.60 | 12.80 | 91.63 | 12.06 | 7.60 |

#### `topk_softmax`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 8]), torch.Size([1, 8]), torch.Size([1, 256])], {'renormalize': True})` | 32.96 | 8.36 | 3.94 | 31.14 | 12.90 | 2.41 |
| bf16 | `([torch.Size([8, 8]), torch.Size([8, 8]), torch.Size([8, 256])], {'renormalize': True})` | 34.12 | 8.32 | 4.10 | 33.43 | 13.29 | 2.52 |
| bf16 | `([torch.Size([64, 8]), torch.Size([64, 8]), torch.Size([64, 256])], {'renormalize': True})` | 36.88 | 9.00 | 4.10 | 31.88 | 13.24 | 2.41 |
| bf16 | `([torch.Size([512, 8]), torch.Size([512, 8]), torch.Size([512, 256])], {'renormalize': True})` | 41.92 | 9.20 | 4.56 | 36.89 | 13.40 | 2.75 |
| bf16 | `([torch.Size([4096, 8]), torch.Size([4096, 8]), torch.Size([4096, 256])], {'renormalize': True})` | 88.20 | 11.64 | 7.58 | 82.68 | 13.19 | 6.27 |

#### `triton_scaled_mm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp8 | `{'input': torch.Size([1, 4096]), 'weight': torch.Size([4096, 4096]), 'scale_a': torch.Size([1, 1]), 'scale_b': torch.Size([4096, 1]), 'out_dtype': torch.float16}` | 72.56 | 24.96 | 2.91 | 60.61 | 28.01 | 2.16 |
| fp8 | `{'input': torch.Size([1, 4096]), 'weight': torch.Size([4096, 7168]), 'scale_a': torch.Size([1, 1]), 'scale_b': torch.Size([7168, 1]), 'out_dtype': torch.float16}` | 120.8 | 30.80 | 3.92 | 88.18 | 28.68 | 3.07 |
| fp8 | `{'input': torch.Size([8, 4096]), 'weight': torch.Size([4096, 4096]), 'scale_a': torch.Size([8, 1]), 'scale_b': torch.Size([4096, 1]), 'out_dtype': torch.float16}` | 81.24 | 62.00 | 1.31 | 63.16 | 56.67 | 1.11 |
| fp8 | `{'input': torch.Size([8, 4096]), 'weight': torch.Size([4096, 7168]), 'scale_a': torch.Size([8, 1]), 'scale_b': torch.Size([7168, 1]), 'out_dtype': torch.float16}` | 119.4 | 68.72 | 1.74 | 87.28 | 63.73 | 1.37 |
| fp8 | `{'input': torch.Size([64, 4096]), 'weight': torch.Size([4096, 4096]), 'scale_a': torch.Size([64, 1]), 'scale_b': torch.Size([4096, 1]), 'out_dtype': torch.float16}` | 90.92 | 72.36 | 1.26 | 71.65 | 67.39 | 1.06 |
| fp8 | `{'input': torch.Size([64, 4096]), 'weight': torch.Size([4096, 7168]), 'scale_a': torch.Size([64, 1]), 'scale_b': torch.Size([7168, 1]), 'out_dtype': torch.float16}` | 135.2 | 73.60 | 1.84 | 99.80 | 67.58 | 1.48 |
| fp8 | `{'input': torch.Size([512, 4096]), 'weight': torch.Size([4096, 4096]), 'scale_a': torch.Size([512, 1]), 'scale_b': torch.Size([4096, 1]), 'out_dtype': torch.float16}` | 202.7 | 91.84 | 2.21 | 171.7 | 84.07 | 2.04 |
| fp8 | `{'input': torch.Size([512, 4096]), 'weight': torch.Size([4096, 7168]), 'scale_a': torch.Size([512, 1]), 'scale_b': torch.Size([7168, 1]), 'out_dtype': torch.float16}` | 331.6 | 100.6 | 3.30 | 281.1 | 89.98 | 3.12 |
| fp8 | `{'input': torch.Size([4096, 4096]), 'weight': torch.Size([4096, 4096]), 'scale_a': torch.Size([4096, 1]), 'scale_b': torch.Size([4096, 1]), 'out_dtype': torch.float16}` | 1069.4 | 216.8 | 4.93 | 1029.3 | 188.6 | 5.46 |
| fp8 | `{'input': torch.Size([4096, 4096]), 'weight': torch.Size([4096, 7168]), 'scale_a': torch.Size([4096, 1]), 'scale_b': torch.Size([7168, 1]), 'out_dtype': torch.float16}` | 1818.9 | 364.9 | 4.98 | 1810.5 | 334.9 | 5.41 |
| fp8 | `{'input': torch.Size([32, 32]), 'weight': torch.Size([32, 32]), 'scale_a': torch.Size([32, 1]), 'scale_b': torch.Size([32, 1]), 'out_dtype': torch.float16}` | 21.00 | 18.70 | 1.12 | 38.18 | 42.68 | 0.89 |
| fp8 | `{'input': torch.Size([17, 64]), 'weight': torch.Size([64, 96]), 'scale_a': torch.Size([17, 1]), 'scale_b': torch.Size([96, 1]), 'out_dtype': torch.float16}` | 22.96 | 18.92 | 1.21 | 35.95 | 42.51 | 0.85 |

#### `triton_sparse_mla_fwd`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp8 | `{'q_nope': torch.Size([1, 16, 512]), 'q_rope': torch.Size([1, 16, 64]), 'kv': torch.Size([8192, 1, 576]), 'indices': torch.Size([1, 1, 128]), 'sm_scale': 0.041666666666666664, 'd_v': 512}` | 99.88 | 28.80 | 3.47 | 306.7 | 52.49 | 5.84 |
| fp8 | `{'q_nope': torch.Size([1, 16, 512]), 'q_rope': torch.Size([1, 16, 64]), 'kv': torch.Size([8192, 1, 576]), 'indices': torch.Size([1, 1, 512]), 'sm_scale': 0.041666666666666664, 'd_v': 512}` | 103.5 | 38.48 | 2.69 | 127.2 | 60.97 | 2.09 |
| fp8 | `{'q_nope': torch.Size([1, 16, 512]), 'q_rope': torch.Size([1, 16, 64]), 'kv': torch.Size([8192, 1, 576]), 'indices': torch.Size([1, 1, 2048]), 'sm_scale': 0.041666666666666664, 'd_v': 512}` | 103.3 | 37.52 | 2.75 | 124.6 | 60.48 | 2.06 |
| fp8 | `{'q_nope': torch.Size([16, 16, 512]), 'q_rope': torch.Size([16, 16, 64]), 'kv': torch.Size([8192, 1, 576]), 'indices': torch.Size([16, 1, 128]), 'sm_scale': 0.041666666666666664, 'd_v': 512}` | 103.2 | 28.40 | 3.63 | 123.0 | 52.16 | 2.36 |
| fp8 | `{'q_nope': torch.Size([16, 16, 512]), 'q_rope': torch.Size([16, 16, 64]), 'kv': torch.Size([8192, 1, 576]), 'indices': torch.Size([16, 1, 512]), 'sm_scale': 0.041666666666666664, 'd_v': 512}` | 91.76 | 33.48 | 2.74 | 120.7 | 60.18 | 2.01 |
| fp8 | `{'q_nope': torch.Size([16, 16, 512]), 'q_rope': torch.Size([16, 16, 64]), 'kv': torch.Size([8192, 1, 576]), 'indices': torch.Size([16, 1, 2048]), 'sm_scale': 0.041666666666666664, 'd_v': 512}` | 123.9 | 38.32 | 3.23 | 123.5 | 60.38 | 2.05 |
| fp8 | `{'q_nope': torch.Size([128, 16, 512]), 'q_rope': torch.Size([128, 16, 64]), 'kv': torch.Size([8192, 1, 576]), 'indices': torch.Size([128, 1, 128]), 'sm_scale': 0.041666666666666664, 'd_v': 512}` | 97.56 | 24.84 | 3.93 | 126.7 | 52.62 | 2.41 |
| fp8 | `{'q_nope': torch.Size([128, 16, 512]), 'q_rope': torch.Size([128, 16, 64]), 'kv': torch.Size([8192, 1, 576]), 'indices': torch.Size([128, 1, 512]), 'sm_scale': 0.041666666666666664, 'd_v': 512}` | 165.0 | 36.28 | 4.55 | 151.5 | 61.00 | 2.48 |
| fp8 | `{'q_nope': torch.Size([128, 16, 512]), 'q_rope': torch.Size([128, 16, 64]), 'kv': torch.Size([8192, 1, 576]), 'indices': torch.Size([128, 1, 2048]), 'sm_scale': 0.041666666666666664, 'd_v': 512}` | 544.6 | 78.16 | 6.97 | 527.1 | 73.57 | 7.16 |
| fp8 | `{'q_nope': torch.Size([4, 16, 512]), 'q_rope': torch.Size([4, 16, 64]), 'kv': torch.Size([8192, 1, 576]), 'indices': torch.Size([4, 1, 64]), 'sm_scale': 0.041666666666666664, 'd_v': 512}` | 104.6 | 29.44 | 3.55 | 121.6 | 52.26 | 2.33 |
| fp8 | `{'q_nope': torch.Size([64, 16, 512]), 'q_rope': torch.Size([64, 16, 64]), 'kv': torch.Size([8192, 1, 576]), 'indices': torch.Size([64, 1, 256]), 'sm_scale': 0.041666666666666664, 'd_v': 512}` | 95.44 | 27.24 | 3.50 | 125.2 | 52.23 | 2.40 |
| fp8 | `{'q_nope': torch.Size([32, 16, 512]), 'q_rope': torch.Size([32, 16, 64]), 'kv': torch.Size([8192, 1, 576]), 'indices': torch.Size([32, 1, 128]), 'sm_scale': 0.041666666666666664, 'd_v': 512}` | 101.4 | 28.08 | 3.61 | 126.4 | 51.81 | 2.44 |

#### `unpad_draft_extend_output`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 8, 16, 128]), torch.Size([2]), torch.Size([1]), 6]` | 33.00 | 6.24 | 5.29 | 32.32 | 14.41 | 2.24 |
| bf16 | `[torch.Size([8, 8, 16, 128]), torch.Size([9]), torch.Size([8]), 21]` | 241.8 | 6.20 | 39.00 | 234.5 | 13.70 | 17.12 |
| bf16 | `[torch.Size([64, 8, 16, 128]), torch.Size([65]), torch.Size([64]), 257]` | 1902.7 | 6.32 | 301.06 | 1875.0 | 14.50 | 129.34 |
| bf16 | `[torch.Size([256, 8, 16, 128]), torch.Size([257]), torch.Size([256]), 1106]` | 7666.6 | 6.96 | 1101.53 | 7404.0 | 13.64 | 542.89 |
| bf16 | `[torch.Size([1024, 8, 16, 128]), torch.Size([1025]), torch.Size([1024]), 4581]` | 30588 | 13.68 | 2235.96 | 29239 | 14.09 | 2075.05 |

#### `vocab_parallel_embedding`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1]), torch.Size([4072, 2048]), 1000, 5000, 8, 20000, 20064]` | 50.94 | 6.20 | 8.21 | 70.99 | 14.42 | 4.92 |
| bf16 | `[torch.Size([1]), torch.Size([4072, 7168]), 1000, 5000, 8, 20000, 20064]` | 48.48 | 6.20 | 7.82 | 69.28 | 14.82 | 4.68 |
| bf16 | `[torch.Size([8]), torch.Size([4072, 2048]), 1000, 5000, 8, 20000, 20064]` | 40.12 | 6.20 | 6.47 | 72.16 | 15.02 | 4.80 |
| bf16 | `[torch.Size([8]), torch.Size([4072, 7168]), 1000, 5000, 8, 20000, 20064]` | 41.28 | 6.20 | 6.66 | 71.95 | 14.58 | 4.93 |
| bf16 | `[torch.Size([64]), torch.Size([4072, 2048]), 1000, 5000, 8, 20000, 20064]` | 41.60 | 6.24 | 6.67 | 71.13 | 14.58 | 4.88 |
| bf16 | `[torch.Size([64]), torch.Size([4072, 7168]), 1000, 5000, 8, 20000, 20064]` | 42.76 | 6.28 | 6.81 | 72.59 | 14.65 | 4.96 |
| bf16 | `[torch.Size([512]), torch.Size([4072, 2048]), 1000, 5000, 8, 20000, 20064]` | 48.76 | 6.36 | 7.67 | 73.03 | 14.74 | 4.95 |
| bf16 | `[torch.Size([512]), torch.Size([4072, 7168]), 1000, 5000, 8, 20000, 20064]` | 53.76 | 6.92 | 7.77 | 71.08 | 14.69 | 4.84 |
| bf16 | `[torch.Size([4096]), torch.Size([4072, 2048]), 1000, 5000, 8, 20000, 20064]` | 70.46 | 9.00 | 7.83 | 71.21 | 14.62 | 4.87 |
| bf16 | `[torch.Size([4096]), torch.Size([4072, 7168]), 1000, 5000, 8, 20000, 20064]` | 85.40 | 25.44 | 3.36 | 73.58 | 14.72 | 5.00 |

#### `w8a8_block_fp8_matmul`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'A': torch.Size([1, 4096]), 'B': torch.Size([1024, 4096]), 'As': torch.Size([1, 32]), 'Bs': torch.Size([8, 32]), 'block_size': [128, 128], 'output_dtype': torch.bfloat16}` | 7454.0 | 15.36 | 485.29 | 6734.5 | 29.11 | 231.34 |
| bf16 | `{'A': torch.Size([1, 4096]), 'B': torch.Size([4096, 4096]), 'As': torch.Size([1, 32]), 'Bs': torch.Size([32, 32]), 'block_size': [128, 128], 'output_dtype': torch.bfloat16}` | 26778 | 33.40 | 801.72 | 26563 | 32.22 | 824.37 |
| bf16 | `{'A': torch.Size([1, 4096]), 'B': torch.Size([7168, 4096]), 'As': torch.Size([1, 32]), 'Bs': torch.Size([56, 32]), 'block_size': [128, 128], 'output_dtype': torch.bfloat16}` | 47266 | 52.60 | 898.58 | 46338 | 50.41 | 919.15 |
| bf16 | `{'A': torch.Size([8, 4096]), 'B': torch.Size([1024, 4096]), 'As': torch.Size([8, 32]), 'Bs': torch.Size([8, 32]), 'block_size': [128, 128], 'output_dtype': torch.bfloat16}` | 6810.3 | 21.24 | 320.64 | 6764.4 | 45.34 | 149.21 |
| bf16 | `{'A': torch.Size([8, 4096]), 'B': torch.Size([4096, 4096]), 'As': torch.Size([8, 32]), 'Bs': torch.Size([32, 32]), 'block_size': [128, 128], 'output_dtype': torch.bfloat16}` | 26770 | 47.84 | 559.57 | 27042 | 44.26 | 610.94 |
| bf16 | `{'A': torch.Size([8, 4096]), 'B': torch.Size([7168, 4096]), 'As': torch.Size([8, 32]), 'Bs': torch.Size([56, 32]), 'block_size': [128, 128], 'output_dtype': torch.bfloat16}` | 54562 | 61.56 | 886.33 | 47167 | 52.48 | 898.83 |
| bf16 | `{'A': torch.Size([64, 4096]), 'B': torch.Size([1024, 4096]), 'As': torch.Size([64, 32]), 'Bs': torch.Size([8, 32]), 'block_size': [128, 128], 'output_dtype': torch.bfloat16}` | 7701.4 | 25.20 | 305.61 | 6779.0 | 47.22 | 143.56 |
| bf16 | `{'A': torch.Size([64, 4096]), 'B': torch.Size([4096, 4096]), 'As': torch.Size([64, 32]), 'Bs': torch.Size([32, 32]), 'block_size': [128, 128], 'output_dtype': torch.bfloat16}` | 27095 | 63.00 | 430.08 | 27143 | 58.27 | 465.82 |
| bf16 | `{'A': torch.Size([64, 4096]), 'B': torch.Size([7168, 4096]), 'As': torch.Size([64, 32]), 'Bs': torch.Size([56, 32]), 'block_size': [128, 128], 'output_dtype': torch.bfloat16}` | 52097 | 77.96 | 668.26 | 47814 | 68.52 | 697.80 |
| bf16 | `{'A': torch.Size([512, 4096]), 'B': torch.Size([1024, 4096]), 'As': torch.Size([512, 32]), 'Bs': torch.Size([8, 32]), 'block_size': [128, 128], 'output_dtype': torch.bfloat16}` | 8008.3 | 67.04 | 119.45 | 6810.2 | 65.00 | 104.76 |
| bf16 | `{'A': torch.Size([512, 4096]), 'B': torch.Size([4096, 4096]), 'As': torch.Size([512, 32]), 'Bs': torch.Size([32, 32]), 'block_size': [128, 128], 'output_dtype': torch.bfloat16}` | 31015 | 81.32 | 381.38 | 27672 | 74.85 | 369.68 |
| bf16 | `{'A': torch.Size([512, 4096]), 'B': torch.Size([7168, 4096]), 'As': torch.Size([512, 32]), 'Bs': torch.Size([56, 32]), 'block_size': [128, 128], 'output_dtype': torch.bfloat16}` | 47815 | 104.9 | 455.73 | 47656 | 96.21 | 495.31 |
| bf16 | `{'A': torch.Size([4096, 4096]), 'B': torch.Size([1024, 4096]), 'As': torch.Size([4096, 32]), 'Bs': torch.Size([8, 32]), 'block_size': [128, 128], 'output_dtype': torch.bfloat16}` | 6877.7 | 95.24 | 72.21 | 6704.1 | 90.58 | 74.02 |
| bf16 | `{'A': torch.Size([4096, 4096]), 'B': torch.Size([4096, 4096]), 'As': torch.Size([4096, 32]), 'Bs': torch.Size([32, 32]), 'block_size': [128, 128], 'output_dtype': torch.bfloat16}` | 26886 | 295.2 | 91.09 | 26785 | 303.6 | 88.23 |
| bf16 | `{'A': torch.Size([4096, 4096]), 'B': torch.Size([7168, 4096]), 'As': torch.Size([4096, 32]), 'Bs': torch.Size([56, 32]), 'block_size': [128, 128], 'output_dtype': torch.bfloat16}` | 53735 | 499.3 | 107.62 | 47034 | 512.3 | 91.81 |
| bf16 | `{'A': torch.Size([7, 512]), 'B': torch.Size([256, 512]), 'As': torch.Size([7, 4]), 'Bs': torch.Size([2, 4]), 'block_size': [128, 128], 'output_dtype': torch.bfloat16}` | 235.1 | 10.24 | 22.96 | 237.5 | 31.11 | 7.63 |
| bf16 | `{'A': torch.Size([64, 512]), 'B': torch.Size([1024, 512]), 'As': torch.Size([64, 4]), 'Bs': torch.Size([8, 4]), 'block_size': [128, 128], 'output_dtype': torch.bfloat16}` | 941.4 | 17.08 | 55.12 | 877.3 | 31.20 | 28.12 |
| bf16 | `{'A': torch.Size([256, 4096]), 'B': torch.Size([1024, 4096]), 'As': torch.Size([256, 32]), 'Bs': torch.Size([8, 32]), 'block_size': [128, 128], 'output_dtype': torch.bfloat16}` | 7939.5 | 52.72 | 150.60 | 6751.7 | 52.20 | 129.34 |

#### `w8a8_block_int8_matmul`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `[torch.Size([1, 4096]), torch.Size([1024, 4096]), torch.Size([1, 32]), torch.Size([8, 32]), [128, 128], torch.bfloat16]` | 7238.1 | 30.68 | 235.92 | 6772.4 | 19.90 | 340.39 |
| bf16 | `[torch.Size([1, 4096]), torch.Size([4096, 4096]), torch.Size([1, 32]), torch.Size([32, 32]), [128, 128], torch.bfloat16]` | 26739 | 32.56 | 821.22 | 26544 | 19.61 | 1353.61 |
| bf16 | `[torch.Size([1, 4096]), torch.Size([7168, 4096]), torch.Size([1, 32]), torch.Size([56, 32]), [128, 128], torch.bfloat16]` | 46578 | 33.88 | 1374.80 | 46386 | 19.62 | 2363.99 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([1024, 4096]), torch.Size([8, 32]), torch.Size([8, 32]), [128, 128], torch.bfloat16]` | 8326.7 | 30.56 | 272.47 | 6821.8 | 19.55 | 348.94 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([4096, 4096]), torch.Size([8, 32]), torch.Size([32, 32]), [128, 128], torch.bfloat16]` | 26830 | 34.16 | 785.42 | 26915 | 20.03 | 1343.91 |
| bf16 | `[torch.Size([8, 4096]), torch.Size([7168, 4096]), torch.Size([8, 32]), torch.Size([56, 32]), [128, 128], torch.bfloat16]` | 46607 | 35.20 | 1324.06 | 46745 | 19.47 | 2401.23 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([1024, 4096]), torch.Size([64, 32]), torch.Size([8, 32]), [128, 128], torch.bfloat16]` | 7763.0 | 41.00 | 189.34 | 6912.7 | 28.75 | 240.42 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([4096, 4096]), torch.Size([64, 32]), torch.Size([32, 32]), [128, 128], torch.bfloat16]` | 27276 | 44.88 | 607.75 | 27144 | 29.21 | 929.39 |
| bf16 | `[torch.Size([64, 4096]), torch.Size([7168, 4096]), torch.Size([64, 32]), torch.Size([56, 32]), [128, 128], torch.bfloat16]` | 48162 | 49.04 | 982.07 | 47854 | 30.04 | 1592.95 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([1024, 4096]), torch.Size([512, 32]), torch.Size([8, 32]), [128, 128], torch.bfloat16]` | 6933.9 | 40.12 | 172.83 | 7214.8 | 36.35 | 198.50 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([4096, 4096]), torch.Size([512, 32]), torch.Size([32, 32]), [128, 128], torch.bfloat16]` | 27415 | 48.68 | 563.16 | 27676 | 45.84 | 603.81 |
| bf16 | `[torch.Size([512, 4096]), torch.Size([7168, 4096]), torch.Size([512, 32]), torch.Size([56, 32]), [128, 128], torch.bfloat16]` | 55435 | 64.72 | 856.53 | 48292 | 62.60 | 771.47 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([1024, 4096]), torch.Size([4096, 32]), torch.Size([8, 32]), [128, 128], torch.bfloat16]` | 6964.5 | 66.16 | 105.27 | 6807.4 | 61.61 | 110.50 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([4096, 4096]), torch.Size([4096, 32]), torch.Size([32, 32]), [128, 128], torch.bfloat16]` | 33318 | 245.9 | 135.51 | 27113 | 265.2 | 102.23 |
| bf16 | `[torch.Size([4096, 4096]), torch.Size([7168, 4096]), torch.Size([4096, 32]), torch.Size([56, 32]), [128, 128], torch.bfloat16]` | 53631 | 413.9 | 129.58 | 47628 | 453.7 | 104.97 |
| bf16 | `[torch.Size([7, 512]), torch.Size([256, 512]), torch.Size([7, 4]), torch.Size([2, 4]), [128, 128], torch.bfloat16]` | 233.4 | 6.80 | 34.32 | 239.5 | 19.05 | 12.57 |
| bf16 | `[torch.Size([64, 512]), torch.Size([1024, 512]), torch.Size([64, 4]), torch.Size([8, 4]), [128, 128], torch.bfloat16]` | 917.5 | 8.36 | 109.75 | 888.8 | 19.14 | 46.42 |
| bf16 | `[torch.Size([256, 4096]), torch.Size([1024, 4096]), torch.Size([256, 32]), torch.Size([8, 32]), [128, 128], torch.bfloat16]` | 6932.0 | 36.28 | 191.07 | 6911.5 | 29.17 | 236.93 |

#### `wan_rmsnorm_silu`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'x': torch.Size([1, 128, 4, 16, 16]), 'gamma': torch.Size([128]), 'bias': None, 'rms_scale': None, 'eps': 1e-12}` | 27.40 | 6.24 | 4.39 | 42.72 | 8.60 | 4.97 |
| bf16 | `{'x': torch.Size([1, 128, 4, 32, 32]), 'gamma': torch.Size([128]), 'bias': None, 'rms_scale': None, 'eps': 1e-12}` | 32.24 | 6.28 | 5.13 | 41.62 | 8.54 | 4.87 |
| bf16 | `{'x': torch.Size([1, 128, 4, 64, 64]), 'gamma': torch.Size([128]), 'bias': None, 'rms_scale': None, 'eps': 1e-12}` | 47.28 | 7.08 | 6.68 | 43.18 | 8.57 | 5.04 |
| bf16 | `{'x': torch.Size([1, 512, 4, 16, 16]), 'gamma': torch.Size([512]), 'bias': None, 'rms_scale': None, 'eps': 1e-12}` | 32.96 | 6.24 | 5.28 | 43.19 | 8.51 | 5.07 |
| bf16 | `{'x': torch.Size([1, 512, 4, 32, 32]), 'gamma': torch.Size([512]), 'bias': None, 'rms_scale': None, 'eps': 1e-12}` | 47.08 | 7.08 | 6.65 | 43.15 | 8.56 | 5.04 |
| bf16 | `{'x': torch.Size([1, 512, 4, 64, 64]), 'gamma': torch.Size([512]), 'bias': None, 'rms_scale': None, 'eps': 1e-12}` | 89.24 | 13.32 | 6.70 | 80.17 | 8.59 | 9.33 |
| bf16 | `{'x': torch.Size([1, 64, 4, 8, 8]), 'gamma': torch.Size([64]), 'bias': None, 'rms_scale': None, 'eps': 1e-12}` | 25.92 | 6.20 | 4.18 | 42.07 | 8.41 | 5.00 |
| bf16 | `{'x': torch.Size([1, 256, 4, 32, 32]), 'gamma': torch.Size([256]), 'bias': None, 'rms_scale': None, 'eps': 1e-12}` | 36.08 | 6.36 | 5.67 | 41.56 | 8.56 | 4.86 |
| bf16 | `{'x': torch.Size([1, 1024, 4, 16, 16]), 'gamma': torch.Size([1024]), 'bias': None, 'rms_scale': None, 'eps': 1e-12}` | 37.80 | 6.44 | 5.87 | 41.65 | 8.50 | 4.90 |

#### `wide_row_softmax`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | `[torch.Size([1, 32000]), None, torch.Size([1, 32000])]` | 22.20 | 8.60 | 2.58 | 26.73 | 32.96 | 0.81 |
| fp32 | `[torch.Size([1, 131072]), None, torch.Size([1, 131072])]` | 61.40 | 8.84 | 6.95 | 37.75 | 29.50 | 1.28 |
| fp32 | `[torch.Size([4, 32000]), None, torch.Size([4, 32000])]` | 22.76 | 8.68 | 2.62 | 14.41 | 29.58 | 0.49 |
| fp32 | `[torch.Size([4, 131072]), None, torch.Size([4, 131072])]` | 62.56 | 9.24 | 6.77 | 38.69 | 29.72 | 1.30 |
| fp32 | `[torch.Size([32, 32000]), None, torch.Size([32, 32000])]` | 26.92 | 10.04 | 2.68 | 16.85 | 29.99 | 0.56 |
| fp32 | `[torch.Size([32, 131072]), None, torch.Size([32, 131072])]` | 75.60 | 17.08 | 4.43 | 57.62 | 29.43 | 1.96 |

#### `zero_experts_identity`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `([torch.Size([1, 8]), torch.Size([1, 8]), 32], {'zero_expert_type': 'identity', 'hidden_states': torch.Size([1, 7168])})` | 21.96 | 6.12 | 3.59 | 30.81 | 12.25 | 2.51 |
| bf16 | `([torch.Size([8, 8]), torch.Size([8, 8]), 32], {'zero_expert_type': 'identity', 'hidden_states': torch.Size([8, 7168])})` | 21.20 | 6.12 | 3.46 | 30.25 | 12.41 | 2.44 |
| bf16 | `([torch.Size([64, 8]), torch.Size([64, 8]), 32], {'zero_expert_type': 'identity', 'hidden_states': torch.Size([64, 7168])})` | 23.00 | 6.32 | 3.64 | 30.90 | 12.55 | 2.46 |
| bf16 | `([torch.Size([512, 8]), torch.Size([512, 8]), 32], {'zero_expert_type': 'identity', 'hidden_states': torch.Size([512, 7168])})` | 37.36 | 6.88 | 5.43 | 31.56 | 12.55 | 2.51 |
| bf16 | `([torch.Size([4096, 8]), torch.Size([4096, 8]), 32], {'zero_expert_type': 'identity', 'hidden_states': torch.Size([4096, 7168])})` | 119.4 | 31.40 | 3.80 | 99.37 | 17.62 | 5.64 |

#### `zimage_qk_rmsnorm`

| dtype | 形状 | kernel 参考实现 (µs) | kernel 算子 (µs) | kernel 加速比 | operator 参考实现 (µs) | operator 算子 (µs) | operator 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | `{'x': torch.Size([1, 128, 32, 128]), 'weight': torch.Size([128]), 'eps': 1e-06}` | 26.60 | 6.16 | 4.32 | 35.00 | 13.49 | 2.59 |
| bf16 | `{'x': torch.Size([1, 1024, 32, 128]), 'weight': torch.Size([128]), 'eps': 1e-06}` | 51.48 | 9.28 | 5.55 | 46.62 | 13.84 | 3.37 |
| bf16 | `{'x': torch.Size([1, 4360, 32, 128]), 'weight': torch.Size([128]), 'eps': 1e-06}` | 130.1 | 26.84 | 4.85 | 118.4 | 15.92 | 7.44 |
| bf16 | `{'x': torch.Size([1, 16384, 32, 128]), 'weight': torch.Size([128]), 'eps': 1e-06}` | 488.1 | 107.1 | 4.56 | 464.9 | 51.53 | 9.02 |
| bf16 | `{'x': torch.Size([1, 64, 32, 128]), 'weight': torch.Size([128]), 'eps': 1e-06}` | 25.00 | 6.12 | 4.08 | 36.77 | 13.87 | 2.65 |
| bf16 | `{'x': torch.Size([1, 2048, 32, 128]), 'weight': torch.Size([128]), 'eps': 1e-06}` | 75.16 | 14.92 | 5.04 | 66.49 | 13.73 | 4.84 |
