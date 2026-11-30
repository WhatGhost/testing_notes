# 在新硬件上优化 FlagGems-sglang：上手指南

写给在另一台机器（不同硬件）上接手 FlagGems-sglang 算子优化的 agent。内容来自 2026-10 到 11 月在 AMD Radeon PRO W7900D（gfx1100，下称 W7900D）上的工作，包括：

- 怎么从零搭环境。
- 怎么跑一轮 benchmark，摸清速度。
- W7900D 上哪些算子有空间、做了什么、提了哪些 PR。
- 做优化和提 PR 的流程，以及踩过的坑。

W7900D 的完整过程记录在同目录的 [W7900D_AMD_optimization.md](https://github.com/WhatGhost/testing_notes/blob/main/FlagOS/flaggems-sglang/W7900D_AMD_optimization.md)。第一轮全量测试的做法和结果见 [W7900D_testing.md](https://github.com/WhatGhost/testing_notes/blob/main/FlagOS/flaggems-sglang/W7900D_testing.md)、[W7900D_report.md](https://github.com/WhatGhost/testing_notes/blob/main/FlagOS/flaggems-sglang/W7900D_report.md)，三张卡（RTX 4090、W7900D、R9700）的对比见 [GPU_comparison.md](https://github.com/WhatGhost/testing_notes/blob/main/FlagOS/flaggems-sglang/GPU_comparison.md)。这些文档都在公开仓库 [WhatGhost/testing_notes](https://github.com/WhatGhost/testing_notes) 里，可以直接在线看。

## 0. 协作约定

这些是用户在 W7900D 上定下的规矩，新机器上沿用，不确定的先问用户：

- **语言**：用简体中文回复。
- **PR 描述**：提交或开 PR 前，先把 PR 描述的中文对照版给用户看，要渲染好的 Markdown，不要放在代码块里。用户确认后再提，PR 本身用英文描述。
- **提交作者**：用用户指定的身份（W7900D 上是 `whatghost <zdlnlhmj@126.com>`）。
- **GPU 使用**：每次运行前确认卡上没有别人的进程，只用空闲的卡。W7900D 上约定只用 0–3 号卡，4–7 号留给别人。新机器上先问清楚哪些卡可以用。
- **改动范围**：算子代码只改自己硬件的架构目录 `src/flaggems_sglang/runtime/backend/_<vendor>/<arch>/ops/`。不改公共 API、共享单测和参考实现。
- **testing_notes**：
  - 只放文档，不放脚本、日志和数据目录，需要的数据整理成表格写进文档。
  - 文档改动先给用户看，确认后再推送。

## 1. 环境准备（从零开始）

### 1.1 确认硬件

先查清楚这块卡是什么：

- AMD：`rocminfo | grep -m1 -o 'gfx[0-9a-f]*'`、`rocm-smi`。
- NVIDIA：`nvidia-smi`。
- 其他厂商：用各自的工具。

需要记下的信息：

- 型号和架构代号（AMD 的 gcnArchName，例如 gfx1100）。
- 卡数、显存容量。
- 显存带宽，各精度的矩阵峰值（看规格书）。
- CU / SM 数，最后一级缓存的大小。
- 每张卡所在的 NUMA 节点：`/sys/bus/pci/devices/<PCI 地址>/numa_node`。

摸底时要拿带宽和峰值判断离上限还有多远，性能测试要绑在 GPU 所在的 NUMA 节点上。

### 1.2 Python 环境

需要厂商对应的 PyTorch 和 Triton：

- **W7900D 上的配置**：容器镜像里的 `/opt/venv`，Ubuntu 24.04、ROCm 7.2.3、Python 3.12.3、torch 2.10.0+rocm7.2.3、triton 3.6.0+rocm7.2.3。ROCm 上 Triton 随 PyTorch 的 ROCm wheel 一起装。
- **NVIDIA**：用官方 wheel。
- **其他厂商**：用各自的 PyTorch 插件和 Triton 后端。

检查环境：

```bash
python -c "import torch, triton; p = torch.cuda.get_device_properties(0); print(torch.__version__, torch.version.hip, triton.__version__, p.name, getattr(p, 'gcnArchName', ''), p.multi_processor_count)"
```

再装 pytest，以及与 CI 版本一致的 lint 工具：

```bash
pip install pytest pre-commit black==24.8.0 flake8==7.1.0 isort==5.12.0
```

### 1.3 拉代码、安装

上游仓库是 [flagos-ai/FlagGems-sglang](https://github.com/flagos-ai/FlagGems-sglang)（默认分支 `master`），安装说明见它的 [README_cn.md](https://github.com/flagos-ai/FlagGems-sglang/blob/master/README_cn.md)。

```bash
git clone https://github.com/flagos-ai/FlagGems-sglang.git
cd FlagGems-sglang
pip install -U "scikit-build-core>=0.11" pybind11 ninja cmake
pip install -e .   # README 写的是 pip install .，开发时用 -e 更方便
```

- **pytest 用的是哪份源码**：[`pytest.ini`](https://github.com/flagos-ai/FlagGems-sglang/blob/master/pytest.ini) 里有 `pythonpath = src`。在哪个检出目录的根下跑 pytest，用的就是那个目录的源码，即使环境里装的是另一份。
- **自己写的脚本**：要把 `<检出目录>` 和 `<检出目录>/src` 放到 `sys.path` 最前面。
- **工作树**：每个 PR 用一个独立的工作树，基于最新的上游 master，只放一个提交。
- **git 走不通时**：W7900D 上 `git fetch` 走 HTTPS 会 TLS 超时。
  - 建工作树：用 `gh api repos/flagos-ai/FlagGems-sglang/tarball/<sha>` 下载源码包。
  - 推送：用 GitHub 的 git-data API，依次建 blob；以上游 commit 的 tree 为 `base_tree` 建 tree；以上游 commit 为父建 commit；在 fork 上建新分支。之后用 `gh pr create` 开 PR。
  - 先试一下 `git push`：W7900D 上 `git push` 是通的，不通的只是 fetch。

### 1.4 算子是怎么分派的

**三层实现，上层覆盖下层：**

1. 通用实现：`src/flaggems_sglang/ops/`。
2. 厂商实现：`runtime/backend/_<vendor>/ops/`。
3. 架构实现：`runtime/backend/_<vendor>/<arch>/ops/`。

在架构层放一个同名文件，并在 `__all__` 里导出同名函数，就会覆盖下面两层，不用改任何 `__init__.py`。

**架构怎么识别**：由 `_<vendor>/__init__.py` 里的 `ARCH_MAP` 决定。AMD 按 gcnArchName 精确匹配，目前是 `gfx1100 → rdna3`、`gfx1201 → rdna4`，见 [`_amd/__init__.py`](https://github.com/flagos-ai/FlagGems-sglang/blob/master/src/flaggems_sglang/runtime/backend/_amd/__init__.py)。分派逻辑在 [`runtime/backend/__init__.py`](https://github.com/flagos-ai/FlagGems-sglang/blob/master/src/flaggems_sglang/runtime/backend/__init__.py) 和 [`runtime/op_registrar.py`](https://github.com/flagos-ai/FlagGems-sglang/blob/master/src/flaggems_sglang/runtime/op_registrar.py)。

- 新硬件不在表里时，要先加一项，并建好 `<arch>/__init__.py`、`<arch>/ops/__init__.py`，之后才能放架构算子。可以参考 [rdna4 目录](https://github.com/flagos-ai/FlagGems-sglang/tree/master/src/flaggems_sglang/runtime/backend/_amd/rdna4)是怎么加进来的（上游 [#426](https://github.com/flagos-ai/FlagGems-sglang/pull/426)）。
- 厂商整体接入见 [backend/README.md](https://github.com/flagos-ai/FlagGems-sglang/blob/master/src/flaggems_sglang/runtime/backend/README.md)，单个算子的贡献流程见 [docs/CONTRIBUTING.md](https://github.com/flagos-ai/FlagGems-sglang/blob/master/docs/CONTRIBUTING.md)。

**对照组**：环境变量 `ARCH` 可以覆盖自动识别。设成一个表里没有的值（我们用 `ARCH=none`），就会关掉架构层，只用通用和厂商实现。

**查实际用的是哪个实现**：

```bash
python -c "import flaggems_sglang as f; print(f.get_op('silu_and_mul').__module__)"
```

### 1.5 冒烟测试

```bash
pytest -q tests --collect-only
pytest -q tests/test_silu_and_mul.py
pytest -q benchmark/test_silu_and_mul.py --level core --iter 1 --warmup 1
```

然后在一张卡上把全部单测跑一遍（见 2.1）。新硬件上挂掉的单测本身就是发现。W7900D 第一轮就查到了这些问题：

- `decode_attention` 在 fp32 下直接崩溃。
- `residual_gate_add` 差 1 个 ulp：编译器用了 `v_dot2_bf16_bf16`，跳过了参考实现要求的中间舍入。
- `chain_speculative_sampling` 的参考实现用的 `torch.cumsum` 在 ROCm 上本身不确定。

## 2. 跑一轮 benchmark，摸清速度

### 2.1 全量跑一遍：正确性加官方性能

**基本做法：**

- 每个算子单独起一个 pytest 进程，一个出错不影响其他。
- 每个算子限时 1800 秒。个别算子很慢，例如 W7900D 上 `fused_moe_router_tensorcore` 的单测要 1709 秒。
- 正确性：`pytest -q tests/test_<op>.py`。
- 性能：用 kernel 模式和 comprehensive 形状，进程绑在 GPU 所在的 NUMA 节点上：

```bash
numactl --cpunodebind=<node> --membind=<node> \
  python -m pytest -q -s benchmark/test_<op>.py --level comprehensive --mode kernel --warmup 1000 --iter 100
```

**两种计时模式：**

- kernel 模式用 `triton.testing.do_bench`：每次测量前清空 L2，取中位数，只计 GPU 时间。
- `--mode operator` 是连续调用的墙钟时间，包含 Python 封装和 kernel 启动开销。

输出里的 `SUCCESS` 行依次是：参考实现延迟、算子延迟（单位 ms）、加速比、形状。

**选卡和缓存：**

- AMD 用 `HIP_VISIBLE_DEVICES`，并清掉 `CUDA_VISIBLE_DEVICES` 和 `ROCR_VISIBLE_DEVICES`。HIP 会把它们叠加，改变卡的编号。
- NVIDIA 用 `CUDA_VISIBLE_DEVICES`。
- 每个任务用自己的 `TRITON_CACHE_DIR`。

**一次跑全部算子的循环：**

```bash
for t in tests/test_*.py; do
  op=${t#tests/test_}; op=${op%.py}
  [ -f benchmark/test_$op.py ] || continue
  timeout 1800 python -m pytest -q tests/test_$op.py > acc_$op.log 2>&1
  timeout 1800 numactl --cpunodebind=$NODE --membind=$NODE python -m pytest -q -s benchmark/test_$op.py \
    --level comprehensive --mode kernel --warmup 1000 --iter 100 > perf_$op.log 2>&1
done
```

**读结果时要注意：**

- **计时下限**：kernel 模式下一个空 kernel，W7900D 上约 10 µs，RTX 4090 上约 3 µs。比这个量级小的形状，加速比主要反映的是启动和计时开销。
- **稳定性**：性能要跑两遍，同一个点两遍相差超过 5% 的再跑第三遍。
- **加速比的基准**：官方 benchmark 的加速比是相对仓库自带的 PyTorch 参考实现，不是 SGLang 线上用的 kernel。参考实现带 Python 循环或 `.item()` 的算子，加速比会被大幅放大（W7900D 上有 21 个这样的算子）。判断优化空间要用 2.2 的口径。
- **dict 输入**：老版 harness 跑不了 `_input_fn` 产出 dict 的 benchmark，会把 dict 当成键来遍历。新版测试框架（`BenchmarkCasePlan`、`single_input_builder`）已经能处理。仍然跑不起来的，就用它的形状和输入自己写 `do_bench` 脚本。
- **列出形状**：`--list-cases` 可以列出全部形状，见 [docs/benchmark_case_api.md](https://github.com/flagos-ai/FlagGems-sglang/blob/master/docs/benchmark_case_api.md)。

### 2.2 摸底口径：离上限还有多远

W7900D 上判断值不值得优化，用的是下面这些指标，它们比官方加速比更能说明问题：

**访存型算子**：看"耗时 ÷ 搬运同样字节数的设备拷贝耗时"，两者都用 `do_bench` 测。

- 字节数按输入加输出张量计算。原地或分页类算子只读写大缓冲区的一部分，要按实际读写量估。
- ≤ 1.15：接近拷贝，不做。
- 1.15–1.5：边缘。
- ≥ 1.5，并且病因明确：才做。

**算力型算子**：按参考实现算 FLOPs，换成 TFLOPs，看占对应精度矩阵峰值的比例。同时确认这个精度在这块卡上能不能用矩阵单元。

**只有小形状的算子**（全部低于 20–30 µs）：以启动开销为主，单个 kernel 抠不动，要靠合并 kernel、去掉主机同步或图捕获。

**其他要看的指标：**

- **主机侧开销**：比较连续调用 50 次的墙钟时间和 GPU 时间。常见原因有：
  - `.item()` / `.tolist()` 这类主机同步。
  - 每次调用都新分配张量。
  - 封装层太重。
  - Triton kernel 参数太多：W7900D 上一个有 17 个参数加 9 个 constexpr 的 kernel，光启动就要 52 µs。
- **每次调用启动几个 kernel**：用 torch.profiler 数。
- **寄存器溢出**：编译后看 `n_regs` / `n_spills`。从 `kernel.device_caches` 里取 CompiledKernel，调用 `_init_handles()` 之后读取。W7900D 上最常见的病因就是寄存器溢出。
- **冷数据和热数据**：`do_bench` 每次清缓存，测的是冷数据；同时要测背靠背连续调用的热数据。数据能放进最后一级缓存时两者差很多（W7900D 有 96 MB Infinity Cache），收益可能只体现在其中一种。官方口径是冷数据。

**分批方式**：按类别分批摸底，例如注意力、MoE、量化、LoRA、Mamba、归一化，再按要跑的模型取舍。

### 2.3 测量纪律

- 每次运行前确认卡空闲；进程绑 NUMA 节点或绑核。主机负载会严重影响热数据。
- 基线和候选在同一进程内交替测，至少 3 轮，取中位数。
- **对照组怎么选**：
  - 改动只在架构目录里：在同一个检出目录下，`ARCH=none` 和默认各跑一遍即可。
  - 改了通用或厂商代码：要用两个检出目录交替跑。
- 接近持平的形状一定要用官方 harness 复测。W7900D 上有一个形状，自己的脚本测出来 0.99–1.00×，官方 harness 测出来 0.97×。

## 3. W7900D 上的结果

### 3.1 硬件特点

这些特点决定了 W7900D 上的改法，新硬件要换成自己的数字：

| 项目 | W7900D（gfx1100，RDNA3） |
|---|---|
| 显存 / 带宽 | 48 GB / 864 GB/s |
| 计算单元 | 96 个 CU，wave32 |
| 矩阵单元 | WMMA 只支持 fp16 / bf16 / int8，bf16 峰值按 106 TFLOPs 算；没有 fp32、fp8 矩阵指令，也没有 TF32，fp32 的 `tl.dot` 会编译成 FMA |
| 缓存 | 96 MB Infinity Cache |
| 寄存器 | 每条 lane 最多 256 个 VGPR；溢出到 scratch 后很慢，大量溢出还有重新分配的代价 |
| 计时下限 | kernel 模式约 10 µs；单次 Triton 调用的墙钟下限约 7 µs |

### 3.2 提交的 PR

一共 19 个，全部已合入（[全部列表](https://github.com/flagos-ai/FlagGems-sglang/pulls?q=is%3Apr+author%3AWhatGhost)）。收益是官方 benchmark 相对当时 master 的数字，详细数据见 [W7900D_AMD_optimization.md](https://github.com/WhatGhost/testing_notes/blob/main/FlagOS/flaggems-sglang/W7900D_AMD_optimization.md) 里对应的章节；每个 PR 的描述里也有方法和表格。

| PR | 合入 | 内容 | 代表性收益 |
|---|---|---|---|
| [#199](https://github.com/flagos-ai/FlagGems-sglang/pull/199) | 10-21 | `w8a8_block_int8_matmul`、`context_attention`；`ARCH_MAP` 改成按 GPU 目标精确匹配 | `context_attention` fp32 大形状 1.23–2.98×；w8a8 1.18–2.41× |
| [#205](https://github.com/flagos-ai/FlagGems-sglang/pull/205) | 10-22 | `fused_moe_gemm`、`fused_moe_router_tensorcore`、`fused_moe_router_cudacore` | MoE GEMM 在 T ≥ 8 时 2.24–16.28×；router 4.71–13.54× |
| [#231](https://github.com/flagos-ai/FlagGems-sglang/pull/231) | 10-28 | `causal_conv1d_fn`、`chunk_state_varlen`、`bmm_chunk` | 4.58–9.09× / 1.53–2.42× / 1.22×（只改启动参数，结果逐位一致） |
| [#256](https://github.com/flagos-ai/FlagGems-sglang/pull/256) | 11-02 | LoRA 三个、`per_group_transpose`、`silu_and_mul`、`fused_rmsnorm` | `chunked_sgmv_expand` 2.28–2.82×，其余 1.2–2.05× |
| [#271](https://github.com/flagos-ai/FlagGems-sglang/pull/271) | 11-02 | `decode_attention`、`decode_grouped_attention`、`extend_attention`、`log_scaling_tau` | 1.09–3.44×、1.01–5.43×、1.36–2.67×、1.51× |
| [#289](https://github.com/flagos-ai/FlagGems-sglang/pull/289) | 11-05 | 通用实现的正确性修复：`rmsnorm_scale_shift` 非 2 的幂宽度、`qk_head_layernorm` GQA、`silu_and_mul_masked` 启动 | 正确性 |
| [#290](https://github.com/flagos-ai/FlagGems-sglang/pull/290) | 11-05 | gfx1100 正确性修复：`residual_gate_add` 舍入；`silu_and_mul_masked` 不再 autotune | 正确性 |
| [#298](https://github.com/flagos-ai/FlagGems-sglang/pull/298) | 11-09 | `tiny_n_gemm`、`top_p_renorm`；修复通用 `tiny_n_gemm` 的 K 尾部 | `tiny_n_gemm` n=1536 时 5.42–5.61× |
| [#331](https://github.com/flagos-ai/FlagGems-sglang/pull/331) | 11-10 | `chunked_embedding_lora_a`、`qkv_lora_b`、`get_target_cache_loc` | 去掉主机同步和寄存器溢出；`chunked_embedding_lora_a` 3.27× |
| [#371](https://github.com/flagos-ai/FlagGems-sglang/pull/371) | 11-17 | `silu_and_mul`、`fused_moe_gemm`、`tiny_n_gemm`、`extend_attention` | 针对 SGLang 实测比现有实现慢的 4 个：MoE 整套 eager 最多 9.42×，`extend_attention`（d=256）1.88–3.57× |
| [#390](https://github.com/flagos-ai/FlagGems-sglang/pull/390) | 11-17 | `chunked_sgmv_shrink`、`recompute_w_u`；顺带去掉 `chunked_sgmv_expand` 的 `.item()` | 1.32–1.88×、1.01–2.06× |
| [#391](https://github.com/flagos-ai/FlagGems-sglang/pull/391) | 11-17 | `fused_softmax_pool`、`per_group_transpose`、`ltx2_split_rotary`、`dsv3_fused_a_gemm`、`embedding_lora_a`、`apply_token_bitmask` | 各形状最多 2.87× / 1.58× / 1.30× / 1.29× / 1.09× / 1.15× |
| [#393](https://github.com/flagos-ai/FlagGems-sglang/pull/393) | 11-18 | decode 注意力支持带 stride 的 q；调 GDN packed decode 的启动规则 | GDN 1.04–1.19×，已到带宽上限 |
| [#394](https://github.com/flagos-ai/FlagGems-sglang/pull/394) | 11-18 | rdna3 整合版 `fused_moe` | 1.54–10.03×（几何平均 3.72×） |
| [#415](https://github.com/flagos-ai/FlagGems-sglang/pull/415) | 11-20 | `w8a8_block_fp8_matmul`、`triton_scaled_mm` | 1.00–5.16×、1.00–2.82× |
| [#416](https://github.com/flagos-ai/FlagGems-sglang/pull/416) | 11-20 | `awq_gemm`、`mla_kv_pack_quantize_fp8` | fp32 1.00–1.78×，fp16 / bf16 最多 33×；最多 1.19× |
| [#421](https://github.com/flagos-ai/FlagGems-sglang/pull/421) | 11-24 | `qsa_sparse_paged_attention`、`qwen4_qsa_topk`、PLE 两个、HC 两个 | 4.67–15.27×、7.92–9.73×、1.38–2.82×；HC 从 1024 行起 1.67–3.90× |
| [#425](https://github.com/flagos-ai/FlagGems-sglang/pull/425) | 11-25 | `dsv3_router_gemm`、`fused_recurrent_kda` | 1.00–3.28×；1.00–1.24×（开 L2 norm 1.07–1.32×，结果逐位一致） |
| [#428](https://github.com/flagos-ai/FlagGems-sglang/pull/428) | 11-26 | `chunk_kda_scaled_dot_kkt`、`grouped_gemm`、`absorbed_bmm_concat_cast_q_fp8` | 3.01× / 2.94×、1.25–1.45×、2.18× |

上游 [rdna3 目录](https://github.com/flagos-ai/FlagGems-sglang/tree/master/src/flaggems_sglang/runtime/backend/_amd/rdna3/ops)现在有 49 个算子，外加 1 个辅助模块 `_decode_splitkv`。每个文件的文档字符串都写了病因和改法，可以直接读源码。

### 3.3 摸底后没做的

| 类别 | 结论 |
|---|---|
| 第一轮全量测试的 56 个算子 | 有空间的分批做完了（上表 #199–#271）；`chain_speculative_sampling`、`ep_scatter` 是单测定义的问题（参考实现本身不确定、填充行带 NaN），不是性能问题 |
| 第三轮按"耗时 ÷ 拷贝"复查的全部算子 | 74 个已接近拷贝，30 个只有小形状，不做 |
| 后来上游陆续新增的算子（batch10–13、#395、#430 等） | 每批都摸过底；有空间的已做成上表的 PR，其余接近拷贝、只有小形状，或者离拷贝只差几 µs |
| 算力型的 9 个 | 3 个做成了 #428，`kda_prologue`、`kda_gate_chunk_cumsum` 接近拷贝，4 个 `step_*` 只有拷贝的 0.96–1.48 倍 |

### 3.4 W7900D 上还剩下的

收益都不大：

- **单算子小项**：
  - 4 个 `step_*` 算子，预计最多 1.1–1.3×。
  - batch13 的 4 个边缘算子，每个离拷贝差 4–10 µs。
  - `dsv3_router_gemm` 在 9–16 个 token 时，把求和 kernel 合进去，约 1.2×。
  - `fused_recurrent_kda` 的预处理，约省 10%。
  - 吸收算子在 4096–12288 行这一段，主要受启动开销限制。
  - `decode_grouped_attention` 中等 batch 的 split-KV 配置。
- **接入 SGLang 的问题**（要向插件仓库 [sglang-plugin-FL](https://github.com/flagos-ai/sglang-plugin-FL) 提 PR，不改算子库）：
  - GemmaRMSNorm 在 AMD 上回退到 PyTorch，每次约 11 个小 kernel，占 decode 计算时间的 6.5–11.4%、prefill 的 12.2–15.8%。
  - MoE 没有走算子库，所以 #394 的 `fused_moe` 实际没用上。
  - `topk_softmax` 首次调用失败后回退到 PyTorch。
- **4 个 SGLang 接入的正确性修复**：`chunk_gated_delta_rule_fwd`、`moe_align_block_size`、`fused_gate_sigmoid_mul_add`、`fused_qkvzba_split_reshape_cat`。修复在 fork 的 [`fix/sglang-integration-batch1`](https://github.com/WhatGhost/FlagGems-sglang/tree/fix/sglang-integration-batch1) 分支上，等和 FlagOS 讨论放在哪里，问题说明见 [sglang_correctness_fixes_batch1.md](https://github.com/WhatGhost/testing_notes/blob/main/FlagOS/flaggems-sglang/sglang_correctness_fixes_batch1.md)。上游 #426 之后，`chunk_gated_delta_rule_fwd` 有冲突，需要 rebase。

## 4. 在新硬件上做优化的流程

1. **摸底**：按第 2 节全量跑一遍，再用 2.2 的口径分档。
2. **选目标**：优先选耗时大、离上限远、病因明确，而且你要跑的模型会用到的算子。
3. **找病因**：
   - 看寄存器溢出。
   - 看程序数和 CU 数的关系：填不满，还是太碎。
   - 看访存模式：窄读写、跨步读、重复读。
   - 看主机侧开销，看 split-K / 部分和带来的额外流量。
   - 必要时看编译出的指令。
4. **写实现**：
   - 在架构目录里新建同名文件。
   - 支持不了的情况，例如其他 dtype、带 stride 的输入、超出调优范围的形状，就 import 通用实现作为 `_generic` 并直接调用。
   - 文件开头的文档字符串写清楚病因和改法；代码注释只写代码本身看不出来的约束。
5. **验证正确性**：
   - 单测在两种模式下都要跑：默认（架构层）和 `ARCH=none`。
   - 另写边界用例脚本：非 2 的幂、带 stride、fp16 / fp32、空输入、尾块、极端数值等。
   - 只改了启动参数的，要和通用实现逐位比较；其余的看单测容差，并和通用实现的误差对比。
   - 重复运行几次，确认结果没有不确定性。
6. **测性能**：
   - 官方 harness 交替跑 3 轮。
   - 额外形状用 `do_bench`，冷数据和热数据都测。
   - 走回退路径的形状要确认不变慢（封装层多一层调用的开销）。
   - 配置规则要在一组形状网格上拟合，看最差情况，不要只盯官方形状。
7. **lint**：

   ```bash
   pre-commit run --files <改动的文件>
   ```

   也可以直接用 black（行宽 79，见 `pyproject.toml`）、`flake8 --ignore=F405,E731,W503,E203,E704`、`isort --profile black --line-length 80 -o packaging`。
8. **提 PR**：
   - 一个提交，基于最新上游 master。
   - 标题形如 `perf(<vendor>): add <arch> <op1>, <op2> and <op3>`。
   - 描述分三部分：概述（每个算子的病因、改法和收益）、Correctness、Performance（方法加表格）。
   - 先把中文对照版给用户确认。
   - 开 PR 后看 CI：代码风格、CLA。
9. **记录**：合入后在 testing_notes 里补上这一批的记录，数据只放表格。
10. **跟进上游**：
    - 定期比较上游 master 的变化。
    - 新增的算子要摸底。
    - 被改动的通用实现要做回归检查（输出逐位比较，加速度对比）。
    - 检查和自己没提交的分支有没有冲突。

## 5. W7900D 上的经验教训

**新硬件上要先验证的：**

1. **矩阵指令里累加可能有精度问题**：RDNA3 的 WMMA 往 fp32 累加器里加数时会截断。`acc = tl.dot(a, b, acc)` 的误差明显偏大，改成每个 K 块单独 `tl.dot`，再用 `tl.fma(tl.dot(a, b), ones, acc)` 加上去就好了。新硬件上先测一下这两种写法的误差。
2. **fp32 矩阵乘**：没有 fp32 矩阵单元时，fp32 的 `tl.dot` 会变成 FMA 循环，很慢。可以把 fp32 拆成 fp16 的高位和低位，做 3 次乘法，精度约 22 位，速度接近矩阵单元。例子见 rdna3 的 [`chunk_kda_scaled_dot_kkt.py`](https://github.com/flagos-ai/FlagGems-sglang/blob/master/src/flaggems_sglang/runtime/backend/_amd/rdna3/ops/chunk_kda_scaled_dot_kkt.py)，fp32 累加的写法见同目录的 [`grouped_gemm.py`](https://github.com/flagos-ai/FlagGems-sglang/blob/master/src/flaggems_sglang/runtime/backend/_amd/rdna3/ops/grouped_gemm.py)。
3. **窄写回**：AMD 上按 WMMA 的布局写回时，每条 lane 只写 2 字节。用 `tl.split` / `tl.join` 绕一圈，就能变成 16 字节的写。
4. **编译器相关的正确性陷阱**：
   - `v_dot2_bf16_bf16` 跳过中间舍入（`residual_gate_add`）。
   - 某个切法（每个程序 16 行、4 warps）会算出随机位置的错误结果（`fused_recurrent_kda`）。
   - NaN 的符号位在不同切法下不一样。

   所以每个改动都要逐位比较，或者重复运行确认。

**通用的：**

5. **寄存器溢出是头号病因**：很多通用实现慢，就是因为 tile 太大、溢出到 scratch。静态展开的循环里放 `tl.dot` 会大幅增加寄存器占用，改用动态 `range`；也可以减小 tile 或 warp 数。
6. **网格大小**：要能填满所有 CU。小 batch 的 decode 可以按 KV 切分（split-KV）。但 split-K 的部分和要写出去再读回来，有可能比省下的还多，例如 `grouped_gemm`。
7. **主机侧开销**：
   - Triton 启动带很多参数的 kernel，在负载高的主机上要几十 µs。办法是用 constexpr 元组加 `.run(..., warmup=False)` 启动，把步长放到 kernel 里算。
   - 避免每次调用都分配张量，避免 `.item()`。
8. **冷热差异**：数据放得进最后一级缓存时，冷数据和热数据的结果可以差两倍以上，两种都要报。真实推理里权重多半是冷的。
9. **配置规则不要过拟合**：在一组形状网格上拟合（`grouped_gemm` 用了 45 个形状），看最差情况和冷 / 热两种口径。官方 harness 会抓出自己脚本看不出来的 1–3% 差距。
10. **接入才算数**：kernel 再快，SGLang 不调用也没用。用真实模型跑端到端 profile，才能找到真正的热点，例如 GemmaRMSNorm 的 PyTorch 回退占了 6.5–15.8% 的计算时间。

## 6. 参考

- **同目录**（[testing_notes/FlagOS/flaggems-sglang](https://github.com/WhatGhost/testing_notes/tree/main/FlagOS/flaggems-sglang)）：
  - [W7900D_AMD_optimization.md](https://github.com/WhatGhost/testing_notes/blob/main/FlagOS/flaggems-sglang/W7900D_AMD_optimization.md)：W7900D 的全部过程、各 PR 的病因和改法、摸底结论、判断口径。
  - [W7900D_testing.md](https://github.com/WhatGhost/testing_notes/blob/main/FlagOS/flaggems-sglang/W7900D_testing.md)、[W7900D_report.md](https://github.com/WhatGhost/testing_notes/blob/main/FlagOS/flaggems-sglang/W7900D_report.md)：第一轮全量测试的方法、环境、结果。
  - [R9700_testing.md](https://github.com/WhatGhost/testing_notes/blob/main/FlagOS/flaggems-sglang/R9700_testing.md)、[R9700_report.md](https://github.com/WhatGhost/testing_notes/blob/main/FlagOS/flaggems-sglang/R9700_report.md)、[RTX4090_testing.md](https://github.com/WhatGhost/testing_notes/blob/main/FlagOS/flaggems-sglang/RTX4090_testing.md)、[RTX4090_report.md](https://github.com/WhatGhost/testing_notes/blob/main/FlagOS/flaggems-sglang/RTX4090_report.md)：同一轮测试在另外两张卡上的方法和结果。
  - [GPU_comparison.md](https://github.com/WhatGhost/testing_notes/blob/main/FlagOS/flaggems-sglang/GPU_comparison.md)：RTX 4090、W7900D、R9700 三卡对比。
  - [RDNA34_AMD_optimization.md](https://github.com/WhatGhost/testing_notes/blob/main/FlagOS/flaggems-sglang/RDNA34_AMD_optimization.md)：W7900D 和 R9700 合并的优化空间分析，如果新硬件是 R9700（gfx1201），先看这份。
  - [sglang_correctness_fixes_batch1.md](https://github.com/WhatGhost/testing_notes/blob/main/FlagOS/flaggems-sglang/sglang_correctness_fixes_batch1.md)：接入 SGLang 时的 4 个正确性问题和修复。
- **上游仓库**（[flagos-ai/FlagGems-sglang](https://github.com/flagos-ai/FlagGems-sglang)）：
  - [backend/README.md](https://github.com/flagos-ai/FlagGems-sglang/blob/master/src/flaggems_sglang/runtime/backend/README.md)：厂商接入。
  - [docs/CONTRIBUTING.md](https://github.com/flagos-ai/FlagGems-sglang/blob/master/docs/CONTRIBUTING.md)：贡献流程。
  - [docs/benchmark_case_api.md](https://github.com/flagos-ai/FlagGems-sglang/blob/master/docs/benchmark_case_api.md)：benchmark 形状的列出和重放。
  - [`_amd/rdna3/ops/`](https://github.com/flagos-ai/FlagGems-sglang/tree/master/src/flaggems_sglang/runtime/backend/_amd/rdna3/ops)：W7900D 的全部实现，可作参考。
  - lint 配置：[.pre-commit-config.yaml](https://github.com/flagos-ai/FlagGems-sglang/blob/master/.pre-commit-config.yaml)、[pyproject.toml](https://github.com/flagos-ai/FlagGems-sglang/blob/master/pyproject.toml)（black 行宽 79），CI 定义在 [.github/workflows/basic-ci.yml](https://github.com/flagos-ai/FlagGems-sglang/blob/master/.github/workflows/basic-ci.yml)。
- **插件仓库**：[flagos-ai/sglang-plugin-FL](https://github.com/flagos-ai/sglang-plugin-FL)，SGLang 通过它调用算子库。
