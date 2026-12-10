# MiniMax-H3（LightX2V）在 R9700 上的优化

> 机器：AMD Radeon AI PRO R9700（gfx1201，32 GB），单卡；ROCm 7.2.4、torch 2.10.0、Triton 3.6.0、amd-aiter 0.1.21。
> 场景：MiniMax-H3 文生音视频（t2av），P2 规格 768×1344、124 帧（约 5 秒）。
> 最后更新：2026-12-09。

## TL;DR

每条视频的端到端耗时：

| 组 | 配置 | baseline | 现在 | 变化 | RTX 5090 | R9700 / 5090（baseline → 现在） |
| --- | --- | --- | --- | --- | --- | --- |
| A | BF16，29 步 | 1207.3 s | 1070.1 s | −11.4% | 412.3 s | 2.93× → 2.60× |
| B | FP8（`fp8-triton`），29 步 | 1115.4 s | 926.0 s | −17.0% | 298.1 s | 3.74× → 3.11× |
| E | BF16，4 步 LoRA | 214.2 s | 185.5 s | −13.4% | 80.7 s | 2.65× → 2.30× |
| F | FP8（`fp8-triton`），4 步 LoRA | 200.6 s | 165.1 s | −17.7% | 50.8 s | 3.95× → 3.25× |

- **baseline**：LightX2V `e8ddf40`（2026-11-10，和 5090 测试是同一个版本），已经包含只改配置的那一轮优化（RMSNorm 用 `one-pass`，RoPE 用 `minimax_h3_triton_rope`），11-24 测。
- **现在**：LightX2V main `196db6b7`（2026-12-01）加上下面六个 PR，12-07 至 12-08 测。两个版本之间隔了上游 57 个 commit，所以"变化"里也包含上游自己的改动。每个 PR 自己的收益见下一节，是在同一个 main 版本上和"不加 PR"对比得到的。
- 只打前五个 PR 时（12-01 至 12-02 测）是 A 1180.3 s、B 1035.7 s、E 200.4 s、F 181.1 s；加上 #1798 后又快了 7%–11%（两次不是同一时段测的）。
- A 的 1070.1 s 只有 2 条有效样本：另外 7 条 KFD 驱逐超过 5%，按规则算受干扰，但当时卡上没有别的进程，扣除驱逐后都在 1067–1072 s，和这 2 条一致。
- **5090**：来自 5090 测试报告，版本 `e8ddf40`。5090 的 B 用 `fp8-sgl`；F 用 FP16 累加的 FP8 加 FP8 VAE（新序列长度的第一条约 57.5 s）。
- **测法**：同一张 R9700，用例 01、08、19 各 3 次（先预热 1 次），取中位数；扣除 KFD 驱逐时间，去掉受干扰的请求。

## 六个 PR

前五个在 2026-12-01、#1798 在 2026-12-10 提交到 ModelTC/LightX2V，目前都在等 review。

| PR | 改了什么 | 影响的组 | 端到端收益（main 上，和不加 PR 比） |
| --- | --- | --- | --- |
| [#1771](https://github.com/ModelTC/LightX2V/pull/1771) | 音频 VAE 的融合 kernel 改用可移植的 libdevice | A、B、E、F | 修好 main 在 AMD 上解码音频的崩溃；每条视频快 0.9–1.7 s |
| [#1772](https://github.com/ModelTC/LightX2V/pull/1772) | LoRA 的 up 投影直接累加进主 GEMM 的输出 | E、F | E −2.6%，F −2.8% |
| [#1774](https://github.com/ModelTC/LightX2V/pull/1774) | FP8 激活量化直接写出 e4m3 | B、F | B −2.3%，F −2.1% |
| [#1775](https://github.com/ModelTC/LightX2V/pull/1775) | RDNA4 用一个调好的 FP8 GEMM 配置，修两个崩溃 | B、F | B −1.8%，F −1.4%；新序列长度不再显存不足 |
| [#1776](https://github.com/ModelTC/LightX2V/pull/1776) | 视频 VAE 允许用 `aiter_attn` | A、B、E、F | A −0.04%，B −0.1%，E −1.3%，F −1.1% |
| [#1798](https://github.com/ModelTC/LightX2V/pull/1798) | DiT 注意力的输入改用 bhsd 布局，让 CK 按 head 优先调度 | A、B、E、F | A −10.1%，B −10.2%，E −7.1%，F −7.7% |

前五个 PR 的单算子数字来自各 PR 的描述，在 main `83a424ac` 上测（3 次预热后 10 次调用的平均）；#1798 在 main `196db6b7` 上测（2 次预热后 5 次调用的中位数）。端到端数字都在 main `196db6b7` 上测，测法见最后一节。

### #1771：音频 VAE 的 Triton kernel 改用可移植的 libdevice

**改了什么**：[LightX2V #1721](https://github.com/ModelTC/LightX2V/pull/1721) 给音频 VAE 解码器的抗混叠激活（2 倍上采样、SnakeBeta、2 倍下采样）加了一个融合 Triton kernel，但它导入的是 CUDA 专用的 `triton.language.extra.cuda.libdevice`，在 ROCm 上编译失败，main 上所有需要解码音频的请求在 AMD 上都会崩。本 PR 改成按后端分发的 `triton.language.extra.libdevice`，并把 HIP 上没有的 `rcp_rn(x)` 换成 `div_rn(1.0, x)`，共两行。修好之后，AMD 也能用上这个融合 kernel。

**单算子**：音频 VAE 解码（权重常驻 GPU），PyTorch 模块和融合 kernel 对比：

| 音频长度 | PyTorch 模块 | 融合 kernel | 加速 |
| --- | --- | --- | --- |
| 124 帧（207 个 latent 帧） | 0.83 s | 0.21 s | 4.0× |
| 362 帧（603 个 latent 帧） | 1.42 s | 0.63 s | 2.3× |

**端到端**：不打 #1771 时 main 在 AMD 上跑不完，所以对照是同一棵代码树、把音频激活改走 PyTorch 模块（#1721 之前的路径）：

| 组 | PyTorch 模块 | 融合 kernel（#1771） | 变化 |
| --- | --- | --- | --- |
| A | 1183.1 s | 1181.7 s | −1.3 s（−0.1%） |
| B | 1090.8 s | 1089.1 s | −1.7 s（−0.2%） |
| E | 209.4 s | 208.5 s | −0.9 s（−0.4%） |
| F | 196.4 s | 195.4 s | −1.0 s（−0.5%） |

音频解码阶段从 1.0–1.3 s 降到 0.34–0.38 s。

### #1772：LoRA 的 up 投影直接累加进主 GEMM 的输出

**改了什么**：动态 LoRA（`lora_mode: separate`）的每个线性层原来要额外做三遍 [token, 输出维度] 大小的读写：up 投影写出一个新张量，乘缩放系数时再读写一遍，最后和主 GEMM 的输出相加又读写一遍。本 PR 用 `addmm_` 把 up 投影直接累加进主 GEMM 的输出，缩放系数乘在 rank 大小的中间结果上，省掉这三遍读写。

**单算子**（M = 37869 个 token，rank 128）：带 LoRA 的线性层快 1.09–1.31 倍。每个 DiT block（6 个线性层）的 LoRA 开销：BF16 从 80.7 ms 降到 25.7 ms，FP8 从 72.9 ms 降到 27.3 ms。

**端到端**：

| 组 | 不加 PR | 加 #1772 | 变化 |
| --- | --- | --- | --- |
| E | 208.5 s | 203.2 s | −5.4 s（−2.6%） |
| F | 195.4 s | 190.1 s | −5.4 s（−2.8%） |

### #1774：FP8 激活量化直接写出 e4m3

**改了什么**：`fp8_quantize_triton` 原来先写一个 FP32 临时张量，再单独转成 e4m3，每个元素要读写 11 字节，还要多启动一个 kernel、多分配一块 M×K 的 FP32 显存。本 PR 让量化 kernel 直接写出 e4m3，每个元素只需 3 字节，结果不变。

**单算子**：量化快 2.9–3.7 倍，结果逐位一致；每个去噪步的激活量化从 1.50 s 降到 0.46 s。

**端到端**：

| 组 | 不加 PR | 加 #1774 | 变化 |
| --- | --- | --- | --- |
| B | 1089.1 s | 1063.6 s | −25.5 s（−2.3%） |
| F | 195.4 s | 191.3 s | −4.1 s（−2.1%） |

B 上，去掉 FP32 临时张量后，新序列长度的第一条请求不再显存不足（9 条从成功 7 条变成全部成功）。

### #1775：RDNA4 用一个调好的 FP8 GEMM 配置，修两个崩溃

**改了什么**：

1. **RDNA4 的 FP8 GEMM 配置**：RDNA4 每个 workgroup 只有 64 KB 的 LDS，`fp8-triton` 的四个默认候选里只有一个能编译，但 autotune 每遇到一个新的序列长度都会把整个列表跑一遍，既耗时间，又在第一条请求时多占好几 GB 显存。现在由 `lightx2v_platform` 在 gfx1200/gfx1201 上直接给出一个调好的配置（`128x256x64`，2 级流水），跳过 autotune；其他平台不变。
2. **行偏移改成 64 位**：M×N 超过 2³¹ 时，int32 的地址偏移会溢出，kernel 崩溃（768×1344 下 260 帧以上的视频就会遇到）。
3. **scale/bias 加载加 mask**：原来会读越界，在某些内存布局下会崩溃。

**单算子**：FP8 GEMM 快 1.12–1.20 倍，结果逐位一致；每个 DiT block 的 6 个 FP8 GEMM 从 140.0 ms 降到 120.9 ms；上面两个崩溃都修好了。

**端到端**：

| 组 | 不加 PR | 加 #1775 | 变化 |
| --- | --- | --- | --- |
| B | 1089.1 s | 1069.1 s | −20.1 s（−1.8%） |
| F | 195.4 s | 192.8 s | −2.6 s（−1.4%） |

新序列长度（用例 08、19）：不加 PR 时，F 的 6 条全部显存不足，B 的每个新长度第一条显存不足；加 #1775 后全部跑完。显存峰值 F 从 32,532 MiB 降到 27,112 MiB，B 从 32,553 MiB 降到 25,044 MiB。

### #1776：视频 VAE 允许用 `aiter_attn`

**改了什么**：MiniMax-H3 视频 VAE 按 tile 做注意力，原来只能选 `torch_sdpa` 等几种。在 ROCm 上默认的 `torch_sdpa` 比较慢，本 PR 让视频 VAE 可以用 aiter 的 CK FMHA（`aiter_attn`），并让 `aiter_attn` 支持不带 `cu_seqlens` 的 4-D 输入。用法是在配置里设 `"vae_attn_type": "aiter_attn"`。

**单算子**：VAE 的注意力快 2.0–2.2 倍。

**端到端**：

| 组 | 不加 PR | 加 #1776 | 变化 |
| --- | --- | --- | --- |
| A | 1181.7 s | 1181.2 s | −0.5 s（−0.04%） |
| B | 1089.1 s | 1087.6 s | −1.6 s（−0.1%） |
| E | 208.5 s | 205.8 s | −2.7 s（−1.3%） |
| F | 195.4 s | 193.3 s | −2.2 s（−1.1%） |

VAE 解码阶段快 1.9–2.9 s。收益是固定的几秒，所以在 29 步的 A、B 上占比很小。A 的端到端只少了 0.5 s，是因为这一轮的去噪阶段（本 PR 没有改动）正好偏慢，抵掉了 VAE 阶段省下的 1.9 s 的大半；同一版本内，29 步去噪每条之间本来就会差 3–5 s。

### #1798：DiT 注意力的输入改用 bhsd 布局

**改了什么**：DiT 的注意力用 aiter 的 CK FMHA（`aiter_attn`），q/k/v 以 bshd 布局（`[S, H, D]`）传入。CK 在 gfx11/gfx12 上本来就支持"按 head 优先"的调度：同一个 head 的 Q tile 一起跑，这个 head 的 K/V 能留在缓存里复用。但它只在输入是 bhsd 布局（每个 head 的序列各自连续存放）时才启用。bshd 输入时，同时在跑的 workgroup 要读全部 56 个 head 的 K/V，P2 下一共 1.09 GB，远超 gfx1201 的 8 MB L2 和 64 MB 末级缓存。

本 PR 在 gfx1200/gfx1201 上、对 K/V 超过 64 MiB 的单条序列生效：先把 q/k/v 拷成 bhsd 布局，再以跨步视图传给 aiter，CK 就会自动按 head 优先调度。输出仍是原来的布局，不用拷回。调用期间要多占 3 份 q/k/v 大小的显存（P2 下约 1.5 GB），显存不够时只拷 q，再不够就照原样调用。只改了 `lightx2v_platform/ops/attn/amd_rocm/flash_attn.py`，其他平台不受影响。

**单算子**（P2 的 DiT 注意力，37869 个 token，56 头 × 128）：一次调用从 511.5 ms 降到 422.3 ms，快 1.21 倍，输出逐位一致；只拷 q 时是 431.3 ms（1.19 倍）。不算拷贝，kernel 本身从 80 TFLOPS 提到 100 TFLOPS。

**端到端**：

| 组 | 不加 PR（main + #1771） | 加 #1798 | 变化 | 每步去噪 |
| --- | --- | --- | --- | --- |
| A | 1187.6 s | 1068.2 s | −119.5 s（−10.1%） | 39.61 → 35.48 s |
| B | 1093.8 s | 981.8 s | −112.0 s（−10.2%） | 36.33 → 32.48 s |
| E | 209.3 s | 194.4 s | −14.9 s（−7.1%） | 42.21 → 38.56 s |
| F | 196.5 s | 181.3 s | −15.2 s（−7.7%） | 39.06 → 35.23 s |

- 每步去噪快 3.7–4.1 s，VAE 解码时间不变。E 组用例 01 实测，DiT 输出的 latent、解码出的视频和音频都和不加时逐位一致。
- B：不加时每个新序列长度的第一条显存不足，用剩下的 7 条；加了以后 9 条都跑完，1 条受干扰，用 8 条。F：和其他几项一样只比用例 01（各 3 条）。
- 加了以后，B、F 在新序列长度上的显存不足反而少了（F 的用例 08、19 全部跑通），但 F 的显存峰值是 32,344 MiB，离上限只差约 280 MiB。这应该是缓存分配器的偶然效果，不算本 PR 的收益。E 的显存峰值从 25,631 MiB 升到 26,813 MiB，其他组没有升高。
- 测试队列中途断过一次，A 组的"不加"和"加"分别在两张卡（HIP 5、HIP 0）上、相隔几小时测的；E、F、B 都在同一张卡（HIP 4）上连续测完。

## 测试方法

- **端到端对比**：
  - "不加 PR" = LightX2V main `196db6b7` 加 #1771（不打 #1771，main 在 AMD 上解码音频会崩，跑不完）；每个 PR 的版本 = 它再加这一个 PR。只测这个 PR 影响到的组。
  - 同一张 R9700，12-02 到 12-03 顺序跑；测法和 baseline 相同：用例 01、08、19 各 3 次，先预热 1 次，取中位数，扣除 KFD 驱逐时间，去掉受干扰的请求。
  - E、F 用 `lora_mode: separate`，和 baseline 的动态 LoRA 一致。只有 #1776 那一轮打开 `vae_attn_type: aiter_attn`。
  - F 组：除了加 #1775 的那一轮，用例 08、19 几乎都显存不足（每轮 9 条只成功 3–4 条），所以 F 的对比只用用例 01（每个版本 3 条）。
  - #1771：不打它跑不完，所以用同一棵代码树、把音频激活改走 PyTorch 模块作为对照。
- **#1798 和 TL;DR 的"现在"**（12-07 至 12-08）：每组连续跑三个版本：不加 PR（main `196db6b7` + #1771）、加 #1798、main + 六个 PR（TL;DR 用，VAE 也用 `aiter_attn`）。测法同上；E、F、B 三组和 TL;DR 的四组都在同一张卡（HIP 4）上测。
- **测试容器**：12-05 机器重启后测试容器被删了，按原来的镜像（digest 不变）和原来的包版本重建（`tools/rebuild_container_rocm.sh`），重建后跑出的结果和重建前逐位一致。
- **单算子**：来自各 PR 的描述。前五个在 main `83a424ac` 上，M = 37869（P2 的 DiT 序列长度），3 次预热后 10 次调用的平均；#1798 在 main `196db6b7` 上，2 次预热后 5 次调用的中位数。

## 数据位置

都在 R9700 机器的 `/home/yuygao/minimaxh3-lightx2v-test/h3_bench_repro_kit/` 下：

- baseline：`results/s2opt/`；现在：`results/lx6_all/`；只打五个 PR 时：`results/lx_all/`。
- 每个 PR 的端到端：`results/lp_base/`（不加 PR）、`results/lp_base2/`（F 组的不加 PR）、`results/lp_fix0_torch/`（#1771 的 PyTorch 对照）、`results/lp_pr1/` 到 `results/lp_pr4/`（#1772、#1774、#1775、#1776）。
- #1798：端到端 `results/lp6_base/`（不加 PR）、`results/lp6_pr5/`（加 #1798）；单算子 `logs/validate/attn_bhsd_probe.json`、`logs/validate/attn_bhsd_apply_check.json`。
- 各代码树的组成：`logs/prs/latest_*_tree.txt`；运行脚本：`logs/prs/run_latest_all.sh`、`logs/prs/run_latest_per_pr2.sh`、`logs/prs/run_pr5_formal.sh`、`logs/prs/run_pr5_formal_A.sh`。
- PR 描述：`logs/prs/main/*.md`（英文）和 `*.zh.md`（中文）；#1798 是 `logs/prs/main/pr5_aiter_attn_head_major.*`（含补丁）。
