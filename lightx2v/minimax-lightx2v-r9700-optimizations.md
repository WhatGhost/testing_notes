# MiniMax-H3（LightX2V）在 R9700 上的优化

> 机器：AMD Radeon AI PRO R9700（gfx1201，32 GB），单卡；ROCm 7.2.4、torch 2.10.0、Triton 3.6.0、amd-aiter 0.1.21。
> 场景：MiniMax-H3 文生音视频（t2av），P2 规格 768×1344、124 帧（约 5 秒）。
> 最后更新：2026-12-03。

## TL;DR

每条视频的端到端耗时：

| 组 | 配置 | baseline | 现在 | 变化 | RTX 5090 | R9700 / 5090（baseline → 现在） |
| --- | --- | --- | --- | --- | --- | --- |
| A | BF16，29 步 | 1207.3 s | 1180.3 s | −2.2% | 412.3 s | 2.93× → 2.86× |
| B | FP8（`fp8-triton`），29 步 | 1115.4 s | 1035.7 s | −7.1% | 298.1 s | 3.74× → 3.47× |
| E | BF16，4 步 LoRA | 214.2 s | 200.4 s | −6.4% | 80.7 s | 2.65× → 2.48× |
| F | FP8（`fp8-triton`），4 步 LoRA | 200.6 s | 181.1 s | −9.7% | 50.8 s | 3.95× → 3.56× |

- **baseline**：LightX2V `e8ddf40`（2026-11-10，和 5090 测试是同一个版本），已经包含只改配置的那一轮优化（RMSNorm 用 `one-pass`，RoPE 用 `minimax_h3_triton_rope`），11-24 测。
- **现在**：LightX2V main `196db6b7`（2026-12-01）加上下面五个 PR，12-01 至 12-02 测。两个版本之间隔了上游 57 个 commit，所以"变化"里也包含上游自己的改动。每个 PR 自己的收益见下一节，是在同一个 main 版本上和"不加 PR"对比得到的。
- **5090**：来自 5090 测试报告，版本 `e8ddf40`。5090 的 B 用 `fp8-sgl`；F 用 FP16 累加的 FP8 加 FP8 VAE（新序列长度的第一条约 57.5 s）。
- **测法**：同一张 R9700，用例 01、08、19 各 3 次（先预热 1 次），取中位数；扣除 KFD 驱逐时间，去掉受干扰的请求。

## 五个 PR

五个 PR 都在 2026-12-01 提交到 ModelTC/LightX2V，目前都在等 review。

| PR | 改了什么 | 影响的组 | 端到端收益（main 上，和不加 PR 比） |
| --- | --- | --- | --- |
| [#1771](https://github.com/ModelTC/LightX2V/pull/1771) | 音频 VAE 的融合 kernel 改用可移植的 libdevice | A、B、E、F | 修好 main 在 AMD 上解码音频的崩溃；每条视频快 0.9–1.7 s |
| [#1772](https://github.com/ModelTC/LightX2V/pull/1772) | LoRA 的 up 投影直接累加进主 GEMM 的输出 | E、F | E −2.6%，F −2.8% |
| [#1774](https://github.com/ModelTC/LightX2V/pull/1774) | FP8 激活量化直接写出 e4m3 | B、F | B −2.3%，F −2.1% |
| [#1775](https://github.com/ModelTC/LightX2V/pull/1775) | RDNA4 用一个调好的 FP8 GEMM 配置，修两个崩溃 | B、F | B −1.8%，F −1.4%；新序列长度不再显存不足 |
| [#1776](https://github.com/ModelTC/LightX2V/pull/1776) | 视频 VAE 允许用 `aiter_attn` | A、B、E、F | A −0.04%，B −0.1%，E −1.3%，F −1.1% |

单算子数字来自各 PR 的描述，在 main `83a424ac` 上测（3 次预热后 10 次调用的平均）；端到端数字在 main `196db6b7` 上测，测法见最后一节。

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

## 测试方法

- **端到端对比**：
  - "不加 PR" = LightX2V main `196db6b7` 加 #1771（不打 #1771，main 在 AMD 上解码音频会崩，跑不完）；每个 PR 的版本 = 它再加这一个 PR。只测这个 PR 影响到的组。
  - 同一张 R9700，12-02 到 12-03 顺序跑；测法和 baseline 相同：用例 01、08、19 各 3 次，先预热 1 次，取中位数，扣除 KFD 驱逐时间，去掉受干扰的请求。
  - E、F 用 `lora_mode: separate`，和 baseline 的动态 LoRA 一致。只有 #1776 那一轮打开 `vae_attn_type: aiter_attn`。
  - F 组：除了加 #1775 的那一轮，用例 08、19 几乎都显存不足（每轮 9 条只成功 3–4 条），所以 F 的对比只用用例 01（每个版本 3 条）。
  - #1771：不打它跑不完，所以用同一棵代码树、把音频激活改走 PyTorch 模块作为对照。
- **单算子**：来自各 PR 的描述，main `83a424ac`，M = 37869（P2 的 DiT 序列长度），3 次预热后 10 次调用的平均。

## 数据位置

都在 R9700 机器的 `/home/yuygao/minimaxh3-lightx2v-test/h3_bench_repro_kit/` 下：

- baseline：`results/s2opt/`；现在：`results/lx_all/`。
- 每个 PR 的端到端：`results/lp_base/`（不加 PR）、`results/lp_base2/`（F 组的不加 PR）、`results/lp_fix0_torch/`（#1771 的 PyTorch 对照）、`results/lp_pr1/` 到 `results/lp_pr4/`（#1772、#1774、#1775、#1776）。
- 各代码树的组成：`logs/prs/latest_*_tree.txt`；运行脚本：`logs/prs/run_latest_all.sh`、`logs/prs/run_latest_per_pr2.sh`。
- PR 描述：`logs/prs/main/*.md`（英文）和 `*.zh.md`（中文）。
