# MiniMax-H3（LightX2V）在 R9700 上的下一轮加速候选

记录于 2026-12-17，汇总截至 12-16 的原始候选、补测和独立复核。本文记录的是**待验证的方向**，其中第 1、2、3、6、9 项已完成（截至 2026-12-25）。已完成的改动和正式结果见[优化记录](minimax-lightx2v-r9700-optimizations.md)。

## 对照和估算方法

- 单卡 R9700（gfx1201，32 GB），ROCm 7.2.4、PyTorch 2.10.0、Triton 3.6.0、amd-aiter 0.1.21。P2：t2av，768×1344、124 帧。代码为 `196db6b7` 加六个 PR，配置 `Lv_*`，VAE 常驻 GPU 且开 `vae_use_compile`。
- 12-15 至 12-16 的端到端中位数：A（BF16，29 步）1061.02 s，B（FP8，29 步）915.61 s，E（BF16，4 步 LoRA）176.78 s，F（FP8，4 步 LoRA）156.40 s。这里的 BF16/FP8 指 DiT 线性层，四组的注意力均为 BF16。有效请求依次为 9、9、8、9 条，沿用原记录的 KFD 修正和常驻进程豁免。
- E 的单步采样中，36.85 s 里注意力 kernel 占 21.20 s，主矩阵乘约 11.73 s，LoRA 矩阵乘约 1.40 s。主干每步 50 个长序列块；两次短文本注意力不计入长序列加速。单步节省乘以步数，再除以上面各组的时间，得到**推算的耗时降幅**。不同时间、不同卡上的单测不能代替端到端对照。
- 下面路径相对 R9700 机器上的 `h3_bench_repro_kit/`。基准见 `results/lv_exp/`、`logs/vaeopt/summary.txt`、`logs/prs/latest_all6_tree.txt`。补测在 `logs/review_self/`，独立复核在 `logs/review_fable2/`（下文未写目录的文件均在此处）。

## 验证顺序

### 1. DiT 的 CK FP8 注意力（已完成，改代码，输出会变）

**结果（2026-12-23）**：已实现为可选的注意力后端，提交了 [LightX2V #1872](https://github.com/ModelTC/LightX2V/pull/1872)，等待合入。同卡对照的端到端降幅是 A 17.7%、B 20.6%、E 14.8%、F 16.7%，比下面的推算略高。50 层全部用 FP8 通过了人工盲评，所以没有再单独评最后一层保留 BF16 的方案。正式结果见[优化记录](minimax-lightx2v-r9700-optimizations.md)的 #1872 一节，下面是立项时的记录。

沿用 [LightX2V #1798](https://github.com/ModelTC/LightX2V/pull/1798) 的 head-major 布局。将 Q/K/V 按张量量化为 E4M3，同时写入按 head 连续的存储，用 aiter 的 `flash_attn_varlen_fp8_pertensor_func` 输出 BF16。量化前可按 head、通道沿序列对 K 去均值。仅在显式启用时替换长序列 DiT 自注意力，保留 BF16 回退，不改变 VAE 和短文本路径。

- **单算子实测**：P2 形状（37869 个 token，56 头 × 128），FP8 纯 kernel 从 bshd 的 507.1 ms 降至 bhsd 的 287.3 ms。含布局和量化的完整调用：现用 BF16 419.0 ms，FP8 299.5 ms，FP8 加 K 去均值 301.6 ms。首次 JIT 另计。
- **推算**：加 K 去均值后省 5.87 s/步，A/B/E/F 约省 16.0% / 18.6% / 13.3% / 15.0%。不是正式端到端结果。
- **误差**：真实输入 7 层 × 2 步，每组抽 8 头，相对 FP32 的 L2 误差中位数由 FP8 的 3.39% 降到去均值后的 3.05%；最后一层（索引 49）最高 6.64%。建议比较全 50 层 FP8 和最后一层保留 BF16，两者独立评估。
- **证据边界**：组合树的采样请求因测试钩子在 VAE 阶段报错，只有 DiT profile。`LightX2V-latest-pr5` 上用例 01、seed 42 跑通一条 E，相对旧的同树 BF16 样例，视频/音频 latent 相对 L2 为 0.301/0.097，视频 PSNR 23.57 dB，音频 SI-SNR 约 14 dB。该次没有预热且第 4 步停顿，不能用于归因。需要同树同卡、有预热的速度对照，以及 4 步和 29 步、多提示词、多种子的运动、对白、音画同步与质量检查。
- 数据：`e2e_base/dit_call2_summary.json`、`attn_probe1_ck_fly.json`、`attn_probe2.json`、`attn_real_eval.json`、`e2e_fp8attn/compare_vs_sm_pr5b.json`、`e2e_fp8attn/step_seconds.json`。原型：`fp8_attn_proto.py`。

### 1.1 自己写 FP8 注意力 kernel（下一个候选，改代码，输出会变）

第 1 项调用的是 AITER 里的 CK 通用 kernel，真实输入上单次 305 ms。[LightX2V #1583](https://github.com/ModelTC/LightX2V/pull/1583) 专门为这张卡手写了 INT8 kernel，单次 226 ms。把它一步步改成 CK 的写法后，耗时回到 302 ms，说明它快在写法，不在 INT8。所以可以按同样的思路，自己写一个 FP8 kernel。

- **关键写法**（括号里是逐步改造时测到的影响）：
  - 每个工作组处理 256 条 query，CK 的 FP8 配置只有 64 条。更多 query 共用同一批 K/V，少读很多次（省 54 ms）。
  - softmax 在对数域里直接得到 FP8 概率，不逐个算指数（省 26 ms）。
  - 16×16 的概率块全是零时，跳过后面的 P·V（约省 2 ms，随数据变化）。
- **预期**：同样的写法、Q/K 用 FP8 时实测 220 ms，比第 1 项快 85 ms。折算每步省 4.2 s，A/B/E/F 在第 1 项的基础上约再省 14% / 17% / 11% / 13%。这是单算子推算，不是端到端结果。
- **精度**：14 组真实输入上，误差中位数是第 1 项 3.05%，同样写法的 FP8 2.37%、INT8 1.26%。两种类型速度接近而 INT8 更准，开工前先定用哪种。
- **注意**：求 K 均值要用确定性的求和，否则同一种子的结果不可复现；短序列（约 3000–4000 个 token 以下）仍用 BF16；#1583 是别人的 PR，先和作者沟通，或者独立实现。
- **另一条路**：改 CK 的配置。gfx12 上它的 BF16 每组处理 128 条 query，FP8 只有 64 条，可以先试把 FP8 也改成 128 条。需要改 AITER，收益没测。
- 数据：`logs/hip_sage_1583/` 下的 `op_bench_20261223_134328/`、`variants_bench2_20261223_140654/`、`accuracy_20261223_141800/`、`determinism_20261223_160204/`。

### 2. 宽行 one-pass RMSNorm 分块（已完成，小改动）

**结果（2026-12-24）**：已提交 [LightX2V #1879](https://github.com/ModelTC/LightX2V/pull/1879)，等待合入。单次从 5.25 ms 降到 1.56 ms，新序列长度的首次编译从 9.2 s 降到 0.11 s，H3 输出逐位一致。端到端见[优化记录](minimax-lightx2v-r9700-optimizations.md)。下面是立项时的记录。

仅对 norm1/2（行宽 5376）把每个 Triton program 的行数从 16 调到 1、2 或 4，保留 4 warps。单算子 5.663 → 1.550–1.567 ms，所测输入逐位一致，折算约省 0.41 s/步。窄行 Q/K 不全局改成 `torch_native`。另可单独测序列长度改成运行时参数对新形状首次编译的影响。见 `rmsnorm_probe.json`。

### 3. 视频 VAE 的 FFN 下投影（已完成，改代码）

**结果（2026-12-25）**：已提交 [LightX2V #1888](https://github.com/ModelTC/LightX2V/pull/1888)，等待合入。用的是"代码"方案：加载时把下投影权重改成按列存，没有用 TunableOp 表。只测解码快约 10%–18%，每条请求省 3.2–3.8 s（E 2.5%、F 3.0%、A 0.4%、B 0.5%），输出逐位一致。慢的原因也查清了：输入和权重的行距都正好是 16 KiB，默认 kernel 碰到这个行距会变慢。端到端见[优化记录](minimax-lightx2v-r9700-optimizations.md)。下面是立项时的记录。

FP16 下投影（M=1797、K=8192、N=2048）在当前栈的默认选核只有约 51 TFLOPS。

- **配置**：只加载视频 VAE 的 TunableOp 离线结果，关闭在线搜索。真实视频解码三次中位数 24.998 → 22.001 s，视频、uint8 帧和音频哈希一致。调优表绑定软件版本和形状。见 `vae_probe_base.json`、`vae_probe_tunable_csv.json`、`vae_tunableop_video_only0.csv`。
- **代码**：只预转置下投影权重，单算子 1.184 → 0.521 ms，逐位一致。按 36 层 × 196 个 tile 推算省 4.68 s/条，需实测编译后完整解码。上投影预转置反而变慢。另一套 PyTorch/ROCm 10.1 组合的同形状默认已达 110.6 TFLOPS。见 `logs/review_self/gemm_layout_probe.json`、`rocm_ver_gemm_1010.json`。

两种方案针对同一瓶颈，不能相加。下一步应同卡比较默认、离线表和只预转置下投影。

### 4. DiT 小算子融合（改代码）

**进展（2026-12-23）**：
- SwiGLU 融合：上游已经做了，R9700 也在用。
- RMSNorm + AdaLN 融合：上游写好了 kernel，但只给 NVIDIA 开。在 R9700 上实测能直接用，比原来每步省 0.56 s；有了第 2 项之后，只能再多省约 0.2 s，而且输出会变，先不做。
- 融合 QKV（`use_fused_qkv`）：实测没有提速。
- 还没做的：Q/K 归一化 + RoPE + 布局写入，以及 SwiGLU 直接量化到 FP8。

下面是立项时的记录。

按单算子原型折算：RMSNorm + AdaLN 调制省 0.57 s/步（**包含第 2 项**），Q/K 归一化 + RoPE + bhsd 写入省 0.47 s/步，SwiGLU 省 0.20 s/步，SwiGLU 直接量化到 FP8 省 0.35 s/步，B/F 的 Q/K/V 共用输入量化省 0.15 s/步。Q/K 约百万分之三的值有舍入差异。

保留 BF16 注意力时，A/E 合计约 1.24 s/步、B 约 1.54 s/步、F 保守按 1.39 s/步。F 的动态 LoRA 还需要量化前的 BF16 输入，不能直接用只写 FP8 的原型。`use_fused_qkv` 可先测，注意它与 `use_fused_qkv_norm_rope` 是两个开关。若改用第 1 项，不再重复计算布局写入收益。见 `smallops_probe.json`、`smallops_proto.py`。

### 5. DPCache（A/B，配置与校准，输出会变）

保留 29 步调度，选部分步计算主干，其余用历史外推。若预算为 14 次，忽略预测、缓存传输和前后处理，理论降幅约 50%。上游 14 步样例用的是多卡 ref2av 和稀疏注意力，不是本机 t2av 实测。先从更高预算开始，按权重、规格和注意力实现分别校准，测质量曲线。与第 1 项组合时只计实际执行主干的步数。见 LightX2V `configs/minimax_h3/decache/` 及 `lightx2v/models/networks/minimax_h3/infer/feature_caching/dpcache/`。

### 6. VAE tile 批处理（已完成，改代码）

**结果（2026-12-24）**：已提交 [LightX2V #1880](https://github.com/ModelTC/LightX2V/pull/1880)，等待合入。每次解 28 块时，只测解码从 24.6 s 降到 22.4 s，整条请求省 0.9–2.5 s。再加上第 3 项，解码从 22.3 s 降到 18.8 s。端到端见[优化记录](minimax-lightx2v-r9700-optimizations.md)。下面是立项时的记录。

保留 256×256 的 tile 尺寸，7 块/28 块一批，真实视频解码分别为 23.55/22.60 s（各两次），同卡另一进程的逐块对照约 25.00 s。28 块与逐块输出 PSNR 85.1 dB，非逐位一致。先完成第 3 项，再为批量形状调优并测增量、尾批和显存。见 `vae_batch_probe.json`。

### 7. FP8 视频 VAE（改代码及转换权重，输出会变）

随机矩阵微基准含激活量化，线性层总耗时外推 19.98 → 10.92 s/条，并非完整解码。下投影贡献约 4.83 s，第 3 项已经解决了这部分，剩下的收益要重新估算。优先在 F 上试只量化 FFN 上投影、下投影保留调优后的 FP16，然后检查真实权重、编译兼容性和视频质量。见 `vae_fp8_gemm_probe.json`。

### 8. LoRA 策略（E/F）

同卡用例 01，扣除驱逐后 `separate` → `consumer`：E 176.432 → 174.467 s，F 156.509 → 155.925 s，各一条有效请求，峰值多约 2 GiB。需复测，不能与 SwiGLU 融合重复计。合并权重只考虑非量化的 E；抽样中 BF16 合并误差范数平均达更新范数的 58%，不能仅凭此认定画质损失原因。把 LoRA 上投影拼进 GEMM 的 K 维仍是假设。见 `logs/review_self/run_e_probes.log`、`logs/review_self/run_f_probes.log`、`lora_merge_rounding.json`。

### 9. MP4 编码线程（已完成，只改配置）

**结果（2026-12-23）**：上游已经支持，在 `video_codec_options` 里加 `"thread_type": "frame"` 即可。新版 main 边解码边编码，请求只等收尾，所以每条只省 0.06–0.08 s。下面是立项时的记录。

PyAV 的 `stream.thread_type = "AUTO"` 在纯视频编码循环初测为 1.60 → 0.77 s（三次中位数，控制台记录，复测脚本 `logs/review_self/encode_probe2.py`）。模型张量不变，码流可能变化；仍需测音频封装、时间戳和并发 CPU 开销。

## 暂缓与排除

- **有条件再测**：304×320 tile 会改变画面，旧版 `results/prof/` 的收益不能套用到当前 VAE；稀疏注意力需适配 gfx1201。序列并行、VAE 并行另测 RCCL、主机内存和总卡时。温度与频率只观察到相关性，未做受控实验。KFD 驱逐已从基准中扣除，避免重复计入。R9700 推荐配置待方案定型再整理。
- **不优先**：已试的 FlyDSL、Triton BF16 和 Sage INT8 注意力均慢于 CK BF16 bhsd；FP8 `to_q` 调参约 1% 的单算子空间，BF16 TunableOp 仅完成一个形状，未见稳定收益。E 组 DiT compile 单样本只差 0.085 s，显存峰值多 4170 MiB。保留已生效的 VAE compile，暂不投入整模常驻、HIP Graph、全局切换 RMSNorm 或旧 FP8 GEMM 后端。见 `attn_probe1_*.json`、`gemm_probe_fp8_toq.json`、`dit_tunable_probe.log`、`logs/review_self/run_e_probes.log`。
