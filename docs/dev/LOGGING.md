# 运行时日志约定

> 对齐 SDD §11：**不记录识别全文**；默认只保留关键生命周期与错误。

## 日志文件

| 文件 | 组件 | 说明 |
|------|------|------|
| `log/daemon.log` | `asr_daemon` | 模型加载、VAD 校准、session 起止 |
| `log/macapp.log` | `MacApp` | 启动、daemon 状态机、听写起止、错误 |
| `log/asr.log` | 预留 | 独立脚本可选 |

## macapp.log 记什么

| 级别 | 示例 |
|------|------|
| INFO | `launch trusted=true` · `daemon_state loading -> ready` · `live_dictation_started` · `final len=12` |
| WARN | 辅助功能未授权 |
| ERROR | daemon 启动失败、IPC 错误 |

**不记录**：每次 partial 注入细节、每次 App 激活、socket 连接、pending 状态机内部步骤。

### 跨应用定稿排查

1. 在 `daemon.log` 按时间和语句编号 `u` 查 `final_metrics`。若 `final_len=0` 且有 `translate_rejected:lost_negation`，翻译校验未通过，该句不会送往输入框。预取和重试可能产生多条警告，按定稿统计。
2. 在 `macapp.log` 查同一时段和会话的 `translation_retarget`。定稿前目标变化时记录 `change=app|field` 和前后应用的 bundle ID。没有此事件也可能发生过切换，例如第一份草稿就已在新应用中出现。
3. 查 `injection_final` 的 `sid`、`u`、`app`、`route` 和 `result`。`appkit/verified` 表示本进程窗口（如设置热词框）通过主线程单次原子事务完成并同轮次校验，`ax/verified` 表示外部应用已回读光标和写入内容，`cg/posted` 仅表示按键已发送，`unchanged` 表示草稿已等于定稿。目标不稳定、选区冲突和回读失败可查 `injection_target_conflict`、`injection_write_uncertain` 和 `recovery_text_cached`。

以上事件不记录窗口标题、网址、光标附近文字、原文或译文。单独的 `injection_pending_discarded_by_user_input` 不能证明有定稿丢失。

## daemon.log 记什么

| 级别 | 示例 |
|------|------|
| INFO | `daemon listening` · `loading model` · `VAD threshold=…` · `session_started/stopped` · `listening=True/False` |
| DEBUG | `-v` 时 utterance 边界、client 连接 |
| 已过滤 | httpx 请求、HF 下载进度条、tqdm 行 |

启用 DEBUG：`python -m asr_daemon -v`

### 跨语种翻译机械断尾与长度观测

按 `final_metrics u=...` 查实际定稿。首译使用 `tr_` 前缀，重试使用 `tr_retry_` 前缀。只记录本句最终采用的处理路径，包括预取命中。一次定稿最多附带两组候选指标，不能按候选数统计写入次数。

| 字段 | 含义 |
|---|---|
| `tr_src`、`tr_cand`、`tr_ratio` | 送给翻译模型的清洗后原文有效长度、候选译文有效长度、两者长度比（两侧均剔除空白和常见标点）。原始识别长度另见 `raw_len`。 |
| `tr_floor`、`tr_soft` | 长中文的硬下限按有效长度的 60% 计算，软重试门槛按汉字数 × 0.95 加其他字符数 × 0.65 计算。两者均向上取整。例如 37 个汉字对应 23 和 36 个有效字符。短句和拉丁语源沿用原规则。 |
| `tr_tier`、`tr_eos` | `normal` / `short` 表示首译直接达标；`soft_short` 表示长度落在 `[tr_floor, tr_soft)`，其余检查通过时触发一次软重试；`concise_ok` 表示重试后完整收尾放行；`sentence_dropped` 表示多句输入检测到漏句或丢失问句，触发按句对齐修复；`no_eos`（附 `tr_eos=0`）表示未确认正常结束，包括达到生成上限、流式结束原因缺失或未知。缓存解码需命中 EOS，MLX 流式解码需返回 `stop`。`unfinished` 表示悬空尾词、残缺标点或新增的未闭合括号、引号，`below_floor` 表示低于 `0.60x` 极端坍缩底线。 |
| `tr_result`、`tr_ms` | 候选最终判定（包含 `ok`、`truncated`、`lost_protected_token`、`lost_negation`、`answered_question`、`untranslated_cjk` 等）及该轮解码耗时（毫秒，`tr_ms` 为首译，`tr_retry_ms` 为重试）。预取命中时 `final_metrics` 同步附带 `spec_asr_ms`（预取阶段尾音定稿 ASR 耗时）与 `spec_aborts`（换气续说触发预取让行次数）。 |

跨语种翻译保留目标文字、数字与术语、禁止指令和防抢答检查。多项明确禁令按否定分句核对，支持英文 `Do not … or …` 等共用否定的结构。只有首译仅因 `soft_short` 触发重试且重试未通过时，才可回用首译（`ok_concise`）。重试成功（`ok_retry`）只发送重试结果。一次定稿最多发送一份译文。

正常结束只能证明解码完成，不能保证语义完整。以上指标不记录原文、候选译文或光标附近文字。

## 听写体验指标

| 文件与事件 | 字段 | 统计口径 |
|---|---|---|
| `macapp.log` · `final` | `speech_end_to_write_ms` | 从 VAD 最后一个人声块的采集时间到 Swift 确认定稿写入成功，单位为毫秒。包含断句、推理和注入等待。已有相同草稿时记定稿确认时间。被拦截、失败或缺少有效时间戳时不计。 |
| `daemon.log` · `speech_resume` | `resume_gap_ms` | 同一听写会话内，从上一段有效人声结束到下一段有效人声开始的音频时长，单位为毫秒。句内和跨句均记录，`u` 是恢复说话时的语句编号。跨句排除新句起音确认所需时间，录音重置、音频缺失或主动丢弃时断开统计。 |
| `daemon.log` · `final_metrics` | `encoder_reuse_ratio` | 每句累计复用的 Mel 帧数除以累计请求编码的 Mel 帧数，范围 0–1。包含草稿、封窗、预取、重试和定稿的实际解码调用，整份候选直接复用不重复计数。无编码帧时省略。 |
| `daemon.log` · `mlx_cache_limit set` | `limit_mb`、`prev_mb` | 成功设置 MLX 可复用缓冲池上限后记录新值与原值，单位为 MiB。默认值为 128，可用 `MACOSASR_MLX_CACHE_LIMIT_MB` 覆盖。非正值跳过设置，保留 MLX 原有上限。此项不限制整个进程的内存，且守护进程在启动预载完成后会执行一次 `mx.clear_cache()` 回收一次性启动临时显存。 |
| `daemon.log` · `audio_encoder quantized` | `bits`、`group_size`、`layers`、`elapsed_ms` | 加载 `Qwen3-ASR` 后将 `audio_tower` 内未量化的 BF16 线性层按 `group_size=64` 原地量化时记录（默认 `bits=8`，可用 `MACOSASR_AUDIO_ENCODER_QUANT_BITS=0` 恢复原版 BF16；`Conv2d` 与 `LayerNorm` 保持原精度）。 |
| `daemon.log` · `daemon_ready` | `mem_mb`、`rss_mb` | 就绪时通过 `proc_pid_rusage(RUSAGE_INFO_V4)` 采样进程物理内存占用（`ri_phys_footprint`）和驻留集大小（`ri_resident_size`），单位为 MiB。采样不可用时不输出此事件。 |
| `daemon.log` · `final_metrics` | `mem_mb` | 定稿时采样的进程物理内存占用，单位为 MiB。采样不可用时省略该字段。 |

停嘴时间由 VAD 估计，写入时间以注入层成功返回为准，屏幕绘制可能稍晚。复用比例仅衡量音频编码器的输入帧，不表示 KV 命中率或 GPU 节省比例。以上指标都不记录音频或识别文本。

## Git

```
log/*
!log/.gitkeep
```

本地日志不提交。
