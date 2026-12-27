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
3. 查 `injection_final` 的 `sid`、`u`、`app`、`route` 和 `result`。`ax/verified` 表示已回读光标和写入内容，`cg/posted` 仅表示按键已发送，`unchanged` 表示草稿已等于定稿。目标不稳定、选区冲突和回读失败可查 `injection_target_conflict`、`injection_write_uncertain` 和 `recovery_text_cached`。

以上事件不记录窗口标题、网址、光标附近文字、原文或译文。单独的 `injection_pending_discarded_by_user_input` 不能证明有定稿丢失。

## daemon.log 记什么

| 级别 | 示例 |
|------|------|
| INFO | `daemon listening` · `loading model` · `VAD threshold=…` · `session_started/stopped` · `listening=True/False` |
| DEBUG | `-v` 时 utterance 边界、client 连接 |
| 已过滤 | httpx 请求、HF 下载进度条、tqdm 行 |

启用 DEBUG：`python -m asr_daemon -v`

## 听写体验指标

| 文件与事件 | 字段 | 统计口径 |
|---|---|---|
| `macapp.log` · `final` | `speech_end_to_write_ms` | 从 VAD 最后一个人声块的采集时间到 Swift 确认定稿写入成功，单位为毫秒。包含断句、推理和注入等待。已有相同草稿时记定稿确认时间。被拦截、失败或缺少有效时间戳时不计。 |
| `daemon.log` · `speech_resume` | `resume_gap_ms` | 同一听写会话内，从上一段有效人声结束到下一段有效人声开始的音频时长，单位为毫秒。句内和跨句均记录，`u` 是恢复说话时的语句编号。跨句排除新句起音确认所需时间，录音重置、音频缺失或主动丢弃时断开统计。 |
| `daemon.log` · `final_metrics` | `encoder_reuse_ratio` | 每句累计复用的 Mel 帧数除以累计请求编码的 Mel 帧数，范围 0–1。包含草稿、封窗、预取、重试和定稿的实际解码调用，整份候选直接复用不重复计数。无编码帧时省略。 |

停嘴时间由 VAD 估计，写入时间以注入层成功返回为准，屏幕绘制可能稍晚。复用比例仅衡量音频编码器的输入帧，不表示 KV 命中率或 GPU 节省比例。三个指标都不记录音频或识别文本。

## Git

```
log/*
!log/.gitkeep
```

本地日志不提交。
