# macosAsr 开发进度（Living Log）

> 规格基线：**SDD v0.1.2**（设计参考；**以代码与根 README 为准**）  
> 分发目标：**GitHub 开源 + 开发者本机自建**（非 App Store）  
> 构建：**`scripts/build_macapp.sh`（swiftc）** — 无 Xcode 工程

## Current phase

设置热词框的听写通过主线程 AppKit 事务写入，写入前复核取消、焦点、选区和输入法组字状态，成功后才登记撤销。运行环境已移除 `onnxruntime` / `mlx-audio` / `scipy` / `miniaudio` / `flatbuffers` 五项重依赖，内置 Silero VAD 改为纯 CPU NumPy 推理（`asr/silero_numpy.py`，未知自定义图按需回退 CPU ORT 或 RMS，运行中异常一次性切 RMS 并复用已验证非人声帧估测底噪，严守停听不开麦隐私边界）；Qwen3-ASR 加载期就地 8-bit 量化 `AudioEncoder` 线性层；MLX 缓冲池上限默认 128 MiB 并在启动预热/预载后清池，内存指标与新环境变量见[日志约定](LOGGING.md)。

中文技术单位规范化默认开启，可在 Settings 独立关闭。普通定稿和静音预跑在拼接整句后共用 [unit_normalizer.py](../../asr/unit_normalizer.py)。顺稿和翻译使用规范化后的文本校验量值。见[转换、保护区和预取回归测试](../../tests/test_unit_normalizer.py)。

**v0.3.x 流式、顺稿与原生 HUD 体验** — 已完成全局 **⌥Z Toggle**、设置页热更新、后台注入、按需开麦、四项 ASR 核心突破，以及 Top 1 & Top 2 产品级体验升级：
1. 修复 `partial` 逐 BPE Token 吞空格 Bug，补齐句内跨窗 `committed` 前文接力与打断脏上下文清理
2. 落地 **Qwen3-ASR 原生 8s `AudioEncoder` 块缓存 + Assistant Prefix Rollback 流式引擎**（`asr/streaming_decoder.py`），32s 长句实测 `max_partial_ms=374ms`、0 次切窗对齐失败
3. 落地 **语义标点双速断句**（`asr/endpointing.py`）与 60 分位抗噪启动校准 + 空闲底噪向下自愈
4. 落地 **Settings 自定义热词词典热更新** + **可选本地屏幕/光标语境读取（默认关闭、跳过密码框）** + **短噪声 Prompt 回声幻觉过滤**
5. **Top 1 — 可选两档本地口语顺稿器**（`asr/oral_polisher.py`）：`Off`（默认，0 内存）与 `Local LLM`（规则 + `Qwen3-1.7B-4bit` + Prefix KV Cache + **Prompt-Lookup Copy-Speculative 无损推测解码** + 强数学守卫），热切换按需加载/卸载，实测顺稿 **`84–329 ms`** 且在静音期内被推测预跑完全隐藏
6. **Top 2 — 非抢焦可拖动黑曜石悬浮 HUD + 首次下载进度 + 噪音重校准**（`FloatingHUDController.swift`、`asr/model_download.py`）：7 柱实时声波、`Polishing…` 状态、菜单栏 `⏳ XX%` 与 `Recalibrate Noise…` 原地重校准
7. **Tier 1 + Tier 2 全链路提速与收口**：
   - `asr/streaming_decoder.py`：增量 Whisper STFT/Mel + **三层 Decoder KV 缓存**（静态提示词 + 单次前向因果切片冻结 8s 音频块 KV）+ 1-Pass Partial-Draft 推测校验 + 短音频 token 上限收紧与 prompt 回声早停
   - `asr/partial_engine.py`：静音期（`0.32s+`）后台推测预跑 `final + 顺稿`（实测 **100% 命中、`final_ms = 0.0–0.1 ms`**）+ `on_final` 后延迟清 GPU 缓存 + 首帧 `≥ 0.45s` 有效人声门槛防 `0.6s` 回声 + 并行底噪采样与单次原生预热（冷启动 **`6.9s → 3.5–3.7s`**）
   - `asr/endpointing.py`：闭合句末 `0.65s` 快通道甜点 + 闭合中文「……的。」结构断句（保留悬空定语/从句 `1.5s` 保护）
   - `MacApp/macosAsrApp/TextInjector.swift` & `scripts/build_macapp.sh`：Release `-O -whole-module-optimization` 编译 + 原子 AX 区间替换与 UTF-16 分块 `CGEvent` 注入（实测 `final → 落盘` 中位 `4 ms`）

8. **实时跨语种听写翻译（`Output Language`：中文 / 英语 / 法语）与体验收口**：Settings 与菜单栏支持即时热切换输出语言（`Chinese` / `English` / `French`）；当输出语言与识别语言不同时，复用常驻 `Qwen3-1.7B-4bit`（按目标语种独立 Prefix KV 缓存，0 额外模型内存）在静音窗内预跑地道口语翻译，配跨语种硬不变量守卫（严保技术标识符/品牌/多位数/小数，放宽 `0–20` 及整十数词与通用英文借词词形变化，M4 实机 31/31、真实听写 14/14 零误杀）与源语言前文隔离；光标处先实时流式出源语言、停嘴瞬间替换成目标语言（原生控件 `<1ms` 原子 AX、Electron/网页大段退格防丢键），`InjectionStateMachine` 按 `generation` 代际零竞态自动在连续英文/法文句间补 1 个空格；同步修复菜单栏切语言触发 `SettingsWindowController` 懒加载导致退出误清热词的 Bug，菜单栏与 HUD 自动显示 `→ EN / → FR / → ZH` 与 `Translating…` 防误开提示
9. **P2 高频痛点收口（零提示词 GPU 回声恢复 + 窗口感知翻译双域）**：
   - `asr/streaming_decoder.py` & `asr/partial_engine.py`：`_PROMPT_KV_CACHE` 升为每模型 4 槽位常驻（主提示词 KV 与空提示词 KV 同时热驻显存）+ `clear_decode_state()` 保留 GPU 已编码音频特征；任一 partial / prefetch / final 命中 `prompt_echo` 时原地 `~34 ms`（`cached_blocks=1, encoded=0`）零提示词重解恢复真说话或静默滤除呼吸杂音；单句连续 2 次回声自动对该句免提示词，并将慢起句检测窗扩至 `4.5s`
   - `asr/oral_polisher.py` & `asr_daemon/session.py`：新增 `detect_translation_domain()`，按当前窗口标题自动在 `general` 与预缓存 `technical`（IDE / 终端 / 代码编辑器）译域 KV 间零开销切换，且会话内点击输入框清理脏前文时仍保留窗口译域；同步完成 `Qwen3-ASR-1.7B-8bit` 实机验证（冷启 `4.19s`、`max_partial_ms ~300–360ms`、100% 命中静音预跑、`0` 次回声报警）
10. **跨语种草稿/终稿架构分离（灵动岛逐行平滑上滚 HUD 预览 + 零中文残留 + 翻译自愈护栏）**：
    - `asr_daemon/session.py` + `LiveDictationController.swift` + `InjectionStateMachine.swift`：`partial` 事件附带 `translation_active` 权威标记；跨语种听写时源语言流式草稿完全绕过目标输入框、仅通过 `noteObservedUtterance` 跟踪 ID 防中断错乱，`onFinal` 纯前向零退格注入译文与句间空格，根治 Electron 退格丢键与中途点击残留半截中文
    - `FloatingHUDController.swift`：新增 `HUDRollingDraftLayout` 与 `anchoredResizedPillOrigin`；跨语种开口说话时从 `188×32pt` 小胶囊锚定底边向上展开为固定 `300×82pt` 黑曜石灵动岛（顶部声波 + `ZH → EN` 角标 + 细分隔线 + 底部 `draftClipView` 2 行固定 `19pt` 行高视窗；前两行静止不动，换行至第 3 行及以上时以 `0.18s easeOut` 逐行平滑上推，零水平字符抖动，停嘴自动收拢回原胶囊）
    - `asr/oral_polisher.py` & `asr/partial_engine.py`：英文/法文译文零容忍残留汉字（`cjk == 0`）、拆分 `_TRANSLATION_META_PREFIXES` 消除「当然/好的/抱歉」自然起句误杀、以结构性技术标识 + 核心品牌 + 用户 `customHotwords` 精准界定保护词；中/英/法翻译提示词升级 `<text>...</text>` 数据隔离与多句长段/第二人称提问 few-shot，严格按序逐句直译、杜绝小模型代答提问或长段擅自汇总，并新增 `answered_question` 与 20+ 汉字防压缩下限护栏、一次携带失败原因的自愈纠偏重试、`max_tokens` 上限升至 `768` 以及无文本泄露的 `raw_len` 指标（164/164 Python 单测 + 16/16 注入自测 + 10/10 HUD 自测 + M4 实机 14/14 长段/提问回归及 26s–29s 真实口述全部一次通过）
11. **1B 局部底座优化 — Silero ONNX 神经网络 VAD + 可选 CoreAudio 听写自动静音**：
    - `asr/silero_numpy.py` + `asr/vad.py` + `asr/partial_engine.py` + `asr/config.py`：内置轻量 `silero_vad.onnx`（~2.2 MB），现已升级为纯 CPU NumPy + Apple Accelerate BLAS 推理（每 32 ms 帧 ~0.06 ms、零 `onnxruntime` 依赖、零 MLX GPU 竞争；通过 SHA-256 摘要锁定已验证图，未知自定义图按需回退环境内 CPU ORT 或 RMS，就绪前跑探针帧校验并复位，运行中异常一次性切 RMS 且复用已验证非人声帧估测底噪、停听后绝不私自开麦）；桥接 20 ms 音频块至 512 采样点 + 64 采样点上下文并加入 `0.50/0.35` 双阈值迟滞，精准拦截敲键盘/鼠标/白噪/突发杂音且启动零阻塞校准；显式 `vad_rms_threshold > 0` / `MACOSASR_VAD_BACKEND=rms` 时自动无缝回退 RMS，既有流式/断句/顺稿/翻译/注入模块零破坏
    - `MacApp/macosAsrApp/SystemAudioMuter.swift` + `AppConfig.swift` + `SettingsWindowController.swift` + `AppDelegate.swift`：原生 CoreAudio 可选「听写期间自动静音系统外放」开关（默认关闭，不接管用户原本已静音的设备、不支持静音的 HDMI/虚拟声卡静默跳过、听写结束/异常/设置热关/⌘Q 退出均精准还原）
12. **全链路防偶发卡顿 + 统一三段延迟计时 + 受保护文本注入与手动找回**：
    - `asr/streaming_decoder.py` + `asr/oral_polisher.py` + `asr/partial_engine.py` + `asr_daemon/session.py` + `LiveDictationController.swift`：统一以 `utterance_started_at` 为起点补充 daemon 发出（`emitted_at`）、Swift 收到、首次写入成功 / HUD 草稿分离三段耗时与会话级无草稿/取消/写入失败/无结果汇总；上线按需单次会话预热（Prompt KV + 30s+ 空闲恢复时触摸 `AudioEncoder` 权重页，真实语音到达立即让路；停止听写 300s 后卸载顺稿/翻译模型）、会话内保留 MLX Metal 缓冲池、以及两段式可打断静音推测预跑（`0.32s` 仅先跑极速 ASR，顺稿/翻译推迟至距断句阈值 `0.75s` 内，且队列积压指标入日志）
    - `TextInjector.swift` + `InjectionStateMachine.swift` + `FloatingHUDController.swift` + `AppDelegate.swift`：注入结果细分为成功 / 安全输入阻断 / 不支持 AX / 目标冲突 / 写入不确定 / 已取消，逐句绑定焦点控件并在安全输入/密码框/密码管理器拦截全部路径且零缓存；AX 写入后回读异常绝不重试或回退 `CGEvent`，不可校验的非 AX 控件实时草稿改走 HUD 预览并仅单次前向落字，过滤回滚严格校验目标与后缀；新增 `UnconfirmedTextRecoveryStore` 内存单条找回缓冲（60s 过期 / 取消 / 退出清零，仅用户显式点击 HUD `Copy` 或菜单项时写剪贴板）

13. **听写中断、过载和末句保护**
    - 默认 20 ms 音频块保留约 60 秒的有界缓冲。积压达到 2 秒时减少草稿、推测预跑和可选模型顺稿，回落到 0.4 秒内恢复。保留断句、长句分窗、定稿与翻译。顺稿模型下载移出推理线程，翻译校验失败时禁止写入原文。
    - 通过 `audio_catchup`、`audio_loss`、`mic_reconnect`、`session_abandoned` 和 `session_flush_failed` 定位异常。麦克风无回调时尝试重开。开麦后从未出声时，连续全零 4 秒记录 `mic_zero_check`，8 秒仍全零且未确认静音时尝试重开，确认静音则每 4 秒复查；出声后的全零只记录 `ignore_digital_silence`，不重开。非零信号恢复后记录 `mic_signal_restored`（重连后），显式指定的设备不跟随系统默认输入切换。单次持续静音不会循环重开。会话所属连接断开后关麦，推理线程清理完毕前拒绝接收新会话。
    - 菜单停止和 ⌥Z 共用末句排空流程。后台最多等待 30 秒，客户端等待启停确认的上限为 35 秒。超时取消排队重启，提示检查末句。对尚未写入且身份可确认的同一控件，在后续草稿上复查一次 AX 能力，仍不可验证时保留 HUD 预览。
    - 2026-12-22 新版实机抽测，1 次中文听写共 3 句，均先在 HUD 预览、定稿后写入。首个草稿耗时 655–845 ms，写入操作耗时 2.4–4.7 ms，最大积压 398 ms。停止后 112 ms 关麦，334 ms 恢复就绪。未记录写入失败、取消或无结果。
    - 回归覆盖模拟音频积压、丢帧、设备切换、推理期间断连、迟到结果、菜单操作与安全输入。实测末句在停止前已写入，尚未实机验证说完立即停止、耳机切换和全天使用表现。

14. **按输入框自动选择实时写入或悬浮窗预览**
    - Muse（`com.meta.endo`）从首句起只在 HUD 预览，定稿时通过模拟键盘输入一次。其他控件根据可验证的写入能力选择路径，跨语种只提交译文。
    - 已执行的 AX 写入只做回读。若即时核对失败，约在写入后 30 ms 和 80 ms 再查光标与文字。持续无法确认时不重打本句，只提供完整定稿供手动找回。随后 30 分钟对同一应用进程的同类控件使用悬浮窗预览，规则仅在内存生效。
    - `TextInjector.swift` 负责判断输入能力、执行写入和回读。`InjectionStateMachine.swift` 逐句绑定目标，拦截重复定稿和迟到草稿。`LiveDictationController.swift` 保留真实失败原因，仅在定稿后提供整句复制。`AppDelegate.swift` 在下一句预览到来时收起上一句的提示。
    - 日志中 `injection_final_only` 表示选定了仅提交定稿的路径，`injection_readback_recovered` 表示只读复查成功。键盘事件已发送不代表目标软件已显示完整文字。模拟测试覆盖 Muse 连续 30 句、重复定稿、延迟回读、焦点变化、选区、安全输入及用户中断。
    - 2026-12-22 新版实机复测，2 次会话共 4 句均记录到定稿写入，Muse 的 2 句均命中应用兼容规则，未再出现写入未确认或目标变化告警。第二次开麦检测到连续全零采样，约 0.23 秒后报告信号恢复，随后完成 2 句。此次未覆盖长时间闲置后的冷启动。

## Next actions（后续候选）

1. **【先遗留】固定音频样本最小评测基线**（详见 [p2-1-asr-evaluation-loop.md](../fix/p2-1-asr-evaluation-loop.md)）：
   - **采样方式**：不做会失真出假高分的纯 TTS 合成音，改用 **3 分钟交互式录音脚本** 采集用户本机真实麦克风 **15–20 条真声 WAV**（存本地 `eval/` 不进 git 保护隐私），覆盖长口述、中英混说代码术语、闭合「的。」断句、思考停顿、口语改口及中译英/中译法样例。
   - **评测脚本**：离线按 20ms 块回放进真实 `PartialEngine`，一键输出 `CER + 术语命中率 + 断句健康度 + P50/P90 延迟 + 顺稿/翻译守卫通过率` 基线表，用于后续换模型或调 Prompt 的 A/B 回归裁判。
2. 本地个人听写历史 / 剪贴板快速回看（可选，需先确认本地落盘隐私边界）
3. 会议室 / 外放场景需求（如未来有明确刚需，先区分「外放消回声单人打字」与「会议全员录文纪要」再决定是否单立轻量工具）

---

## 里程碑

| 阶段 | 状态 | 说明 |
|------|------|------|
| P0a ASR + Daemon | ✅ | `asr/` + `asr_daemon` IPC |
| P0b IPC 门禁 | ✅ | T-02/T-03 PASS |
| P0c Mock 注入 | ✅ | 备忘录注入 |
| P0d Live 听写 | ✅ | 菜单 Start/Stop + final |
| 全局 ⌥Z Toggle | ✅ | `GlobalHotkeyMonitor` + `CGEventTap`；需输入监控 + 辅助功能 |
| 稳定签名 + warmUp | ✅ | `macosAsr Local`、菜单四态 |
| 设置页（语言） | ✅ | Application Support `config.json` |
| P0 review hardening | ✅ | 移除本机模型路径；Quit bounded shutdown；修正 utterance_id；删空实验目录 |
| P1-1 daemon 自愈 | ✅ | daemon 退出/send 失败进入 `⚠️ ASR`；错误态可重启；连续失败限流 |
| P1-3 partial 限流 / 长句滚动提交 | ✅ | 单句约 8s 滚动提交 final 并继续新一句 partial，避免长口述 live 停更 |
| P2-1 输入保护 | ✅ | 听写中用户键盘/鼠标输入会丢弃当前 pending，后续不回删用户内容 |
| P2-3 后台注入 | ✅ | `InjectionStateMachine` 通过 `com.macosasr.injection` 串行队列执行退格/打字；主线程只入队 |
| P2-4 按需开麦 | ✅ | 启动校准后关闭麦克风；session start/stop 控制 InputStream |
| 突破点 1：空格修复与句内前文 | ✅ | 修复 partial BPE 吞空格闪烁；跨窗接力 `committed` 前文；160ms 平滑停顿切点与惰性 prefix 解码 |
| 突破点 2：Qwen3 原生块缓存流式 | ✅ | `asr/streaming_decoder.py` 复用 8s AudioEncoder 块特征 + Assistant Prefix Rollback，彻底消除 8s 切窗卡顿与对齐失败 |
| 突破点 3：语义标点双速断句 | ✅ | `asr/endpointing.py` 区分闭合句末快收口（0.9–1.0s）与悬空词/思考停顿完整等待（2.0s），校准改 60 分位并支持空闲向下自愈 |
| 突破点 4：热词词典与可选屏幕语境 | ✅ | Settings 预置开发热词支持增删改即时热更新；`ScreenContextReader` 默认关闭、自动跳过密码框；增加 Prompt 回声过滤护栏 |
| Top 1：两档本地口语顺稿器 | ✅ | `asr/oral_polisher.py` + Settings 两档热切换（`Off` / `Local LLM`）；`Qwen3-1.7B-4bit` Prefix KV Cache 复用（196–406ms）、按需加载/卸载与强守卫 |
| Top 2：悬浮 HUD / 下载进度 / 噪音重校准 | ✅ | `FloatingHUDController.swift` 黑曜石非抢焦可拖动胶囊（7 柱声波 + LED 呼吸灯 + 记忆位置/双击复位）；`model_download.py` 字节级进度 `⏳ XX%`；`Recalibrate Noise…` |
| Tier 1 + Tier 2 全链路提速 | ✅ | Copy-Speculative 顺稿 + 三层 ASR KV（单次前向 8s 冻结）+ 静音期推测预跑（`final_ms ≈ 0.1ms`）+ 并行校准/单次预热（冷启 `~3.6s`）+ `0.65s` 甜点与闭合「的。」断句 + `0.45s` 有效人声首帧防回声 + 原子 AX / 分块 CGEvent 注入 |
| 实时跨语种听写翻译（中/英/法输出） | ✅ | Settings 与菜单栏热切 `Output Language`（`Chinese` / `English` / `French`）；复用 `Qwen3-1.7B-4bit` 分语种 Prefix KV + 静音期预跑（实测 14/14 零误杀、`final_ms=0.0–0.1ms`）+ 精准术语守卫 + 源语言前文隔离 + 连续外文句间自动补空格 + 设置窗退出防误清热词守卫 + 菜单栏/HUD 语种角标 |
| P2 回声零提示词恢复 + 窗口双域翻译 | ✅ | 4 槽位 `_PROMPT_KV_CACHE` + `clear_decode_state()` + `~34ms` 零提示词 GPU 回声原地恢复与单句连错降级；基于窗口标题的 `general` / `technical` 双域预缓存翻译 KV（跨点击保留窗口译域）；`Qwen3-ASR-1.7B-8bit` 实机验证 0 回声、100% 预跑命中 |
| 跨语种灵动岛逐行滚动预览 + 忠实逐句翻译护栏 | ✅ | 跨语种草稿仅在 `300×82pt` 灵动岛 HUD 2 行逐行平滑上滚预览（锚定底边向上展开、满 3 行 `0.18s` 上推、目标输入框 0 中文写入/0 退格）；`<text>...</text>` 输入隔离严禁汇总与助手代答 + 译文 `cjk==0` / `answered_question` / 长句防压缩严检 + 自然起句不误杀 + 热词驱动术语保护 + 失败 1 次聚焦重试自愈 |
| 1B / P0-2：纯 NumPy Silero 神经网络 VAD + 可选 CoreAudio 自动静音 | ✅ | `asr/silero_numpy.py` + `asr/vad.py` 纯 CPU NumPy Silero VAD（SHA-256 校验、就绪探针、双阈值迟滞、运行中一次性切 RMS 与非人声噪声底承接、零 `onnxruntime` 依赖）与 `SystemAudioMuter.swift` 原生 CoreAudio 听写自动静音/还原开关（默认关闭） |
| 运行环境瘦身 + 8-bit 编码器 + 128 MiB MLX 缓冲池 | ✅ | 移除 `onnxruntime`/`mlx-audio`/`scipy`/`miniaudio`/`flatbuffers`（干净 `.venv` -32.9%）；内联精简 `asr/qwen3_asr_mlx/` 加载器并在 `mx.eval` 前就地 8-bit 量化 `AudioEncoder`（14/14 零差异、1.90× 编码提速）；MLX 缓冲池默认 128 MiB + 启动清池（稳态内存直降 ~1 GB）；修复 `bootstrap_runtime.sh` 裸机无 `uv` 首次引导并补齐 `mlx-audio v0.4.3` 上游 MIT 许可 |
| 全链路防卡顿 + 受保护文本注入与手动找回 | ✅ | 统一三段延迟计时 + 按需单次会话预热 + 两段式可打断推测预跑 + 会话内保留 Metal 缓冲池；AX/安全输入/焦点/后缀/回读分级防误删与防重复 + 非 AX HUD 预览单次落字 + 60s 内存手动复制找回 |
| v0.1.0 开源准备 | ✅ | LICENSE、pin deps、CI、双语 README |
| 移除 xcodeproj | ✅ | 仅 swiftc 构建 |

---

## 日常使用

```bash
./scripts/launch_macapp.sh
./scripts/install_desktop_shortcut.sh   # 可选
./scripts/install_login_item.sh install # 可选
```

Quit（⌘Q）关闭 App **并** shutdown daemon。

---

## 默认参数（当前实现）

| 参数 | SDD 默认 | 当前 |
|------|----------|------|
| partial_interval | 0.25s | **0.5s**（Settings 实时热更新；`MACOSASR_PARTIAL_INTERVAL` 可覆盖） |
| native_streaming | — | **True**（`Qwen3StreamingSession`：增量 Mel + 8s 块缓存 + 三层 Decoder KV 单次前向冻结 + `unfixed_tokens=6` 前缀回退 + 静音期 `0.32s` 推测预跑，首帧要求 `≥ 0.45s` 有效人声，单段上限 48s 自动封窗续写） |
| semantic_endpointing | — | **True**（闭合句末快通道 `0.43x`/问句 `0.40x`，下限 **`0.65s`**，支持闭合「……的。」结构句式；未闭合/悬空词保持完整 `vad_end_silence`） |
| 自定义热词 / 屏幕语境 | — | Settings 预置开发热词热更新；屏幕/光标语境默认 **OFF**（本地只读、自动跳过密码框） |
| 本地口语顺稿 (`oral_polish`) | — | 默认 **Off**（0 MB 额外内存）；Settings 两档热切 `Local LLM`（规则 + `Qwen3-1.7B-4bit` + Prefix KV + Copy-Speculative 推测解码 + 强守卫，静音期预跑隐藏，关即卸载） |
| 悬浮状态 HUD (`hud_enabled`) | — | 默认 **ON**；黑曜石毛玻璃非抢焦胶囊，每次启动自动弹在当前鼠标正上方（主副多屏跟随 + 贴顶翻转），支持跨屏自由拖动、双击归位到鼠标上方，Settings 即时开关 |
| 噪音重校准 | — | 菜单栏空闲可点 **Recalibrate Noise…**，原地 3s 60 分位重测底噪与 VAD 阈值并热更新 |
| 识别语言 | Chinese | Settings…；持久化 Application Support（`Chinese` / `English`） |
| 输出语言 (`output_language`) | — | Settings… 与菜单栏快捷切换，支持 `Chinese` / `English` / `French`（默认跟随识别语言）；跨语种时复用 `Qwen3-1.7B-4bit` 静音期预跑地道口语翻译，保留英文技术术语，菜单栏/HUD 显示 `→ EN / FR / ZH` 角标 |
| ASR 模型 | Qwen3-ASR-0.6B | Settings…；默认 `mlx-community/Qwen3-ASR-0.6B-8bit`，可选 `mlx-community/Qwen3-ASR-1.7B-8bit` |
| 触发方式 | Fn+V PTT（P1） | **⌥Z Toggle**（全局 + 菜单）；菜单 Start/Stop 仍可用 |
| 文本注入 | 主线程同步注入 | 后台串行队列注入，保持顺序并降低菜单/UI 卡顿 |
| 用户输入冲突 | — | 听写中检测到用户键盘/鼠标输入后放弃 pending，不再退格旧 ASR 文本 |
| 麦克风生命周期 | 常驻 | 启动校准和听写时打开；ready 但未听写时关闭 |
| 全局热键权限 | 输入监控 | **输入监控** + **辅助功能**（吞 ⌥Z 防 Ω） |
| Daemon 生命周期 | 常驻 | App 启动 warm；异常退出/IPC 断开进入 `⚠️ ASR`；错误态可重启；**Quit 时 shutdown**；退出最多等待约 3.5s 后 TERM/KILL 兜底 |
| 构建 | — | `swiftc` + `build_macapp.sh`（无 `.xcodeproj`） |

---

## 历史摘要

| 日期 | 内容 |
|------|------|
| 2026-05-21–22 | P0a–P0d、签名、warmUp、菜单四态 |
| 2026-05-22+ | 设置页、partial 0.5s、v0.1.0 tag、双语 README |
| 2026-05-22+ | 删 xcodeproj，文档与 PROGRESS 同步 |
| 2026-05-22+ | 全局 **⌥Z** Toggle（`CGEventTap`）；README / SDD 同步 |
| 2026-06-12 | P0 review hardening：模型 preset 去本机路径、Quit 退出兜底、`utterance_id` 语义修正、删除空实验目录 |
| 2026-06-12 | P1-1 daemon 自愈：`terminationHandler`、send/read failure 回调、错误态重启与限流 |
| 2026-06-12 | P1-3 partial 限流：8s 后停止整句重复推理，保留 final 修正 |
| 2026-08-18 | 长句滚动提交：8s 左右提交当前段并继续听写；实机 10s/18s 长口述未再出现连续卡顿，准确率无明显下降 |
| 2026-06-12 | P2-3 后台注入：partial/final/filter 只入队，退格/打字和 pending 状态收敛到专用串行队列 |
| 2026-06-15 | P2-1/P2-4：用户输入保护；启动校准后关麦，听写 session 按需开关麦克风 |
| 2026-10-16 | `RollingTranscript`：分离 8s 计算窗口与语义定稿，跨窗保持同一 `utterance_id` |
| 2026-11-24 | 四项核心突破落地：BPE 空格修复 + Qwen3-ASR 原生 8s 块缓存/Prefix Rollback 流式 + 语义标点双速断句 + Settings 热词热更新/可选 AX 屏幕语境/Prompt 回声过滤 |
| 2026-11-24 | Top 1 & Top 2 落地：两档本地 `Qwen3-1.7B-4bit` 口语顺稿器（Prefix KV Cache + 强守卫）+ 黑曜石非抢焦可拖动悬浮 HUD + 首次下载字节级进度 `⏳ XX%` + `Recalibrate Noise…` |
| 2026-12-02 | Tier 1 + Tier 2 全链路提速与收口：Copy-Speculative 顺稿、三层 ASR KV（单次前向 8s 冻结）、静音期推测预跑（`final_ms ≈ 0.1ms`）、并行校准与单次预热（冷启 `6.9s → 3.5–3.7s`）、`0.65s` 甜点与闭合「的。」结构断句、`0.45s` 有效人声首帧防回声、原子 AX / 分块 CGEvent 注入 |
| 2026-12-02 | 实时跨语种听写翻译（`Output Language`：中/英/法）与体验加固：分语种 Prefix KV + 静音窗预跑（实测 14/14 `speculative_hit=True`、`final_ms=0.0–0.1ms`）、小数字数词与借词词形守卫优化（M4 31/31）、连续英文/法文句间自动补空格（代际守卫零竞态）、修复菜单栏切语言后退出误清自定义热词 Bug、同步中英文 README |
| 2026-12-02 | P2 回声根治与译域自适应：4 槽位 `_PROMPT_KV_CACHE` + 原地 `~34ms` 零提示词 GPU 回声恢复与单句降级（实机 12/12 零回声报警）、窗口感知 `general`/`technical` 双域预缓存翻译（点击清理前文后仍保留窗口译域）、完成 `Qwen3-ASR-1.7B-8bit` 实机验证并同步 README / PROGRESS |
| 2026-12-03 | 彻底根治跨语种输入框中英混杂：源语言草稿与目标框物理分离（移入 `300×82pt` 灵动岛 HUD 2 行逐行平滑上滚视窗，零水平字符抖动、目标框 0 中文写入/0 退格）、`cjk==0` 零汉字泄漏严检、修复 `meta_prefix` 与普通首字母大写词误杀、热词驱动术语保护与失败 1 次纠偏重试自愈 |
| 2026-12-30 | 修复热词框听写死锁、提交前取消和撤销误删，补充共享编辑器归属变更回归。Python、Swift 自测与会话集成测试通过。离线预热 0.6B 和 1.7B，均回读到 768 MiB 缓冲池上限。 |
| 2026-12-31 | 完成运行环境瘦身与内存优化：纯 CPU NumPy Silero VAD 替代 `onnxruntime`、内联精简 `asr/qwen3_asr_mlx/` 并移除 `mlx-audio`/`scipy`/`miniaudio`/`flatbuffers`（干净 `.venv` 483→324 MB，-32.9%）；`AudioEncoder` 加载期就地 8-bit 量化（14/14 逐字零差异、1.90× 提速）；MLX 缓冲池默认调至 128 MiB + 启动清池（1.7B+顺稿稳态内存 4.7→3.7 GiB，-22%）；收口模型加载重试/位宽透传、自定义 VAD 摘要校验与运行时 RMS 兜底（含停听不开麦隐私护栏与按推理帧 `ambient_rms` 估噪）、`bootstrap_runtime.sh` 裸机首次引导与上游 MIT 许可；308 项 Python 单测、Swift 全套自测、隔离全新引导、临时 Release 打包与 Codex 独立复验通过。 |

Agent 交接归档见 [`archive/AGENT_HANDOFF.md`](./archive/AGENT_HANDOFF.md)。
