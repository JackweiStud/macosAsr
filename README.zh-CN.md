# macosAsr

[English](README.md) | **简体中文**

**专为中文与双语开发者打造的 Apple Silicon 纯本地「真流式」语音听写：按一下 `⌥Z` 连续畅说，边说边出字——还能说中文、光标处零退格直出地道英文 / 法文。**

> 基于 `Qwen3-ASR` + `Qwen3-1.7B`（Apple MLX），100% 端侧离线运行。**MIT 免费开源、免装 Xcode、无订阅、无云端 API Key**，一行命令直接装好。

![macosAsr v2.0.0 实机演示：中文真流式听写与无缝热切 ZH → EN](docs/assets/demo-zh-to-en.gif)

*真机实录（1.5× 节奏）：中文真流式边说边出 → 无缝热切 `ZH → EN`，说中文在光标处零退格直出地道英文（[观看/下载高清 MP4](https://github.com/JackweiStud/macosAsr/releases/download/v2.0.0/macosAsr-v2.0.0-demo.mp4)）。*

规格文档：`docs/SDD/` · 开发进度：`docs/dev/PROGRESS.md` · 🐛 遇到问题或建议？[点此提交 GitHub Issue](https://github.com/JackweiStud/macosAsr/issues)

---

## 为什么选 macosAsr？

市面上很多 Mac 本地听写工具主打英文批处理（录完松手等粘贴），中文支持和跨语种工作流往往是凑合的。`macosAsr` 从底层就是为 **中文 / 中英混说 + 写英文 Prompt / PR / Slack** 设计的：

1. **纯本地真流式，连续说不用「说一句按一次」**：按一下 `⌥Z` 就能连续口述长段，`300–450 ms` 实时刷新；内置**语义标点双速断句**（完整句 `~0.65s` 干脆落字，思考停顿不抢切），停嘴几乎零等待落盘。
2. **原生 `Qwen3-ASR` 中文与中英混说底盘 + 技术单位自动规范**：不同于主打英文的 `Parakeet`（原生不支持中文）或容易幻觉的批处理 `Whisper`，原生支持中英技术词混说 + 自定义热词与动态主题提示；内置**中文技术单位定稿自动规范化**（`一百兆赫兹` → `100 MHz`、`两个G` → `2 GB`、`比特每秒` → `bps`，同时严格保护 `5G`/`5G-A` 及引号/代码），并支持可选读取光标前 120 字本地纠偏。
3. **开箱即用的端侧「中说英/法出」工作流**：
   - **目标框零退格污染**：跨语种听写时，中文草稿只在灵动岛悬浮窗 2 行平滑滚动预览，目标输入框只落最终纯净译文；
   - **防大模型抢答护栏 + IDE 术语感知**：对着 ChatGPT / Claude / Cursor 用中文提问，它严格逐句直译为英文提问、**绝不自己抢答或吞字**；在 IDE/终端窗口自动切入技术术语译域。
4. **全应用防残留兼容、抗噪与隐私到位，100% 免费开源**：自动适配原生输入框与 Electron / WebView / Muse（悬浮预览 + 定稿单次干净落字，绝不残留脏草稿），密码框与密码管理器全链路零缓存拦截；内置 2.1 MB 纯 CPU `Silero ONNX` 神经 VAD（过滤敲键盘/风扇声、零 GPU 竞争），支持听写期 CoreAudio 自动静音外放并精准还原，国内网络自动切换 `hf-mirror.com` 镜像。

---

## 用 AI Agent 一键安装

将以下提示词复制后，直接粘贴给 Claude Code、Cursor 或任意本地 AI Agent。

```text
在当前 Mac 上安装并验证 macosAsr（https://github.com/JackweiStud/macosAsr），按序执行，任一步不通过则停止并报错：

1. 预检：`uname -m` 为 `arm64` 且 `sw_vers -productVersion` >= `15.0`。
2. 下载校验：从 `https://github.com/JackweiStud/macosAsr/releases/latest` 下载 `macosAsr-*-arm64.dmg` 与 `SHA256SUMS.txt`，用 `shasum -a 256` 校验一致。
3. 安装放行：挂载 DMG，将 `macosAsr.app` 复制到 `/Applications/` 并卸载 DMG；向我确认后执行 `xattr -cr /Applications/macosAsr.app`。
4. 启动：执行 `open -a macosAsr`，确认进程存活并完成首次环境与模型初始化。
5. 验收：引导我在「系统设置 → 隐私与安全性」开启麦克风、辅助功能、输入监控；授权后由我按 `⌥Z` 说话测试，文字上屏即完成。
```

---

## 同类产品诚实对比

> ✅ 支持 ｜ ❌ 不支持 ｜ 🟡 部分支持 / 有前提条件  
> *（基于 2026-12 各产品公开官网/文档整理，如有变动欢迎提 Issue 或 PR 更正）*

| 对比维度 | **macosAsr（本项目）** | **VoiceInk** | **Superwhisper** | **豆包输入法（Mac）** | **Typeless** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **本地「真流式」边说边出** *(免录完等粘贴)* | ✅ **端侧实时流式 + 语义自动分句** | ❌ 本地为录完松手批处理 *(流式需云端)* | ❌ 录完松手批处理 | ✅ 云端实时流式 | ❌ 录完松手批处理 |
| **中文 & 中英混说本地引擎** | ✅ **原生 `Qwen3-ASR` + 热词 + 单位规范** | 🟡 Parakeet 不支持中文；需用 Whisper | 🟡 英文强于中文 | ✅ 云端中文/方言极强 | ✅ 云端多语种强 |
| **本地实时「中说英/法出」** | ✅ **开箱内置 `Qwen3-1.7B` + 防抢答 + 零退格** | 🟡 需另配本地 LLM 或接云端 API | 🟡 仅 Whisper 译英或 Pro 模式 | ❌ 以转写与云端润色为主 | ❌ 依赖云端翻译 |
| **100% 纯本地零上传** | ✅ Qwen3 + MLX 全本地 | ✅ 本地模型支持 | ✅ 免费版支持本地 | ❌ 主力靠云端 *(含基础离线包)* | ❌ 云端处理 |
| **开源 & 现成包免费** | ✅ **MIT 开源，一行命令免 Xcode 装** | 🟡 GPL *(免费需装 Xcode 自编译；成品包 $25 起)* | ❌ $85/年 或 $250 买断 | ❌ 闭源免费 | ❌ 闭源 *(免费限量，Pro $12–$30/月)* |
| **听写期自动静音外放** | ✅ CoreAudio 静音并还原 | ✅ 静音 / 暂停媒体 | ✅ 暂停 / 静音 / 压低音量 | ❌ 无原生系统静音控制 | ✅ 支持静音其他音频 |
| **跨平台 & 官方公证** | ❌ 仅 Apple Silicon Mac *(未公证，脚本免拦截)* | 🟡 仅 macOS *(付费版已公证)* | ✅ 全平台 + 已公证 | ✅ 全平台 + 大厂签名 | ✅ 全平台 + 已公证 |

**一句话结论：只要你用的是 Apple Silicon Mac，直接装 `macosAsr` 就对了。**
- ✅ **选 `macosAsr`**：不花一分钱、100% 本地不上传，按一下 `⌥Z` 就能**边说边出字**，中文与英文技术词混说极稳，还能开箱直接“说中文、零退格往 IDE / AI 聊天框里写地道英文”——下滑复制下面的一行命令，1 分钟就能跑起来。
- 仅在两种情况才需要看别的：需要 **Windows / iOS 跨平台同步**（选付费的 Superwhisper / Typeless），或重度依赖 **纯方言且不介意语音上云**（用豆包输入法）。

---

## 实测速度与效果（Apple Silicon M4）

| 场景 | M4 实测速度 | 实际体感与效果 |
| :--- | :--- | :--- |
| **边说边出字** | **300–450 ms** | 说话几乎实时上屏，连续口述 25–30 秒长段不卡顿、不丢字 |
| **说完即落字** | **几乎零等待（~0.1 ms）** | 话音停顿判停后直接定稿落入光标，没有“说完干等转圈”的割裂感 |
| **中→英·法实时翻译 / 顺稿** | **85–440 ms** | 常见句子半秒内出地道译文（百字长段约 0.9–1.6 秒），目标框零退格残留 |
| **抗噪人声识别** | **~0.13 ms / 帧** | 自动过滤敲键盘、点鼠标和风扇杂音，同时保留轻声尾字，不抢显卡算力 |

*注：以上为 Apple Silicon M4 本机实测数据（默认 `Qwen3-ASR-0.6B-8bit`），不同芯片与句子长度会有差异；固定多样本字错率（CER）基线待补充。*

---

## 快速安装（推荐，无需 Xcode、无需自己配 Python）

> **系统要求**：仅支持 **Apple Silicon Mac（M1 / M2 / M3 / M4），macOS 15.0+**，建议 16 GB 内存。  
> **不支持**：**Windows、Linux 及 Intel 芯片 Mac**（底层依赖苹果芯片 MLX 统一内存推理与 macOS 原生系统接口）。

### 方式一：一行命令安装（免浏览器安全拦截，最推荐）

打开 Mac **终端（Terminal）** 粘贴回车即可（国内用户推荐直接用第二条加速命令）：

```bash
# GitHub 官方直连
curl -fsSL https://raw.githubusercontent.com/JackweiStud/macosAsr/main/install.sh | bash

# 国内网络加速版
curl -fsSL https://ghfast.top/https://raw.githubusercontent.com/JackweiStud/macosAsr/main/install.sh | bash
```

脚本会自动完成：
- 检查是否为 Apple Silicon + macOS 15+；
- 下载独立版 `macosAsr.app` 到 `/Applications`（无系统目录权限时自动装到 `~/Applications`，**全程不弹密码框、不用 `sudo`**）；
- 自动初始化独立的 Python 3.12 + MLX 运行环境（国内网络自动切清华 PyPI 镜像）；
- 自动去除隔离标记并直接打开 App。

### 方式二：去 GitHub Releases 手动下载 `.dmg` / `.zip`

1. 前往 [GitHub Releases](https://github.com/JackweiStud/macosAsr/releases/latest) 下载 **`macosAsr-v2.1.0-arm64.dmg`**（或 `.zip`），将 `macosAsr.app` 拖入「应用程序」。
2. **macOS 15 首次打开提示说明**（当前为免 \$99 苹果公证的社区版）：若系统提示“无法验证恶意软件”，在终端执行一行即可放行：
   ```bash
   xattr -cr /Applications/macosAsr.app
   ```
   或打开 **系统设置 → 隐私与安全性**，滑到底部点击 **「仍要打开」**。
3. 首次启动菜单栏会显示 `⏳ Setup…`（约 1–2 分钟自动配置运行环境），随后显示 `⏳ %` 下载默认语音模型（Silero 抗噪 VAD 已内置；国内连不上 Hugging Face 时会在 2.5 秒内**自动切换 `hf-mirror.com` 镜像**，也可在 `Settings…` 手动切换）。

### 授予两项系统权限（仅首次）

菜单栏出现 **`🎤 ASR`** 后：
1. **系统设置 → 隐私与安全性 → 辅助功能**：打开 **`macosAsr`** 开关（用于将文字注入光标处）；
2. **系统设置 → 隐私与安全性 → 输入监控**：打开 **`macosAsr`** 开关（用于全局 **`⌥Z`** 快捷键）；
3. 点菜单栏 **`🎤 ASR → Quit (⌘Q)`** 后重新打开一次即可使用。

---

## 适用对象

**面向 Apple Silicon Mac 用户与开发者**，想要 100% 本地隐私听写、以及「说中文直接往光标处出地道英文/法文」的效率体验。

**不适合如果你：**

- 使用 **Windows、Linux 或 Intel 芯片 Mac**，或 macOS 14 及以下系统
- 不愿授予 **辅助功能**（将文字注入到光标处）或 **输入监控**（全局 **⌥Z** 快捷键）

分发方式：**MIT 开源 + GitHub Releases 独立安装包**（见 [LICENSE](LICENSE)）。

---

## 第三方许可

| 组件 | 用途 | 许可 / 说明 |
|------|------|-------------|
| **macosAsr 代码** | App + Daemon | [MIT](LICENSE) |
| **ASR 逻辑来源** | `asr/` 核心 | 衍生自 ASR-QWEN，见 [NOTICE](NOTICE) |
| **[mlx](https://github.com/ml-explore/mlx)** / **[mlx-lm](https://github.com/ml-explore/mlx-lm)** | 本地推理（Qwen3-ASR 加载代码内联自 [mlx-audio](https://github.com/Blaizzy/mlx-audio)，MIT） | Apache-2.0 / MIT（见 [NOTICE](NOTICE)） |
| **[Qwen3-ASR](https://huggingface.co/mlx-community/Qwen3-ASR-0.6B-8bit)** | 默认语音识别模型 | 首次运行从 Hugging Face 下载；遵守模型卡片与 Qwen 许可 |
| **[Silero VAD](https://huggingface.co/onnx-community/silero-vad)** | 纯 CPU NumPy 神经网络 VAD | MIT（~2.2 MB ONNX 已随包内置，纯 NumPy 执行无需 `onnxruntime`；不可用时自动回退 RMS） |
| **numpy**, **sounddevice** | 音频与数值 | 各自上游许可（BSD / MIT） |
| **PortAudio**（系统可选依赖） | 麦克风后端 | 见 [portaudio.com](http://www.portaudio.com/) |

模型权重 **不会** 随仓库分发；首次启动需联网下载约 **3 GB**。默认模型：**`mlx-community/Qwen3-ASR-0.6B-8bit`**。

---

## 源码自建（开发者模式）

> 普通用户直接看顶部「快速安装」即可，无需以下操作。

| 项 | 要求 |
|----|------|
| 系统 | **macOS 15.0+**（Apple Silicon） |
| Python | **3.11+**（推荐 3.12；本地曾在 3.14 验证） |
| 硬件 | 建议 16GB 内存（0.6B 模型） |
| 工具 | Xcode **Command Line Tools**（`xcode-select --install`）— **不需要**完整 Xcode.app |
| 构建 | **`scripts/build_macapp.sh`**（开发自签版）或 **`scripts/build_release.sh`**（Release 独立包） |
| 可选 | [Homebrew](https://brew.sh)（安装 PortAudio） |

### 第一次源码构建流程

### 1. 克隆并进入目录

```bash
git clone https://github.com/JackweiStud/macosAsr.git
cd macosAsr
```

### 2. 安装 Python 依赖

```bash
./scripts/setup_env.sh
```

会创建 `.venv/` 并安装 `requirements.txt` 中的固定版本：

- `mlx` / `mlx-lm` — 本地 ASR（`asr/qwen3_asr_mlx` 内置加载器）与口语顺稿 / 翻译
- `numpy` / `sounddevice` — 音频采集与纯 CPU NumPy Silero 神经网络 VAD（不可用时自动优雅降级为 RMS）

**若麦克风无数据**，安装 PortAudio：

```bash
brew install portaudio
```

### 3. 创建代码签名证书（一次性，避免 rebuild 后辅助功能失效）

```bash
./scripts/create_codesign_cert.sh
```

按提示输入 **Mac 登录密码**，设置钥匙串 ACL（仅一次）。

### 4. 构建菜单栏 App

```bash
./scripts/build_macapp.sh
```

期望输出：`Signed with: macosAsr Local`

> **仅需 Command Line Tools** — 不必安装 Xcode.app；仓库内也没有 `.xcodeproj`。

### 5. 启动 App

```bash
./scripts/launch_macapp.sh
```

菜单栏出现 **`⏳ ASR`**（首次未缓存模型下载时实时显示 **`⏳ 42%`** 及悬浮下载进度）→ 本地已缓存模型时约 **3.5–4.7 秒** 变为 **`🎤 ASR`**（单次原生流式预热 + Silero ONNX 神经网络 VAD 加载，启动零阻塞等待安静校准）。

> **无需** 手动运行 `python -m asr_daemon`，App 会自动启动。默认启用 Silero 神经网络 VAD 后无需因环境噪声变化频繁校准；如需刷新 HUD 声波刻度或在 RMS 回退模式下重测底噪，空闲时仍可随时点菜单栏 **Recalibrate Noise…** 原地重校准 3 秒，无需重启。

### 6. 授权辅助功能（一次性）

1. **系统设置 → 隐私与安全性 → 辅助功能**
2. 找到 **macosAsrApp**，开关拨到 **ON（蓝色）**
3. 若无效：点 **「−」** 删除旧条目 → 再 `./scripts/launch_macapp.sh` → 重新 ON
4. 菜单栏 **🎤 ASR → Quit（⌘Q）** → 再 `./scripts/launch_macapp.sh`

### 6b. 授权输入监控（一次性，全局 ⌥Z 需要）

1. **系统设置 → 隐私与安全性 → 输入监控**
2. 找到 **macosAsrApp**，开关拨到 **ON**
3. 菜单栏 **🎤 ASR → Quit（⌘Q）** → 再 `./scripts/launch_macapp.sh`

未授权时菜单仍可用；**⌥Z** 仅在授权并重启后可在任意 App 前台生效。

### 7. Live 听写

1. 打开 **备忘录**（或你已验证过的 App），光标放空白处
2. 按 **⌥Z** 开始（或菜单栏 **🎤 ASR → Start Live Dictation**）
3. 对着麦克风说话（中文或英文 — 在 **Settings…** 中选择语言）
4. 再按 **⌥Z** 结束（或 **Stop Live Dictation**）

听写中菜单栏显示 **`🟢 Dictating…`**（开启跨语种翻译时显示 **`🟢 → EN` / `🟢 → FR` / `🟢 → ZH`**），同时在当前鼠标指针正上方弹出极简非抢焦黑曜石悬浮 HUD 胶囊（主副多屏自动跟随，贴近屏幕顶部自动翻转至鼠标下方；统一显示 `Listening` 标题与低噪音 7 柱声波，原生输入框保持紧凑胶囊，非 AX 应用与跨语种模式会话内锁死固定 2 行框不来回伸缩跳动；定稿后原位淡化显示已提交内容并在 5 秒后自动淡出归空；支持跨主副屏自由拖动、双击回到鼠标上方，绝不抢焦点也不打断当前听写）。

**停止和手动编辑**　按 ⌥Z 或点菜单里的 **Stop Live Dictation** 都会先关麦，再处理停止前录到的末句。等菜单恢复就绪再编辑。如果你在编辑器里敲键或点击，App 会取消当前句尚未执行的写入，保护你刚输入的文字。停止超时会提示检查末句。

**实时出字**　听写时无需为不同软件切换设置。能可靠更新文字的输入框会边说边显示草稿。Muse 和无法可靠更新的输入框会在悬浮窗中预览，停嘴后只写入一次定稿。跨语种听写只写译文，翻译失败时会提示。

**跨应用翻译**　译文还在悬浮窗预览时，可以点击新输入框或用 ⌘Tab 切换应用。定稿会跟随当前光标。手动打字或按回车会取消未完成的句子。密码框禁止写入，已有选区不会被覆盖。写入中途切换或无法确认结果时，程序不会自动重发。看到 Copy 提示时，请先检查输入框再决定是否粘贴。

**麦克风和积压**　启动校准结束后，空闲时麦克风关闭。切换系统默认输入或音频断流时，App 会尝试重新开麦。开麦后一直没有任何声音信号时，连续全零 4 秒先检查默认输入静音状态，满 8 秒仍全零时尝试重开一次；出过声音之后的全零视为降噪静音，不重开。已确认静音时每 4 秒复查，暂不重开。指定设备或静音状态未知时仍保留 8 秒保护。切换期间可能漏词，请检查末句。发起听写的客户端断开时会释放麦克风。处理积压时会暂缓草稿刷新和可选的模型顺稿，保留定稿和翻译。若检测到丢帧，受影响的句子会被拦截，请重说该句。

### 8.（可选）桌面快捷方式

若只用命令行启动，可跳过本节。

```bash
./scripts/install_desktop_shortcut.sh
```

会在 **`~/Desktop/macosAsr.app`** 创建启动器图标，双击效果等同 `./scripts/launch_macapp.sh`。

仓库路径写入 `~/Library/Application Support/macosAsr/repo_root`（不会写死在 Desktop 应用里）。**若移动了 clone 目录**，请在新路径下重新运行上述安装命令。

---

## 为何需要代码签名？

macOS 的 **辅助功能** 授权绑定在 App 的 **代码身份** 上：

| 签名方式 | 每次 `./scripts/build_macapp.sh` 之后 |
|----------|----------------------------------------|
| **Ad-hoc**（`codesign -`） | 签名 hash 变化 → 辅助功能常 **失效**，需重新授权 |
| **`macosAsr Local`**（推荐） | 身份稳定 → 开关通常 **可保留** |

第 3 步的 `create_codesign_cert.sh` 创建的是 **本机自签** 证书，用于开发自用，不是 Apple 开发者账号，也与 App Store 无关。跳过也可构建（回退 ad-hoc），但权限更容易反复失效。

---

## 启动方式（三选一）

| 方式 | 命令 / 操作 | 说明 |
|------|-------------|------|
| **命令行（推荐开发）** | `./scripts/launch_macapp.sh` | 自动设置 `MACOSASR_ROOT`，结束旧实例；无 daemon 时清理残留 socket |
| **桌面一键** | `./scripts/install_desktop_shortcut.sh` → 双击 **`~/Desktop/macosAsr.app`** | 路径写入 Application Support；移动 clone 后需重新安装 |
| **登录自启** | `./scripts/install_login_item.sh install` | 共用 `launch.sh`；移除：`uninstall` |

退出 App（菜单 **Quit ⌘Q**）时会 **同时关闭 asr_daemon**，释放模型内存；若 daemon 卡住，App 会短暂等待后终止它。

### 桌面快捷方式说明

1. 在 clone 目录执行一次：`./scripts/install_desktop_shortcut.sh`
2. 桌面出现麦克风图标 **`macosAsr.app`**（启动包装器，不是完整 App 副本）
3. 实际通过 `~/Library/Application Support/macosAsr/launch.sh` 读取 `repo_root` 定位仓库
4. **换目录 clone 或移动文件夹后**：在新路径重新运行安装脚本

---

## 日常使用（3 步）

```bash
cd /path/to/macosAsr
./scripts/launch_macapp.sh
```

等 **`🎤 ASR`** → 光标放好 → **⌥Z** 开始 → 说话 → **⌥Z** 结束。

改代码后 rebuild：

```bash
./scripts/build_macapp.sh
./scripts/launch_macapp.sh
```

使用 `macosAsr Local` 签名后，**一般不需要**重复授权辅助功能。

### 设置页与听写参数

在菜单栏 **🎤 ASR → Settings…** 中可直接调整并持久保存至 `~/Library/Application Support/macosAsr/config.json`：

- **Recognition language**：中文 / English
- **Output language（端侧实时翻译，即时热切换无需重启）**：`Chinese` / `English` / `French` — 支持在 **Settings…** 或菜单栏 **Output Language** 子菜单随时切换（听写中途也可热切；支持环境变量 `MACOSASR_OUTPUT_LANGUAGE` 覆盖）。
  - 当输出语言与识别语言不同（如中文口述 → 英文/法文输出）时，源语言流式草稿仅在灵动岛悬浮 HUD 的 2 行逐行平滑上滚视窗内预览（锚定底边向上展开、不挡光标；第 1–2 行纹丝不动，满 3 行及以上自动以 `0.18s` 丝滑上推一行、零水平抖动），**绝不写入目标输入框**；停嘴瞬间只把纯净译文一次性前向落入光标（0 退格、无中途点击中文残留），并在连续英文/法文句子之间自动补齐句间空格。
  - 复用本地常驻 `mlx-community/Qwen3-1.7B-4bit` 与分语种 + 窗口场景双域 Prefix KV Cache（开启屏幕语境时，在 IDE / 终端 / 代码编辑器窗口自动切入 `technical` 术语译域，常规聊天 App 保持自然口语域），并通过 `<text>...</text>` 输入隔离与多句/第二人称提问示范严格按序逐句直译（绝不汇总压缩、绝不扮演助手代答或互换人称）；将翻译计算（`~115–440 ms`）藏入句末静音预取窗内完成，定稿尾延迟仍维持 **`~0.1 ms`**；硬护栏严格执行目标译文零未翻译汉字（`cjk == 0`）、防长句压缩截断、防代答提问（`answered_question`）、精准保留结构性技术标识符/品牌与用户热词词典声明术语、修复「当然/好的/抱歉」自然起句误杀，并在首次校验未通过时自动触发 1 次聚焦纠偏重试自愈。
  - 菜单栏与悬浮 HUD 常显 **`→ EN` / `→ FR` / `→ ZH`** 角标，防止忘记切回原语种。
- **ASR model**：默认 `mlx-community/Qwen3-ASR-0.6B-8bit`（最低延迟推荐），可选 `Qwen3-ASR-1.7B-8bit`（更高专有名词与中英混说准确率，实测流式峰值 `~300–360 ms`，推荐搭配 `0.5s` 刷新间隔；切换模型需重启 App）
- **Sentence end wait / Live text refresh**：即时热更新，无需重启（默认 `1.5s` / `0.5s`，也支持启动前用 `MACOSASR_PARTIAL_INTERVAL`、`MACOSASR_VAD_END_SILENCE` 覆盖）
- **中文听写术语**：根据可选窗口标题和最近三句的主题，从明确的开发、语音或通信语境中选取最多 8 个提示词，与自定义热词合并去重。只将上一句原文作为前文。切换输入语言或结束听写会清空历史。跨语种翻译不会附加这些主题词。
- **Format technical units in Chinese dictation（中文技术单位规范化，默认开启）** 在中文定稿时将 `一百兆赫兹`、`两个G`、`十到二十毫秒`、`负八十五分贝毫瓦` 写为 `100 MHz`、`2 GB`、`10-20 ms`、`-85 dBm`。实时草稿保持原样。设置立即保存生效，旧配置缺少该项时默认开启。规则在顺稿或翻译前执行，无需加载模型。
  - 支持频率、比特与字节速率、帧率、存储、电学、信号和毫秒至纳秒的时间单位。无数字时仅处理独立单位或明确的单位说明，如“单位是比特每秒”。
  - 保留 `5G-A`、`500兆`、已有英文单位，以及识别出的引号、代码、路径、命令和“原样保留”片段。裸 `G` 需要明确的容量语境，`2G` 至 `6G` 优先保留。仅用本地文本判断，遇到歧义可能跳过。
- **Custom hotwords / terms**：预置常用开发与项目术语，支持自由增删改（支持 `⌘V/⌘C/⌘X/⌘A/⌘Z` 与右键纯文本粘贴）并点击 **Save & Apply** 即时生效，显著提升中英混说与专有名词识别率
- **Oral polish（顺稿与纠错，两档即时热切换）**：
  - `Off (default)` 关闭顺稿。若需原始中文听写，同时关闭技术单位规范化并选择中文输出。
  - `Local LLM (rules + Qwen3 1.7B)`：接收单位规范化与基础清理后的文本，句末本地顺稿（短句仅跑 0 ms 确定性规则；长句启用本地 `mlx-community/Qwen3-1.7B-4bit` + Prefix KV Cache 复用 + 无损 Prompt-Lookup Copy-Speculative 推测解码 + 强数学守卫防截断/防扩写/保英文、数字、单位与否定语义，异常或被拒时安全回退清洗后原文），单句顺稿 `~85–330 ms` 藏入句末静音等待期，按需加载（~1 GB 内存），切回 `Off` 立即卸载释放内存。拼音候选仅用于[离线评测](docs/fix/asr-term-correction-retrospective.md#复核后的实现与评测)，不写入输入框。
- **Read active window & cursor context（默认关闭）**：按需勾选后，在按 `⌥Z` 时本地读取当前窗口标题与光标前最多 120 字辅助纠偏（不出本机、不记日志、自动跳过密码框与密码管理器）
- **Show floating status HUD capsule while dictating（默认开启）**：控制非抢焦悬浮状态胶囊的显隐，即时生效
- **Mute system audio output while dictating（默认关闭，可选）**：按需勾选后，在听写期间通过原生 CoreAudio 临时静音 Mac 系统音频输出（防止音乐/视频外放串入麦克风），结束、异常或退出时精准还原原有静音状态（若听写前本就静音或设备不支持则自动跳过）

**流式、神经 VAD 与断句机制（当前默认启用）**：

- **Silero ONNX 神经网络 VAD（纯 CPU NumPy 推理 + 自动优雅降级）**：使用内置轻量 `silero_vad.onnx`（~2.2 MB，纯 CPU NumPy + Apple Accelerate BLAS，每 32 ms 帧约 `~0.06 ms`，无需 `onnxruntime`，零 MLX GPU 竞争）+ 双阈值迟滞（`0.50` 触发 / `0.35` 释放）判断真实人声，精准滤除键盘敲击、鼠标点击、空调/风扇与突发杂音，保留轻声尾字，且启动无需等待 3 秒安静校准；支持通过 `MACOSASR_VAD_BACKEND` / `MACOSASR_VAD_SPEECH_THRESHOLD` / `MACOSASR_VAD_RELEASE_THRESHOLD` / `MACOSASR_VAD_SILERO_MODEL` 微调或强制切换 RMS，不可用时自动无缝回退原 RMS 门限。
- **Qwen3-ASR 原生 8 秒块缓存 + 三层 KV + 全链路防卡顿流式引擎**：缓存已完成 8 秒音频编码块，单次因果前向冻结静态提示词与已完成 8 秒音频块 KV；每次按 `⌥Z` 开启听写时在原 MLX 工作线程按需执行一次非阻塞会话预热（即时预建提示词 KV，空闲超过 `30s` 时顺带唤醒冷 `AudioEncoder` 权重页，真实语音到达时立即让路，且会话内句间保留 Metal 缓冲池、停麦时统一清理）；停止听写满 `3600s` 后自动卸载顺稿/翻译模型（`MACOSASR_POLISHER_IDLE_UNLOAD_SECONDS`，设 `0` 禁用，下次使用时重新加载）；首帧以 `≥ 0.45s` 有效人声触发并带 10-token 提示词回声早停 + **`~34 ms` 原地零提示词 GPU 恢复**；句末采用两段式可打断推测预跑（停嘴 `0.32s` 先跑极速定稿 ASR，顺稿/翻译推迟至距断句阈值 `0.75s` 内才触发，避免句中思考停顿阻塞实时识别），定稿瞬间仍维持 `final_ms ≈ 0.1 ms` 零等待命中。
- **语义标点双速断句**：完整陈述句 / 问句及闭合中文「……的。」句式在默认 `1.5s` 档下约 **`0.65s`** 即干脆定稿；遇到逗号、连接词或未闭合定语/思考停顿自动保持完整 `Sentence end wait`，防止抢话切句。
- **写入保护与找回**　切换输入框、出现选区或无法确认写入时，App 会暂停本句，避免误删或重复输入。遇到“Write unverified”时，先检查输入框里已有的文字。需要补全时，从悬浮窗的 **Copy** 或菜单里的 **Copy Unconfirmed Sentence** 复制整句，再替换残留草稿。仅保留最近一条未确认定稿，60 秒后从内存清除。复制需要你主动点击，密码框不写入也不缓存。

---

## 依赖清单

| 依赖 | 用途 | 安装方式 |
|------|------|----------|
| Python 3.11+ | ASR Daemon | 系统自带 / Homebrew |
| `.venv` + `requirements.txt` | Python 包 | `./scripts/setup_env.sh` |
| PortAudio | 麦克风采集 | `brew install portaudio` |
| Command Line Tools | 编译 Swift App | `xcode-select --install` |
| `macosAsr Local` 证书 | 稳定签名 | `./scripts/create_codesign_cert.sh` |
| MLX / ONNX 模型 | 首次下载 ~3 GB（ASR）+ ~2.2 MB（Silero VAD） | 首次启动自动从 HuggingFace 拉取并缓存 |

Python 包见 [`requirements.txt`](requirements.txt)。

---

## 日志

| 文件 | 内容 |
|------|------|
| `log/macapp.log` | App：启动、daemon 状态、听写开始/结束、错误 |
| `log/daemon.log` | Daemon：模型加载、VAD 校准、session |

策略见 [`docs/dev/LOGGING.md`](docs/dev/LOGGING.md)。**不记录识别全文**。

排查：

```bash
tail -20 log/macapp.log
tail -20 log/daemon.log
```

---

## 常见问题

| 问题 | 处理 |
|------|------|
| 菜单栏无 🎤 ASR | 系统设置 → 控制中心 → 关闭菜单栏「自动隐藏」 |
| 辅助功能反复失效 | 确认 build 输出 `Signed with: macosAsr Local`；删旧条目重授权 |
| 一直 ⏳ ASR | 等 ~30s；看 `log/daemon.log` 是否模型加载失败 |
| 出现 ⚠️ ASR | daemon 异常退出或 IPC 断开；点菜单 **Restart ASR Daemon**，或按 **⌥Z** 触发重启；看 `log/macapp.log` |
| Live 无文字 | 确认 `trusted=true`（macapp.log）；备忘录在前台再点 Start |
| **⌥Z** 无反应（菜单可用） | 开启 **输入监控**；Quit 后重启；查看 macapp.log 是否有 `hotkey_event_tap_started` |
| codesign 卡住 | 运行 `./scripts/setup_codesign_acl.sh` |
| 退出后 daemon 异常残留 | Quit 会短等后自动终止卡住的 daemon；若极端情况仍有残留，可执行 `pkill -f asr_daemon` |
| 桌面快捷方式移动仓库后失效 | 在新路径重新运行 `./scripts/install_desktop_shortcut.sh` |

---

## 开发

```bash
./scripts/test_p0c.sh           # Swift 编译 + 状态机自测
./scripts/ci_smoke.sh           # 本地 CI 冒烟（含 Python import）
./scripts/build_macapp.sh
```

MacApp 官方构建方式：**仅通过脚本 + swiftc**（无 Xcode 工程文件）。

- MacApp 细节：[`MacApp/README.md`](MacApp/README.md)
- 开发流程：[`docs/dev/LARF.md`](docs/dev/LARF.md)
