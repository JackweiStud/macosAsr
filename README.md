# macosAsr

**English** | [简体中文](README.zh-CN.md)

**True local streaming dictation for Chinese & bilingual developers on Apple Silicon: press `⌥Z` once to speak continuously and watch text stream to your cursor — or speak Chinese and land natural English / French directly with zero backspaces.**

> Powered by `Qwen3-ASR` + `Qwen3-1.7B` (Apple MLX), 100% offline on-device. **MIT open source, free, no Xcode required, no subscriptions, no cloud API keys** — one-line install.

![macosAsr v2.0.0 live demo: streaming Chinese dictation & hot-switch ZH → EN](docs/assets/demo-zh-to-en.gif)

*Live screen recording (1.5×): real-time Chinese streaming dictation → instant hot-switch to `ZH → EN`, landing clean English at the cursor with zero backspaces ([Download HD MP4](https://github.com/JackweiStud/macosAsr/releases/download/v2.0.0/macosAsr-v2.0.0-demo.mp4)).*

Specs: `docs/SDD/` · Progress: `docs/dev/PROGRESS.md` · 🐛 Found a bug or have feedback? [Open a GitHub Issue](https://github.com/JackweiStud/macosAsr/issues)

---

## Why macosAsr?

Most local Mac dictation tools are built around English batch recording (hold, finish speaking, wait, paste), leaving Chinese code-switching and cross-language workflows as afterthoughts. `macosAsr` is built from the ground up for **Chinese / bilingual tech dictation and writing English Prompts, PRs, and Slack messages**:

1. **True On-Device Streaming — Speak Continuously Without Re-Triggering**: Press `⌥Z` once and speak for minutes; live partials refresh in `300–450 ms` with semantic dual-speed endpointing (~`0.65s` snappy commits on complete sentences without cutting off mid-thought) and near-zero wait after you stop.
2. **Native `Qwen3-ASR` for Chinese & Code-Switching + Automatic Technical Unit Formatting**: Unlike English-first `Parakeet` (no native Chinese support) or batch `Whisper`, `macosAsr` handles Mandarin mixed with English technical terms out of the box, with hot-reloaded custom hotwords, dynamic topic hints, and **automatic Chinese technical unit formatting** (`一百兆赫兹` → `100 MHz`, `两个G` → `2 GB`, `比特每秒` → `bps`, while preserving `5G`/`5G-A` and quoted/code literals), plus optional local context from the 120 chars before your cursor.
3. **Out-of-the-Box Local "Speak Chinese → Output English/French"**:
   - **Zero Backspace Pollution**: Source drafts scroll smoothly inside the 2-line Dynamic Island HUD while only the clean final translation lands in your target app;
   - **Anti-Hijack Guardrails & IDE Technical Domain**: Speaking questions to ChatGPT / Claude / Cursor in Chinese translates sentence-by-sentence into English prompts **without the LLM answering your question itself**, and automatically switches to technical terminology inside IDEs and terminals.
4. **Cross-App Safe Injection, Noise-Immune & Privacy-First — 100% Free & Open Source**: Adapts automatically to native AX controls and Electron / WebView / Muse fields (HUD preview + clean single final commit with zero leftover drafts), blocks password fields and credential managers with zero caching, bundles a 2.1 MB CPU-only `Silero ONNX` neural VAD (filters keyboard/mouse/fan noise with zero MLX GPU contention), includes optional CoreAudio system audio auto-mute/restore, and auto-falls back to `hf-mirror.com`.

---

## Install with Your AI Agent

Copy and paste this prompt directly to Claude Code, Cursor, or any local AI agent on your Mac.

```text
Install and verify macosAsr (https://github.com/JackweiStud/macosAsr) on this Mac. Run in order; stop and report if any step fails:

1. Precheck: confirm `uname -m` is `arm64` and `sw_vers -productVersion` >= `15.0`.
2. Download & verify: fetch `macosAsr-*-arm64.dmg` and `SHA256SUMS.txt` from `https://github.com/JackweiStud/macosAsr/releases/latest` and verify with `shasum -a 256`.
3. Install & allow: mount the DMG, copy `macosAsr.app` to `/Applications/`, unmount the DMG; after my confirmation, run `xattr -cr /Applications/macosAsr.app`.
4. Launch: run `open -a macosAsr` and verify the process is running and completes first-launch environment and model setup.
5. Verify: guide me to enable Microphone, Accessibility, and Input Monitoring in System Settings → Privacy & Security; once enabled, I will press `⌥Z` and speak to confirm text appears at the cursor.
```

---

## Honest Comparison

> ✅ Supported ｜ ❌ Not supported ｜ 🟡 Partial / conditional  
> *(Compiled from public product docs as of 2026-12; PRs/issues welcome if anything changes)*

| Feature | **macosAsr (This Repo)** | **VoiceInk** | **Superwhisper** | **Doubao Input (Mac)** | **Typeless** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Local True Streaming** *(no wait-after-stop paste)* | ✅ **On-device streaming + semantic endpointing** | ❌ Local is batch after stop *(streaming requires cloud)* | ❌ Batch after stop | ✅ Cloud streaming | ❌ Batch after stop |
| **Chinese & Bilingual Local Engine** | ✅ **Native `Qwen3-ASR` + hotwords + unit formatting** | 🟡 Parakeet lacks Chinese; falls back to Whisper | 🟡 Stronger in English | ✅ Strong cloud Chinese/dialects | ✅ Strong cloud multilingual |
| **Local Real-Time Translation** *(ZH → EN/FR)* | ✅ **Built-in `Qwen3-1.7B` + anti-hijack + 0 backspace** | 🟡 Requires external local LLM or cloud API | 🟡 Whisper EN-only or Pro mode | ❌ Focused on transcription/polish | ❌ Cloud translation |
| **100% Offline, Zero Upload** | ✅ Qwen3 + MLX on-device | ✅ Local models supported | ✅ Free tier supports local | ❌ Cloud-first *(basic offline pack)* | ❌ Cloud processing |
| **Open Source & Free Pre-Built App** | ✅ **MIT, 1-line install without Xcode** | 🟡 GPL *(free requires Xcode build; notarized app from $25)* | ❌ $85/yr or $250 lifetime | ❌ Closed-source free | ❌ Closed-source *(capped free; Pro $12–$30/mo)* |
| **Auto-Mute / Pause Media While Dictating** | ✅ CoreAudio mute & restore | ✅ Mute / pause media | ✅ Pause / mute / duck audio | ❌ No native system mute control | ✅ Mute when dictating |
| **Cross-Platform & Apple Notarized** | ❌ Apple Silicon Mac only *(unnotarized; 1-liner skips warning)* | 🟡 macOS only *(paid build notarized)* | ✅ All platforms + notarized | ✅ All platforms + signed | ✅ All platforms + notarized |

**Bottom line: If you're on an Apple Silicon Mac, start with `macosAsr`.**
- ✅ **Pick `macosAsr`**: Free (MIT), 100% offline, **true continuous streaming** with `⌥Z`, rock-solid Mandarin + English tech code-switching, and out-of-the-box zero-backspace Chinese-to-English straight into your IDE or AI chat — run the one-liner below and you're up in ~1 minute.
- Only look elsewhere if you specifically need **Windows/iOS sync** (paid Superwhisper / Typeless) or **heavy regional dialect support and don't mind cloud audio** (Doubao Input).

---

## Measured Speed & Experience (Apple Silicon M4)

| Scenario | M4 Measured Speed | Real-World Experience |
| :--- | :--- | :--- |
| **Live Streaming Text** | **300–450 ms** | Words appear as you speak, staying smooth across 25–30 s continuous speech |
| **Final Commit Latency** | **Near-instant (~0.1 ms)** | Commits immediately once a pause settles — no spinning wait after stopping |
| **Local Translation / Polish** | **85–440 ms** | Typical sentences land clean English/French in <0.5 s (~0.9–1.6 s for 100+ chars), zero backspaces |
| **Noise-Immune Voice Detection** | **~0.13 ms / frame** | Ignores typing, mouse clicks, and fan noise while keeping soft word endings, zero GPU contention |

*Note: Measured on an Apple Silicon M4 (`Qwen3-ASR-0.6B-8bit` default); varies by chip and utterance length. Formal multi-sample CER benchmarks are pending.*

---

## Quick Install (Recommended — No Xcode or Manual Python Setup)

> **Platform requirement**: **Apple Silicon Mac (M1 / M2 / M3 / M4), macOS 15.0+**, 16 GB RAM recommended.  
> **Not supported**: **Windows, Linux, and Intel Macs** (relies on Apple MLX unified-memory GPU and native macOS Accessibility/CoreAudio APIs).

### Option 1: One-Line Install (Zero Gatekeeper Popup)

Open **Terminal** and run:

```bash
curl -fsSL https://raw.githubusercontent.com/JackweiStud/macosAsr/main/install.sh | bash
```

Mainland China mirror:

```bash
curl -fsSL https://ghfast.top/https://raw.githubusercontent.com/JackweiStud/macosAsr/main/install.sh | bash
```

What this does automatically:
- Checks that you are on Apple Silicon + macOS 15+;
- Downloads the pre-built standalone `macosAsr.app` into `/Applications` (or `~/Applications` if needed);
- Bootstraps an isolated Python 3.12 + MLX runtime into `~/Library/Application Support/macosAsr/venv` (zero `sudo` / Mac password required);
- Launches `macosAsr` directly without browser quarantine prompts.

### Option 2: Download `.dmg` / `.zip` from GitHub Releases

1. Download **`macosAsr-v2.1.0-arm64.dmg`** (or `.zip`) from [GitHub Releases](https://github.com/JackweiStud/macosAsr/releases/latest) and drag `macosAsr.app` to **Applications**.
2. **First launch on macOS 15 Sequoia** (currently ad-hoc signed while pre-notarization): if macOS blocks the downloaded app, either run once in Terminal:
   ```bash
   xattr -cr /Applications/macosAsr.app
   ```
   or open **System Settings → Privacy & Security**, scroll to the bottom, and click **Open Anyway**.
3. On first launch, the menu bar shows `⏳ Setup…` for ~1–2 minutes while initializing the local Python/MLX runtime, then `⏳ %` while downloading the default model (`Silero VAD` is bundled; Mainland China users automatically fall back to `hf-mirror.com`, configurable in `Settings…`).

### Grant Two Permissions (One-Time)

Once **`🎤 ASR`** appears in the menu bar:
1. **System Settings → Privacy & Security → Accessibility** → enable **`macosAsr`** (lets it type at your cursor).
2. **System Settings → Privacy & Security → Input Monitoring** → enable **`macosAsr`** (enables global **`⌥Z`** shortcut).
3. Click **`🎤 ASR → Quit (⌘Q)`** and reopen `macosAsr.app`.

---

## Who is this for?

**For Apple Silicon Mac users & developers** who want 100% local voice dictation and real-time Chinese ↔ English/French cursor translation without cloud subscriptions.

**Not a good fit if you:**

- Use **Windows, Linux, or an Intel Mac**, or macOS 14 or older
- Won’t grant **Accessibility** (required to inject text at the cursor) or **Input Monitoring** (required for the global **⌥Z** shortcut)

Distribution: **MIT open source on GitHub** ([LICENSE](LICENSE)).

---

## Third-party licenses

| Component | Role | License / notes |
|-----------|------|-----------------|
| **macosAsr code** | App + daemon | [MIT](LICENSE) |
| **ASR logic** | `asr/` core | Derived from ASR-QWEN; see [NOTICE](NOTICE) |
| **[mlx](https://github.com/ml-explore/mlx)** / **[mlx-lm](https://github.com/ml-explore/mlx-lm)** | Local inference (Qwen3-ASR loader derived from [mlx-audio](https://github.com/Blaizzy/mlx-audio), MIT) | Apache-2.0 / MIT (see [NOTICE](NOTICE)) |
| **[Qwen3-ASR](https://huggingface.co/mlx-community/Qwen3-ASR-0.6B-8bit)** | Default ASR model | Downloaded from Hugging Face on first run; follow model card / Qwen terms |
| **[Silero VAD](https://huggingface.co/onnx-community/silero-vad)** | Pure-NumPy CPU neural VAD | MIT (~2.2 MB ONNX bundled in app; pure NumPy, no `onnxruntime` needed; falls back to RMS if unavailable) |
| **numpy**, **sounddevice** | Audio / numerics | Upstream licenses (BSD / MIT) |
| **PortAudio** (optional system dep) | Mic backend | [portaudio.com](http://www.portaudio.com/) |

Model weights are **not** shipped in this repo. First launch downloads ~**3 GB** over the network. Default model: **`mlx-community/Qwen3-ASR-0.6B-8bit`**.

---

## Build from Source (For Developers)

> Normal users can skip this section and use **Quick Install** above.

| Item | Requirement |
|------|-------------|
| OS | **macOS 15.0+** (Apple Silicon) |
| Python | **3.11+** (3.12 recommended; 3.14 tested locally) |
| RAM | 16 GB recommended (0.6B model) |
| Tools | Xcode **Command Line Tools** (`xcode-select --install`) — **not** full Xcode.app |
| Build | **`scripts/build_macapp.sh`** (`swiftc`) or **`scripts/build_release.sh`** — no `.xcodeproj` in repo |
| Optional | [Homebrew](https://brew.sh) (for PortAudio) |

### First-time source setup

### 1. Clone

```bash
git clone https://github.com/JackweiStud/macosAsr.git
cd macosAsr
```

### 2. Python environment

```bash
./scripts/setup_env.sh
```

Creates `.venv/` and installs pinned packages from `requirements.txt`:

- `mlx` / `mlx-lm` — local ASR (via bundled `asr/qwen3_asr_mlx`) and oral polish / translation
- `numpy` / `sounddevice` — audio capture and pure-NumPy CPU Silero neural VAD (automatically falls back to RMS if unavailable)

If the mic produces no data, install PortAudio:

```bash
brew install portaudio
```

### 3. Code-sign certificate (once)

Avoids losing Accessibility after rebuilds:

```bash
./scripts/create_codesign_cert.sh
```

Enter your **Mac login password** when prompted to set the keychain ACL (one time).

### 4. Build the menu bar app

```bash
./scripts/build_macapp.sh
```

Expected: `Signed with: macosAsr Local`

> **Command Line Tools only** — you do not need Xcode.app; this repo has no `.xcodeproj`.

### 5. Launch

```bash
./scripts/launch_macapp.sh
```

Menu bar shows **`⏳ ASR`** (or **`⏳ 42%`** with floating progress capsule on first-time model download), then **`🎤 ASR`** in ~**3.5–4.7s** once models are cached (single-pass native warmup + Silero ONNX neural VAD load — no blocking 3s quiet calibration required).

> You do **not** need to run `python -m asr_daemon` manually; the app starts it. With Silero neural VAD active by default, ambient noise shifts rarely require recalibration; you can still click **Recalibrate Noise…** while idle to refresh the HUD waveform scale or RMS fallback threshold without restarting.

### 6. Accessibility (once)

1. **System Settings → Privacy & Security → Accessibility**
2. Enable **macosAsrApp** (toggle ON / blue)
3. If it still fails: remove the old entry with **「−」**, run `./scripts/launch_macapp.sh` again, re-enable
4. **🎤 ASR → Quit (⌘Q)**, then launch again

### 6b. Input Monitoring (once, for global ⌥Z)

1. **System Settings → Privacy & Security → Input Monitoring**
2. Enable **macosAsrApp** (toggle ON)
3. **🎤 ASR → Quit (⌘Q)**, then launch again

Without this, the menu still works; **⌥Z** only works globally after authorization.

### 7. Live dictation

1. Open **Notes** (or another app you’ve verified), place the cursor
2. Press **⌥Z** to start (or menu bar **🎤 ASR → Start Live Dictation**)
3. Speak (Chinese or English — set language under **Settings…**)
4. Press **⌥Z** again to stop (or **Stop Live Dictation**)

While dictating, the menu bar shows **`🟢 Dictating…`** (or **`🟢 → EN` / `🟢 → FR` / `🟢 → ZH`** when cross-language output translation is active) alongside a minimal non-activating floating HUD capsule anchored slightly above your mouse cursor on whichever display you start from (auto-flips below near the top edge, shows a steady `Listening` title with a damped 7-bar mic waveform; stays compact for native AX fields and locks to a fixed 2-line preview box for non-AX apps and cross-language translation so it never jumps in size; committed text gently fades in place and clears after 5 seconds; drag freely across displays, double-click to re-anchor near the cursor, never steals focus or interrupts dictation).

**Stopping and editing.** Press ⌥Z or choose **Stop Live Dictation** to close the microphone and finish the last sentence from buffered audio. Wait for Ready before editing. Typing or clicking in the editor cancels pending writes for the current sentence. If stopping times out, check the last sentence.

**Live text.** Dictation adapts to the focused field automatically. Reliable fields show drafts as you speak. In Muse and fields that cannot reliably update drafts, the floating preview shows your words and the app inserts the final sentence once. Cross-language dictation inserts only the translation and warns you if translation fails.

**Switching apps while translating.** Click another field or press ⌘Tab while the preview is still in the HUD. The translation follows the current caret until writing starts. Typing or pressing Return cancels pending speech. Secure fields and active selections are protected. If focus moves during a write or the result is uncertain, the app avoids replaying the sentence. Check the field before using Copy to recover text.

**Microphone and backlog.** After startup calibration the mic stays closed while idle. The app attempts to reconnect when the default input changes or callbacks stop. With live callbacks, an input that has delivered only zeros since opening gets a default input mute check at 4 seconds and one reconnect at 8 seconds; zeros that follow real audio are treated as noise gating and do not reconnect. Confirmed mute defers reconnect with checks every 4 seconds. Pinned devices and unknown mute states retain the 8-second fallback. Check for missed words during the switch. Disconnecting the client that started dictation releases the mic. When processing falls behind, the app pauses optional draft updates and model-based polishing while preserving final recognition and translation. If audio frames are lost, repeat the affected sentence when prompted.

### 8. (Optional) Desktop shortcut

Skip this if you prefer `./scripts/launch_macapp.sh` only.

```bash
./scripts/install_desktop_shortcut.sh
```

Creates **`~/Desktop/macosAsr.app`** (launcher icon). Double-click to start — same as `launch_macapp.sh`.

The clone path is stored in `~/Library/Application Support/macosAsr/repo_root` (not baked into the Desktop app). **If you move the repository**, re-run the install script above.

---

## Why code signing?

macOS **Accessibility** permission is tied to the app’s **code identity**. Without a stable certificate:

| Signing | After each `./scripts/build_macapp.sh` |
|---------|----------------------------------------|
| **Ad-hoc** (`codesign -`) | Signature hash changes → Accessibility often **breaks**; you must re-authorize |
| **`macosAsr Local`** (recommended) | Same identity → toggle usually **stays valid** across rebuilds |

Step 3 (`create_codesign_cert.sh`) creates a **local self-signed** cert for development — not Apple Developer Program, not App Store. You can build without it (falls back to ad-hoc), but expect more permission friction.

---

## Launch options

| Method | Command / action | Notes |
|--------|------------------|-------|
| **CLI (dev)** | `./scripts/launch_macapp.sh` | Sets `MACOSASR_ROOT`, kills old instance, cleans stale socket |
| **Desktop** | `./scripts/install_desktop_shortcut.sh` then double-click **`~/Desktop/macosAsr.app`** | Writes `Application Support/macosAsr/repo_root`; re-run install if you move the clone |
| **Login item** | `./scripts/install_login_item.sh install` | Uses same `launch.sh`; remove: `uninstall` |

**Quit (⌘Q)** shuts down the app **and** `asr_daemon`, freeing model memory. If the daemon is stuck, the app waits briefly and then terminates it.

### Desktop shortcut details

1. Run once from your clone: `./scripts/install_desktop_shortcut.sh`
2. A mic-icon **`macosAsr.app`** appears on the Desktop (wrapper, not a copy of the full build)
3. Path resolution: `~/Library/Application Support/macosAsr/launch.sh` reads `repo_root`
4. After **`git clone` to a new directory** or moving the folder: run the install script again

---

## Daily use

```bash
cd /path/to/macosAsr
./scripts/launch_macapp.sh
```

Wait for **`🎤 ASR`** → focus target app → **⌥Z** to start → speak → **⌥Z** to stop.

After code changes:

```bash
./scripts/build_macapp.sh
./scripts/launch_macapp.sh
```

With the `macosAsr Local` cert, you usually **don’t** need to re-grant Accessibility.

### Settings & dictation tuning

Open **🎤 ASR → Settings…** to configure and persist options in `~/Library/Application Support/macosAsr/config.json`:

- **Recognition language**: Chinese / English
- **Output language (real-time local translation, hot-switched without restart)**: `Chinese` / `English` / `French` — switchable anytime from **Settings…** or directly from the menu bar (**Output Language** submenu, including mid-dictation; env override `MACOSASR_OUTPUT_LANGUAGE` is also supported).
  - When different from Recognition language (e.g. speak Chinese → output English or French), live source-language partials stay staged inside the expanding Dynamic Island HUD (2-line teleprompter-style vertical line-by-line rolling viewport anchored upward away from the cursor, with zero horizontal character crawling) and never touch the target input box — at sentence end, only the clean translated text lands at the cursor with zero backspaces and automatic inter-sentence spaces between consecutive English/French sentences.
  - Reuses the local `mlx-community/Qwen3-1.7B-4bit` model with per-language and scene-aware (`general` vs `technical` for IDEs/terminals when window context is enabled) Prefix KV caches and `<text>...</text>` prompt isolation during the end-of-speech silence prefetch window (~`115–440 ms` compute completely hidden inside the pause → `~0.1 ms` perceived finalization tail latency), translating strictly sentence by sentence without summarizing or answering dictated questions (`answered_question` & anti-compression guardrails), enforcing zero untranslated CJK leakage (`cjk == 0`), natural opening-phrase handling, structural/hotword-driven technical term preservation, and an automatic 1-shot self-healing repair retry if a guardrail rejects pass 1.
  - Menu bar and HUD display clear **`→ EN` / `→ FR` / `→ ZH`** indicators so you always know when translation mode is active.
- **ASR model**: defaults to `mlx-community/Qwen3-ASR-0.6B-8bit` (recommended for lowest-latency streaming); `Qwen3-ASR-1.7B-8bit` is also available for higher mixed-language & proper-noun accuracy (~`300–360 ms` streaming peak; pair with `0.5s` live refresh; model switch requires restarting the app)
- **Sentence end wait / Live text refresh**: hot-applied immediately without restarting (env overrides `MACOSASR_PARTIAL_INTERVAL` and `MACOSASR_VAD_END_SILENCE` are also supported)
- **Chinese dictation terms** add up to eight ASR hints from specific topics in the last three utterances and the optional window title. User terms take priority. Only the last sentence is kept verbatim. Changing input language or ending the session clears history. Translation skips these hints.
- **Format technical units in Chinese dictation** is on by default, including for older settings files. Local rules format Chinese finals before optional polishing or translation, leaving live previews untouched. Examples include `一百兆赫兹` → `100 MHz`, `两个G` → `2 GB`, and `十到二十毫秒` → `10-20 ms`. The setting takes effect without restarting or loading another model.
  - Covers frequency, data and frame rates, storage, signal and electrical quantities, and subsecond timing. Standalone labels such as `单位是比特每秒` are supported. Ambiguous `500兆`, mobile generations such as `5G-A`, existing symbols, and recognized literals are left alone.
- **Custom hotwords / terms**: pre-populated with common developer terms, editable (with standard `⌘V/⌘C/⌘X/⌘A/⌘Z` shortcuts and plain-text right-click paste) and hot-applied via **Save & Apply** to improve mixed-language technical terminology accuracy
- **Oral polish (2 modes, hot-switched without restart)**:
  - `Off (default)` disables polishing. For raw Chinese dictation, also disable technical unit formatting and select Chinese output.
  - `Local LLM (rules + Qwen3 1.7B)`: receives the source after optional unit formatting and runs end-of-utterance local smoothing (short inputs use 0 ms deterministic rules only; longer inputs use lazy-loaded `mlx-community/Qwen3-1.7B-4bit` with Prefix KV Cache reuse, bit-exact Prompt-Lookup Copy-Speculative decoding, and strict guardrails protecting numbers, units, technical terms, and negations — falling back safely to the cleaned source if rejected or unavailable; ~85–330 ms hidden inside the end-of-speech silence window, ~1 GB RAM loaded on demand and freed immediately when switched back to `Off`). Phonetic suggestions are limited to [offline evaluation](docs/fix/asr-term-correction-retrospective.md#复核后的实现与评测).
- **Read active window & cursor context (off by default)**: opt-in local-only context capture at `⌥Z` start (reads active window title and up to 120 chars before the cursor; never logged; automatically skips password fields and credential managers)
- **Show floating status HUD capsule while dictating (on by default)**: toggles the draggable non-activating HUD capsule immediately
- **Mute system audio output while dictating (off by default, optional)**: uses native CoreAudio to mute Mac speaker/output playback during dictation (preventing media bleed) and restores your exact previous mute state when dictation stops or exits (skips if already muted or unsupported)

**Streaming, neural VAD & endpointing (enabled by default)**:

- **Silero ONNX neural VAD (pure-NumPy CPU + automatic RMS fallback)**: runs bundled `silero_vad.onnx` (~2.2 MB on pure CPU NumPy + Apple Accelerate BLAS, `~0.06 ms` per 32 ms frame, no `onnxruntime` required, zero MLX GPU contention) with dual-threshold hysteresis (`0.50` enter / `0.35` release) to ignore keyboard clicks, mouse taps, fans, and ambient noise while preserving soft speech endings without blocking startup for 3s quiet calibration; configurable via `MACOSASR_VAD_BACKEND`, `MACOSASR_VAD_SPEECH_THRESHOLD`, `MACOSASR_VAD_RELEASE_THRESHOLD`, and `MACOSASR_VAD_SILERO_MODEL`, and automatically falls back to RMS when unavailable.
- **Native Qwen3-ASR 8s block-cached + 3-layer KV + speech-first anti-stutter streaming**: caches completed 8s `AudioEncoder` blocks, freezes static prompt + completed 8s audio block KV in a single causal pass, runs a non-blocking one-shot session warmup at `⌥Z` start (building prompt KV immediately and warming cold `AudioEncoder` pages after `30s+` idle, yielding whenever real speech arrives, and keeping the MLX Metal buffer pool warm between sentences), releases the post-processing model after `3600s` without dictation (`MACOSASR_POLISHER_IDLE_UNLOAD_SECONDS`, `0` disables; it reloads on next use), gates the first partial on `≥ 0.45s` voiced speech with 10-token prompt-echo early-abort + in-place `~34 ms` zero-prompt GPU recovery, and uses two-stage speech-interruptible speculative prefetch during trailing silence (Stage 1 fast ASR at `0.32s`, Stage 2 `OralPolisher`/translation deferred until within `0.75s` of sentence end so mid-sentence thinking pauses never block live recognition) for `~0.1 ms` finalization tail latency.
- **Semantic dual-speed endpointing**: closes complete declarative/question sentences (including closed Mandarin `……的。` predicates) quickly (`0.65s` on the default `1.5s` end-wait) while holding the full configured `Sentence end wait` on mid-thought pauses, conjunctions, or unfinished modifiers.
- **Write protection and recovery.** Dictation pauses the current sentence if focus moves, a selection appears or a write cannot be confirmed. If you see “Write unverified”, check the field first. Use **Copy** in the floating preview or **Copy Unconfirmed Sentence** in the menu to replace any leftover draft with the complete sentence. Only the latest unconfirmed final is held in memory for up to 60 seconds. The clipboard changes only when you choose Copy. Secure fields block both input and recovery.

---

## Dependencies

| Dependency | Purpose | Install |
|------------|---------|---------|
| Python 3.11+ | ASR daemon | System / Homebrew |
| `.venv` + `requirements.txt` | Python packages | `./scripts/setup_env.sh` |
| PortAudio | Microphone | `brew install portaudio` |
| Command Line Tools | Swift build | `xcode-select --install` |
| `macosAsr Local` cert | Stable signing | `./scripts/create_codesign_cert.sh` |
| MLX / ONNX models | ~3 GB (ASR) + ~2.2 MB (Silero VAD) first download | Auto from Hugging Face on first run |

See [`requirements.txt`](requirements.txt) for pinned Python versions.

---

## Logs

| File | Contents |
|------|----------|
| `log/macapp.log` | App: launch, daemon state, dictation, errors |
| `log/daemon.log` | Daemon: model load, VAD calibration, sessions |

Policy: [`docs/dev/LOGGING.md`](docs/dev/LOGGING.md). **Full transcript text is not logged.**

```bash
tail -20 log/macapp.log
tail -20 log/daemon.log
```

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| No 🎤 ASR in menu bar | System Settings → Control Center → disable “Automatically hide and show the menu bar” |
| Accessibility keeps breaking | Confirm build says `Signed with: macosAsr Local`; remove old entry and re-grant |
| Stuck on ⏳ ASR | Wait ~30s; check `log/daemon.log` for model load errors |
| ⚠️ ASR appears | The daemon exited or IPC broke; click **Restart ASR Daemon**, or press **⌥Z** to respawn; check `log/macapp.log` |
| Live but no text | Check `trusted=true` in macapp.log; bring Notes to front before Start |
| **⌥Z** does nothing (menu works) | Grant **Input Monitoring**; Quit and relaunch; check `hotkey_event_tap_started` in macapp.log |
| codesign hangs | Run `./scripts/setup_codesign_acl.sh` |
| Stale daemon process after quit | Quit waits briefly and terminates a stuck daemon automatically; if a stale process still remains, run `pkill -f asr_daemon` |
| Desktop shortcut fails after moving repo | Re-run `./scripts/install_desktop_shortcut.sh` from the new clone path |

---

## Development

```bash
./scripts/test_p0c.sh      # Swift compile + state machine self-test
./scripts/ci_smoke.sh      # Local CI smoke (Python import)
./scripts/build_macapp.sh
```

Official MacApp build: **swiftc via scripts only** (no Xcode project file).

- MacApp details: [`MacApp/README.md`](MacApp/README.md)
- Workflow: [`docs/dev/LARF.md`](docs/dev/LARF.md)
