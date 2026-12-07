# macosAsr

**English** | [简体中文](README.zh-CN.md)

**Local menu-bar dictation for macOS**: stream text to the cursor in any app. Audio stays on your machine (Qwen3-ASR + MLX).

Specs: `docs/SDD/` · Progress: `docs/dev/PROGRESS.md`

---

## Core benefits

- **Local-first inference**: Qwen3-ASR + MLX keep audio on your machine.
- **Text lands at the cursor**: no copy/paste, no app switching, no transcript cleanup.
- **Real-time on-device translation**: optionally speak in Chinese (or English) and stream natural English, French, or Chinese directly to the cursor (`→ EN / → FR / → ZH`) with zero cloud round-trip.
- **Neural noise-immune VAD + optional output auto-mute**: CPU-only Silero ONNX neural VAD filters keyboard clicks, mouse taps, fans, and ambient noise while preserving soft speech endings (zero MLX GPU contention), paired with an optional native CoreAudio toggle that mutes Mac media playback during dictation and restores your exact prior state afterward.
- **Menu-bar workflow**: lightweight Swift shell + Python daemon, built for self-hosted use.

> **Local performance (Apple Silicon M4)**: On-device streaming ASR (`Qwen3-ASR-0.6B/1.7B-8bit`) paired with CPU Silero ONNX neural VAD (`~0.13 ms` per 32 ms frame, zero blocking startup quiet-calibration) warms up in **~3.6–4.7 s**, refreshes live partials in **~300–450 ms** even across 25–30 s continuous speech, and finishes with **~0.1 ms** perceived finalization latency (`~4 ms` cursor injection; `~5–6 ms` CoreAudio mute/restore) via silence-window speculative prefetch. Real-time local oral polishing and Chinese/English/French translation (`Qwen3-1.7B-4bit` with Prefix KV cache) run in **~85–440 ms** on typical utterances (~`0.9–1.6 s` on 100+ char multi-sentence passages), streaming drafts inside the Dynamic Island HUD and landing faithful, sentence-by-sentence translations at the cursor with zero backspaces and zero cloud calls.

> In the current build, start/stop dictation via **⌥Z** (Option+Z) from any app, or from the menu bar with **Start Live Dictation / Stop Live Dictation** (also shown as **⌥Z**).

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

1. Download **`macosAsr-v0.2.0-arm64.dmg`** (or `.zip`) from [GitHub Releases](https://github.com/JackweiStud/macosAsr/releases/latest) and drag `macosAsr.app` to **Applications**.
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

## Why not another dictation tool?

- **Not cloud dictation**: your audio stays local, which is better for privacy and offline use.
- **Not a record-then-paste workflow**: text is injected directly into the active app instead of leaving you with a transcript to move around.
- **Not a black-box consumer app**: you can build it, inspect logs, switch language and model settings, and control the behavior yourself.

---

## Third-party licenses

| Component | Role | License / notes |
|-----------|------|-----------------|
| **macosAsr code** | App + daemon | [MIT](LICENSE) |
| **ASR logic** | `asr/` core | Derived from ASR-QWEN; see [NOTICE](NOTICE) |
| **[mlx](https://github.com/ml-explore/mlx)** / **[mlx-audio](https://github.com/ml-explore/mlx-audio)** | Local inference | Apache-2.0 (see upstream repos) |
| **[Qwen3-ASR](https://huggingface.co/mlx-community/Qwen3-ASR-0.6B-8bit)** | Default ASR model | Downloaded from Hugging Face on first run; follow model card / Qwen terms |
| **[Silero VAD](https://huggingface.co/onnx-community/silero-vad)** / **[onnxruntime](https://onnxruntime.ai/)** | CPU neural VAD | MIT (~2.1 MB ONNX bundled in app; falls back to RMS if absent) |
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
git clone https://github.com/<your-org>/macosAsr.git
cd macosAsr
```

### 2. Python environment

```bash
./scripts/setup_env.sh
```

Creates `.venv/` and installs pinned packages from `requirements.txt`:

- `mlx` / `mlx-audio` — local ASR
- `onnxruntime` — CPU Silero neural VAD (automatically falls back to RMS if unavailable)
- `numpy` / `sounddevice` — audio capture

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

While dictating, the menu bar shows **`🟢 Dictating…`** (or **`🟢 → EN` / `🟢 → FR` / `🟢 → ZH`** when cross-language output translation is active) alongside a minimal non-activating floating HUD capsule anchored slightly above your mouse cursor on whichever display you start from (auto-flips below near the top edge, shows a live 7-bar mic waveform and `Listening` / `Speaking` / `Polishing…` / `Translating…` status; in cross-language mode, smoothly expands upward into a 2-line vertical line-by-line rolling draft preview so the target input box receives only clean final translations with zero backspaces; drag freely across displays, double-click to re-anchor near the cursor, never steals focus or interrupts dictation).

After startup calibration, the microphone is closed while idle; the macOS recording indicator should only appear during calibration or active dictation. If you type or click while dictating, the app discards the current uncommitted ASR pending text and only appends afterward, so it does not backspace over what you just entered.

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
- **Custom hotwords / terms**: pre-populated with common developer terms, editable and hot-applied via **Save & Apply** to improve mixed-language technical terminology accuracy
- **Oral polish (2 modes, hot-switched without restart)**:
  - `Off (default, raw dictation)`: 0 extra RAM, 0 extra latency, verbatim dictation
  - `Local LLM (rules + Qwen3 1.7B)`: end-of-utterance local smoothing (deterministic filler/stutter rules + lazy-loaded `mlx-community/Qwen3-1.7B-4bit` with Prefix KV Cache reuse + bit-exact Prompt-Lookup Copy-Speculative decoding + strict anti-truncation/anti-expansion/term-preservation guardrails; ~85–330 ms hidden inside the end-of-speech silence window via speculative prefetch, ~1 GB RAM loaded on demand and freed immediately when switched back to `Off`)
- **Read active window & cursor context (off by default)**: opt-in local-only context capture at `⌥Z` start (reads active window title and up to 120 chars before the cursor; never logged; automatically skips password fields and credential managers)
- **Show floating status HUD capsule while dictating (on by default)**: toggles the draggable non-activating HUD capsule immediately
- **Mute system audio output while dictating (off by default, optional)**: uses native CoreAudio to mute Mac speaker/output playback during dictation (preventing media bleed) and restores your exact previous mute state when dictation stops or exits (skips if already muted or unsupported)

**Streaming, neural VAD & endpointing (enabled by default)**:

- **Silero ONNX neural VAD (CPU-only + automatic RMS fallback)**: runs `silero_vad.onnx` (~2.2 MB via single-thread `onnxruntime` CPU, `~0.13 ms` per 32 ms frame, zero MLX GPU contention) with dual-threshold hysteresis (`0.50` enter / `0.35` release) to ignore keyboard clicks, mouse taps, fans, and ambient noise while preserving soft speech endings without blocking startup for 3s quiet calibration; configurable via `MACOSASR_VAD_BACKEND`, `MACOSASR_VAD_SPEECH_THRESHOLD`, `MACOSASR_VAD_RELEASE_THRESHOLD`, and `MACOSASR_VAD_SILERO_MODEL`, and automatically falls back to RMS when unavailable.
- **Native Qwen3-ASR 8s block-cached + 3-layer KV + speculative streaming**: caches completed 8s `AudioEncoder` blocks, freezes static prompt + completed 8s audio block KV in a single causal pass, gates the first partial on `≥ 0.45s` voiced speech with 10-token prompt-echo early-abort + in-place `~34 ms` zero-prompt GPU recovery (reusing cached audio features & dual-slot prompt KV so real speech is never dropped while silent breath echoes are cleanly suppressed), and speculatively prefetches final ASR + oral polish during the trailing silence window (`0.32s+`) for `~0.1 ms` finalization tail latency.
- **Semantic dual-speed endpointing**: closes complete declarative/question sentences (including closed Mandarin `……的。` predicates) quickly (`0.65s` on the default `1.5s` end-wait) while holding the full configured `Sentence end wait` on mid-thought pauses, conjunctions, or unfinished modifiers.
- **Atomic AX + chunked CGEvent injection with inter-sentence spacing**: uses verified atomic Accessibility range replacement (`< 1 ms`, zero flicker) on native text inputs, falls back seamlessly to chunked UTF-16 `CGEvent` injection with paced bulk-backspace on Electron/WebView apps, and automatically inserts a single space between consecutive uninterrupted Latin-script sentences without affecting Chinese text or post-click/newline input.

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
| **Ω** appears when pressing ⌥Z | Rebuild latest app (tap should consume ⌥Z); confirm Accessibility is ON |
| codesign hangs | Run `./scripts/setup_codesign_acl.sh` |
| Quit greyed out | Rebuild (Quit must target the app action) |
| Daemon still in memory after quit | Rebuild the latest app; Quit now waits briefly and terminates a stuck daemon. If a stale process remains, run `pkill -f asr_daemon` |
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
