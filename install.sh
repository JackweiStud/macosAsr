#!/usr/bin/env bash
# One-line installer for macosAsr (Apple Silicon macOS 15.0+ only)
set -euo pipefail

VERSION="${MACOSASR_VERSION:-v0.2.0}"
REPO="JackweiStud/macosAsr"
ZIP_NAME="macosAsr-${VERSION}-arm64.zip"

OS_NAME="${MACOSASR_TEST_OS:-$(uname -s)}"
ARCH_NAME="${MACOSASR_TEST_ARCH:-$(uname -m)}"

if [[ "$OS_NAME" != "Darwin" ]]; then
  echo "❌ macosAsr 仅支持 macOS（Apple Silicon M1/M2/M3/M4），不支持 Windows 或 Linux。" >&2
  echo "   macosAsr is macOS-only (Apple Silicon). Windows and Linux are not supported because it relies on Apple MLX and native macOS APIs." >&2
  exit 1
fi

if [[ "$ARCH_NAME" != "arm64" ]]; then
  echo "❌ macosAsr 仅支持 Apple Silicon（M 系列芯片），不支持 Intel Mac（x86_64）。" >&2
  echo "   macosAsr requires Apple Silicon (arm64) for MLX unified-memory inference; Intel Macs are not supported." >&2
  exit 1
fi

MACOS_VER="${MACOSASR_TEST_MACOS_VER:-$(sw_vers -productVersion)}"
MACOS_MAJOR="${MACOS_VER%%.*}"
if [[ "$MACOS_MAJOR" -lt 15 ]]; then
  echo "❌ macosAsr 需要 macOS 15.0 (Sequoia) 或更高版本，当前版本为 ${MACOS_VER}。" >&2
  echo "   macosAsr requires macOS 15.0+ (detected ${MACOS_VER})." >&2
  exit 1
fi

if [[ -n "${MACOSASR_INSTALL_DIR:-}" ]]; then
  INSTALL_DIR="$MACOSASR_INSTALL_DIR"
elif [[ -w /Applications ]]; then
  INSTALL_DIR="/Applications"
else
  INSTALL_DIR="${HOME}/Applications"
fi

mkdir -p "$INSTALL_DIR"
APP_DEST="${INSTALL_DIR}/macosAsr.app"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
ZIP_PATH="${TMP_DIR}/${ZIP_NAME}"

echo "==> [1/3] 获取 macosAsr ${VERSION}..."
if [[ -n "${MACOSASR_ZIP_SOURCE:-}" ]]; then
  cp "$MACOSASR_ZIP_SOURCE" "$ZIP_PATH"
else
  GH_URL="https://github.com/${REPO}/releases/download/${VERSION}/${ZIP_NAME}"
  MIRROR_URL="https://ghfast.top/${GH_URL}"
  if ! curl -fL --connect-timeout 6 --max-time 120 "$GH_URL" -o "$ZIP_PATH"; then
    echo "    GitHub 直连较慢或不可达，自动切换国内加速镜像..."
    curl -fL --connect-timeout 8 --max-time 180 "$MIRROR_URL" -o "$ZIP_PATH"
  fi
fi

echo "==> [2/3] 安装到 ${APP_DEST}..."
pkill -x macosAsrApp 2>/dev/null || true
sleep 0.3
rm -rf "$APP_DEST"
ditto -x -k "$ZIP_PATH" "$INSTALL_DIR"
xattr -cr "$APP_DEST" 2>/dev/null || true

echo "==> [3/3] 初始化本地 Python 3.12 + MLX 运行环境（首次约 1–2 分钟）..."
"$APP_DEST/Contents/Resources/bootstrap_runtime.sh"

if [[ "${MACOSASR_NO_OPEN:-0}" != "1" ]]; then
  open "$APP_DEST"
fi

echo ""
echo "✅ macosAsr ${VERSION} 安装完成！"
echo "------------------------------------------------------------"
echo "1. 菜单栏右上角会出现「⏳ ASR / ⏳ 42%」，首次会自动下载本地语音模型（支持国内自动切镜像）。"
echo "2. 看到「🎤 ASR」后，在 系统设置 → 隐私与安全性 中开启两项权限："
echo "   - 「辅助功能」勾选 macosAsr（将文字写入光标处）"
echo "   - 「输入监控」勾选 macosAsr（全局快捷键 ⌥Z）"
echo "   授权后点菜单栏 🎤 ASR → Quit (⌘Q) 再重新打开一次。"
echo "3. 按 ⌥Z 开始说话，菜单栏可切换「Output Language → English」体验中文说、英文出。"
echo "------------------------------------------------------------"
