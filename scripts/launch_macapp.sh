#!/usr/bin/env bash
# 启动 macosAsrApp（先结束旧实例，设置 MACOSASR_ROOT）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$ROOT/MacApp/build/macosAsrApp.app"
APP_BIN="$APP/Contents/MacOS/macosAsrApp"

if [[ ! -x "$APP_BIN" ]]; then
  echo "未找到可执行文件 $APP_BIN，先运行: ./scripts/build_macapp.sh" >&2
  exit 1
fi

OLD_PIDS="$(pgrep -x macosAsrApp 2>/dev/null || true)"
if [[ -n "$OLD_PIDS" ]]; then
  while IFS= read -r pid; do
    [[ -n "$pid" ]] && kill -TERM "$pid" 2>/dev/null || true
  done <<< "$OLD_PIDS"

  # DaemonManager.shutdown() + AppLogger.flush() may take up to ~4.5s; wait up to 6s for exact old PIDs.
  STILL_ALIVE=0
  for _ in $(seq 1 60); do
    STILL_ALIVE=0
    while IFS= read -r pid; do
      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        STILL_ALIVE=1
        break
      fi
    done <<< "$OLD_PIDS"
    if [[ "$STILL_ALIVE" -eq 0 ]]; then
      break
    fi
    sleep 0.1
  done

  if [[ "$STILL_ALIVE" -ne 0 ]]; then
    echo "旧 macosAsrApp 实例在 6 秒内仍未退出（PID: $(echo "$OLD_PIDS" | tr '\n' ' ')），已中止启动且未清理活跃 socket。" >&2
    exit 1
  fi
fi

# Unix socket 的创建、失效替换与退场清理由 asr_daemon 在实例文件锁（macosasr.sock.lock）内统一管理，
# 启动脚本不再跨进程手动删除 socket，避免探活与替换之间的并发误删窗口。

OPEN_ENV_ARGS=(--env "MACOSASR_ROOT=$ROOT")
if [[ -n "${MACOSASR_CONTEXT:-}" ]]; then
  OPEN_ENV_ARGS+=(--env "MACOSASR_CONTEXT=$MACOSASR_CONTEXT")
fi
if [[ "${MACOSASR_PREVIOUS_FINAL_CONTEXT+x}" == "x" ]]; then
  OPEN_ENV_ARGS+=(--env "MACOSASR_PREVIOUS_FINAL_CONTEXT=$MACOSASR_PREVIOUS_FINAL_CONTEXT")
fi
if [[ "${MACOSASR_PREVIOUS_FINAL_CONTEXT_CHARS+x}" == "x" ]]; then
  OPEN_ENV_ARGS+=(--env "MACOSASR_PREVIOUS_FINAL_CONTEXT_CHARS=$MACOSASR_PREVIOUS_FINAL_CONTEXT_CHARS")
fi
if [[ "${MACOSASR_FINAL_AUDIO_TRIM+x}" == "x" ]]; then
  OPEN_ENV_ARGS+=(--env "MACOSASR_FINAL_AUDIO_TRIM=$MACOSASR_FINAL_AUDIO_TRIM")
fi
if [[ "${MACOSASR_FINAL_TRAILING_SILENCE_KEEP+x}" == "x" ]]; then
  OPEN_ENV_ARGS+=(--env "MACOSASR_FINAL_TRAILING_SILENCE_KEEP=$MACOSASR_FINAL_TRAILING_SILENCE_KEEP")
fi
if [[ "${MACOSASR_VAD_SOFT_MAX_UTTERANCE+x}" == "x" ]]; then
  OPEN_ENV_ARGS+=(--env "MACOSASR_VAD_SOFT_MAX_UTTERANCE=$MACOSASR_VAD_SOFT_MAX_UTTERANCE")
fi
if [[ "${MACOSASR_VAD_SOFT_BREAK_SILENCE+x}" == "x" ]]; then
  OPEN_ENV_ARGS+=(--env "MACOSASR_VAD_SOFT_BREAK_SILENCE=$MACOSASR_VAD_SOFT_BREAK_SILENCE")
fi
if [[ "${MACOSASR_PARTIAL_MAX_AUDIO+x}" == "x" ]]; then
  OPEN_ENV_ARGS+=(--env "MACOSASR_PARTIAL_MAX_AUDIO=$MACOSASR_PARTIAL_MAX_AUDIO")
fi
if [[ "${MACOSASR_PARTIAL_ROLL_MIN+x}" == "x" ]]; then
  OPEN_ENV_ARGS+=(--env "MACOSASR_PARTIAL_ROLL_MIN=$MACOSASR_PARTIAL_ROLL_MIN")
fi
if [[ "${MACOSASR_PARTIAL_ROLL_SILENCE+x}" == "x" ]]; then
  OPEN_ENV_ARGS+=(--env "MACOSASR_PARTIAL_ROLL_SILENCE=$MACOSASR_PARTIAL_ROLL_SILENCE")
fi
open "${OPEN_ENV_ARGS[@]}" "$APP"
STARTED=0
for _ in $(seq 1 20); do
  if pgrep -x macosAsrApp >/dev/null 2>&1; then
    STARTED=1
    break
  fi
  sleep 0.1
done
if [[ "$STARTED" -ne 1 ]]; then
  echo "启动失败：macosAsrApp 进程未在预期时间内拉起，请检查 $ROOT/log/macapp.log" >&2
  exit 1
fi
echo "已启动 macosAsrApp"
echo "首次冷启动约 30s（⏳ → 🎤）；若一直 ⏳ 请看 log/daemon.log"
echo "退出：菜单栏 🎤 ASR → Quit（⌘Q），会同时关闭 asr_daemon"
echo "请看菜单栏右侧是否出现 「🎤 ASR」"
echo "若仍看不到：系统设置 → 控制中心 → 菜单栏自动显示 → 关闭「自动隐藏」或缩短其他图标"
echo "日志: tail -f $ROOT/log/macapp.log"
