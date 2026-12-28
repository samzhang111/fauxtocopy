#!/usr/bin/env bash
# Manage a private, loopback-only Ollama for fauxtocopy. No root needed.
#   scripts/local-llm.sh install | start | stop | status | pull [model]
set -euo pipefail

# Keep binaries and model weights on local disk (home may be a slow network mount).
if [ -z "${FAUXTOCOPY_LLM_HOME:-}" ]; then
  if [ -d /local/data ] && [ -w /local/data ]; then
    FAUXTOCOPY_LLM_HOME="/local/data/$USER/fauxtocopy"
  else
    FAUXTOCOPY_LLM_HOME="${XDG_DATA_HOME:-$HOME/.local/share}/fauxtocopy"
  fi
fi
MODEL="${FAUXTOCOPY_MODEL:-gemma4:31b-it-qat}"
PORT="${FAUXTOCOPY_PORT:-11434}"
BIN="$FAUXTOCOPY_LLM_HOME/ollama/bin/ollama"
PIDFILE="$FAUXTOCOPY_LLM_HOME/ollama.pid"

export OLLAMA_HOST="127.0.0.1:$PORT"            # loopback only: nothing off-box can reach it
export OLLAMA_MODELS="$FAUXTOCOPY_LLM_HOME/models"
export OLLAMA_NO_CLOUD=1                         # never route prompts to hosted models
export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-30m}"
export OLLAMA_CONTEXT_LENGTH="${OLLAMA_CONTEXT_LENGTH:-16384}"

running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

case "${1:-status}" in
  install)
    mkdir -p "$FAUXTOCOPY_LLM_HOME/ollama" "$OLLAMA_MODELS"
    chmod 700 "$FAUXTOCOPY_LLM_HOME"
    url="https://github.com/ollama/ollama/releases/latest/download/ollama-linux-amd64.tar.zst"
    echo "downloading $url"
    curl -fL "$url" | tar --zstd -x -C "$FAUXTOCOPY_LLM_HOME/ollama"
    "$BIN" --version
    ;;
  start)
    if running; then echo "already running (pid $(cat "$PIDFILE"))"; exit 0; fi
    [ -x "$BIN" ] || { echo "ollama not installed: run '$0 install'"; exit 1; }
    nohup "$BIN" serve >"$FAUXTOCOPY_LLM_HOME/ollama.log" 2>&1 &
    echo $! >"$PIDFILE"
    for _ in $(seq 30); do
      curl -fs "http://$OLLAMA_HOST/api/version" >/dev/null && { echo "ollama up on $OLLAMA_HOST"; exit 0; }
      sleep 1
    done
    echo "ollama did not come up; see $FAUXTOCOPY_LLM_HOME/ollama.log"; exit 1
    ;;
  stop)
    if running; then kill "$(cat "$PIDFILE")"; rm -f "$PIDFILE"; echo stopped; else echo "not running"; fi
    ;;
  pull)
    "$BIN" pull "${2:-$MODEL}"
    ;;
  status)
    if running; then echo "running (pid $(cat "$PIDFILE")) on $OLLAMA_HOST"; "$BIN" list; else echo "not running"; fi
    echo "home: $FAUXTOCOPY_LLM_HOME"
    ;;
  *) echo "usage: $0 install|start|stop|status|pull [model]"; exit 2 ;;
esac
