#!/usr/bin/env bash
# Start Ollama and LLM Scanner (user services) and open the app in the default browser, on the port saved on the
# Settings page (7861 unless changed there).
PORT="$(sed -n 's/^ *"port": *\([0-9][0-9]*\).*/\1/p' "$HOME/llm-scanner/data/settings.json" 2>/dev/null | head -n 1)"
PORT="${PORT:-7861}"
systemctl --user start ollama llm-scanner
for _ in $(seq 1 120); do
  curl -s -o /dev/null "http://127.0.0.1:$PORT" && break
  sleep 0.5
done
xdg-open "http://127.0.0.1:$PORT"
