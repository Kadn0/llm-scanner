#!/usr/bin/env bash
# Full LLM Scanner test suite on a pushed ref, in a throwaway clone. Never touches an install or port 7861.
#   Linux:            bash run_tests.sh <branch, tag or commit>
#   Windows (WSL):    wsl.exe -d Ubuntu-24.04 -- bash -s -- <ref> < run_tests.sh
# The last line is the verdict. Exit 0 only if everything passed and nothing was skipped for a missing tool (garak,
# Playwright). Other skips are listed: read them. Where Chromium is preinstalled, set PLAYWRIGHT_VERSION to match it.
set -euo pipefail
ref="${1:?usage: run_tests.sh <branch, tag or commit>}"
work="$HOME/.cache/llm-scanner-release"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$work"
[ -d "$work/repo/.git" ] || git clone -q https://github.com/Kadn0/llm-scanner.git "$work/repo" </dev/null
cd "$work/repo"
git fetch -q --prune --tags origin </dev/null
commit="$(git rev-parse --verify -q "origin/$ref^{commit}" || git rev-parse --verify "$ref^{commit}")"
git checkout -q --force --detach "$commit"
echo "Testing $ref = $(git log -1 --format='%h %s') (VERSION $(cat VERSION))"

if ! cmp -s requirements.txt "$work/installed.txt"; then
  echo "Installing the pinned packages (slow the first time)"
  uv venv -q --clear --python 3.12 .venv </dev/null
  uv pip install -q --python .venv/bin/python --no-deps -r requirements.txt </dev/null
  uv pip install -q --python .venv/bin/python "playwright${PLAYWRIGHT_VERSION:+==$PLAYWRIGHT_VERSION}" </dev/null
  cp requirements.txt "$work/installed.txt"
fi
launch='from playwright.sync_api import sync_playwright as s
with s() as p: p.chromium.launch().close()'
if ! .venv/bin/python -c "$launch" </dev/null >"$work/playwright.log" 2>&1; then
  .venv/bin/python -m playwright install chromium </dev/null >"$work/playwright.log" 2>&1 || true
  if ! .venv/bin/python -c "$launch" </dev/null >>"$work/playwright.log" 2>&1; then
    grep -m1 -E "shared librar|Error:" "$work/playwright.log" | cut -c1-300 || true
    echo "Chromium does not start, so the visual tests would fail. Install what it needs, then run this again:"
    echo "  sudo apt-get install -y libatomic1 && sudo $PWD/.venv/bin/python -m playwright install-deps chromium"
    [ "${SKIP_VISUAL:-}" = 1 ] || { echo "VERDICT: not ready (or set SKIP_VISUAL=1 to run the rest)"; exit 1; }
  fi
fi

cd tests
log="$work/test.log"
status=0
timeout 2400 ../.venv/bin/python -m unittest discover -v -s . </dev/null >"$log" 2>&1 || status=$?
grep -E "^(FAIL|ERROR): " "$log" | sort -u | head -40 || true
grep -E "\.\.\. skipped|^skipped" "$log" | cut -c1-250 | sort -u | head -20 || true
grep -E "^(Ran |OK|FAILED)" "$log" || echo "The suite did not finish (exit $status)"
echo "Log: $log"
if [ "$status" -ne 0 ] || grep -qE "skipped .*(Playwright|not installed|not available)" "$log"; then
  echo "VERDICT: not ready"
  exit 1
fi
echo "VERDICT: passed (read any skips above)"
