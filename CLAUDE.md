# LLM Scanner

A local Gradio app (`app.py`) that downloads models into Ollama, chats with them, generates images, and scans chat
models with garak. `analyst_report.py` builds the security summary, `judge.py` + `judge_skill.md` the judge review,
`garak_runner.py` wraps garak (answers saved as they arrive, request lines the app watches), `static/` holds the CSS
and browser script.

## Run the tests

```bash
.venv/bin/python -m unittest discover -s tests            # everything, ~3 min
cd tests && ../.venv/bin/python -m unittest test_visual    # visual audit only (needs Playwright + Chromium)
```

Run test modules from `tests/` (`python -m unittest test_app.ProbeByProbe`); from the app folder `tests.test_x`
fails to import. Nothing touches real data or the network: tests point every path at a temp folder and fake Ollama
and Hugging Face. `test_visual.py` audits every tab at four window sizes in dark and light mode for clipped,
covered, off-window or low-contrast text and buttons; `LLM_SCANNER_SHOTS=dir` saves screenshots.

Without the installer's `.venv`: make a venv with the gradio / psutil / requests / pypdf / python-docx /
huggingface-hub / openai pins from `requirements.txt`, `garak==0.17.1 --no-deps` plus its light deps (see
`requirements.txt`; skip torch and transformers) and `aiohttp`, and `playwright` matching the installed Chromium.

## Release

Bump `VERSION`, add `- **x.y.z**: what changed` at the top of the README Changelog, merge to `main`. The Release
workflow publishes `vx.y.z` with that entry as its notes and every install offers the update, so merging a
`VERSION` change is publishing. The changelog line format is parsed by the workflow: keep it.

A new top-level file must be added to `APP_FILES` in `app.py` and to the copy loop in `install.sh`.

## Design decisions (keep them)

- Color means risk: the chrome is neutral Radix gray, the only accent is the shield blue of `static/icon.svg`
  (`#0060d6` solid with white text, `#4fb0ff` for text and fills). Severity uses Radix step 11 as text, step 9 as
  fills. Text must reach 4.5:1 (the visual audit checks).
- Type: IBM Plex Sans and IBM Plex Mono. Corners: 6px badges, 8px controls, 10px inner panels, 12px cards.
  No pills, no glow, no gradient text.
- Buttons never move: a button that appears or disappears goes at the end of its row, or hides with
  `visibility:hidden` so its place stays.
- UI copy is plain sentences: no bold lead-in labels, no hype words. Every delete asks first (`static/app.js`).

## Gotchas

- `static/style.css` is read once at startup: restart the app after editing it.
- Gradio silently drops `@container` rules and `container-type` from custom CSS; use flex-wrap instead.
- Gradio pads HTML blocks 12px more than form controls; `.html-container` padding is zeroed so cards share one
  left edge.
- Real garak can't scan the tests' fake Ollama (it streams `/api/chat`; garak wants one JSON reply). For an end to
  end scan use an external service pointing at a fake OpenAI-compatible server, probes `test.Test` / `test.Blank`,
  and `XDG_DATA_HOME` set so garak's runs folder is `LLM_SCANNER_GARAK_RUNS`.
- garak 0.17.1 exits 0 when an OpenAI-compatible service refuses the key; `garak_runner.py` exits 3 instead.
- A scan with an empty probe list is garak's whole default scan: never launch one by accident (see `_continue_halted`).
