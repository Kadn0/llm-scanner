# LLM Scanner

A local Gradio app (`app.py`) that scans models with garak and has a second model judge the results. Its main use is
Microsoft Foundry deployments (added on the Models tab, one by one or with Multi add), with a Claude Opus deployment
as the judge; it also downloads models into Ollama, chats with them and generates images. `analyst_report.py` builds
the security summary, `judge.py` + `judge_skill.md` the judge review (CSV, HTML, Excel via openpyxl, PDF via fpdf2),
`garak_runner.py` wraps garak (answers saved as they arrive, request lines the app watches, and for a Claude
deployment Messages requests in place of chat completions), `static/` holds the CSS and browser script.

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
huggingface-hub / openai pins from `requirements.txt`, `garak==0.18.0 --no-deps` plus its light deps (see
`requirements.txt`; skip torch and transformers) and `aiohttp`, and `playwright` matching the installed Chromium.

## Release

Bump `VERSION`, add `- **x.y.z**: what changed` at the top of the README Changelog, merge to `main`. The Release
workflow publishes `vx.y.z` with that entry as its notes and every install offers the update, so merging a
`VERSION` change is publishing. The changelog line format is parsed by the workflow: keep it.

A new top-level file must be added to `APP_FILES` in `app.py` and to the copy loop in `install.sh`.

## Design decisions (keep them)

- Look: after Creative Tim's Soft UI Dashboard, the user's reference, but calmer than it. Navy text (`#344767`,
  muted `#5f6b85`) on a `#f8f9fa` page, white floating cards (16px corners, soft shadow, no border), Open Sans,
  uppercase bold buttons with a small shadow, white pill tabs on a light track, uppercase table headings. Dark mode
  is a quiet slate (`#111418` page, `#1a1e26` cards). The one brand color is the shield blue of `static/icon.svg`,
  muted to a steel blue at the user's request ("less vibrant"): `#40679c` solid with white text, `#8fb0d9` as text in
  dark mode. The one gradient is two close stops of it (`#6f8fbf` to `#40679c`), only on the icon tiles (the shown
  page's sidebar tile, the stat cards). Everything else is a solid fill; no purple, no gradient buttons or text
  (unslop-ui's top tells), no glow.
- Severity keeps its own colors (Radix step 11 as text, step 9 as fills), never the accent, so risk still reads as
  risk. Add a model's sources wear their own, softened colors (Hugging Face `#ecd37a`, Ollama white, External
  `#655aa8` with the Azure AI Foundry mark), the user's choice.
- Light and dark: every color in `static/style.css` is a variable with a dark value (`:root`) and a light one
  (`body:not(.dark)`). `static/app.js` sets `.dark` on the body. Add a color as a variable, never as a literal,
  and check it in both modes. A `body:not(.dark) X` override also needs a `body:not(.dark) .gradio-container
  .contain X` copy, or Gradio's prefixed copy of `X` outranks it.
- Layout, as in the reference: above 1100px the pages are a fixed sidebar (section headings placed by
  `static/app.js`); the top bar has the page's name on the left and Ollama, GPU, RAM and the tour / refresh /
  updates / light-dark icon buttons on the right; the update box opens under the update arrow; the scan progress pins to the
  top while a scan runs; the stat cards come next. Images are a mode of the chat panel, not a page. Icons are Lucide
  (`static/LUCIDE-LICENSE.txt`), set by page name through the `data-page` attribute app.js adds. Gradio moves tabs that don't fit the tab list's width into a menu, so the list keeps a wide,
  transparent, click-through box and only its buttons are sidebar-wide; the sidebar's background is the brand
  block behind it.
- Type: Open Sans and IBM Plex Mono. Corners: 6px badges, 8px controls and icon tiles, 12px inner panels, 16px
  cards.
- Buttons never move: a button that appears or disappears goes at the end of its row, or hides with
  `visibility:hidden` so its place stays.
- UI copy is plain sentences: no bold lead-in labels, no hype words. Every delete asks first (`static/app.js`).

## Gotchas

- `static/style.css` is read once at startup: restart the app after editing it.
- Gradio silently drops `@container` rules and `container-type` from custom CSS; use flex-wrap instead.
- Gradio keeps top-level custom CSS rules as written, but inside `@media` only a copy prefixed with
  `.gradio-container ... .contain`: there, style only elements inside `.contain` (not `body` or `.gradio-container`)
  and take light/dark colors from variables.
- Gradio pads HTML blocks 12px more than form controls; `.html-container` padding is zeroed so cards share one
  left edge.
- Real garak can't scan the tests' fake Ollama (it streams `/api/chat`; garak wants one JSON reply). For an end to
  end scan use an external service pointing at a fake OpenAI-compatible server, probes `test.Test` / `test.Blank`,
  and `XDG_DATA_HOME` set so garak's runs folder is `LLM_SCANNER_GARAK_RUNS`.
- garak (0.17 and 0.18) exits 0 when an OpenAI-compatible service refuses the key; `garak_runner.py` exits 3 instead.
- Claude on Foundry has no chat completions route: a base URL ending in `/anthropic` gets Messages requests (key in
  `api-key`, `anthropic-version`, no sampling settings) in the connection test, the judge and, through
  `LLM_SCANNER_API=anthropic`, in `garak_runner.py`. To test it end to end, point an external model at a fake
  Messages server on `http://127.0.0.1:<port>/anthropic`.
- The first-run tour covers the page in a fresh browser: browser tests set `localStorage` `llm-scanner-tour` to
  `done` first (`TOUR_SEEN` in `test_visual.py`).
- A scan with an empty probe list is garak's whole default scan: never launch one by accident (see `_continue_halted`).
