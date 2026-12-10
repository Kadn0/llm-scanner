# LLM Scanner

A local Gradio app (`app.py`) that scans models with garak and has a second model judge the results. Its main use is
Microsoft Foundry deployments (added on the Models tab, one by one or with Multi add), with a Claude Opus deployment
as the judge; it also downloads models into Ollama, chats with them and generates images. `analyst_report.py` builds
the security summary, `judge.py` + `judge_skill.md` the judge review (CSV, HTML, Excel via openpyxl, PDF via fpdf2),
`garak_runner.py` wraps garak (answers saved as they arrive, request lines the app watches, and for a Claude
deployment Messages requests in place of chat completions), `static/` holds the CSS and browser script,
`example/` the example report (a judged scan of sample data, put in the Reports list once).

## Run the tests

```bash
.venv/bin/python -m unittest discover -s tests            # everything, ~3 min
cd tests && ../.venv/bin/python -m unittest test_visual    # visual audit only (needs Playwright + Chromium)
```

Run test modules from `tests/` (`python -m unittest test_app.ProbeByProbe`); from the app folder `tests.test_x`
fails to import. Nothing touches real data or the network: tests point every path at a temp folder and fake Ollama
and Hugging Face. `test_visual.py` audits every tab at four window sizes in dark and light mode for clipped,
covered, off-window or low-contrast text and buttons; `LLM_SCANNER_SHOTS=dir` saves screenshots.

To try a change by hand or hunt it, `tests/sandbox.py` serves a throwaway copy on port 7871 (sample data, fake
Ollama, own home folder, internet sent to a closed port) and deletes it on Ctrl+C. Stillhunter (enabled in
`.claude/settings.json`, configured in `.stillhunter/config.json`) hunts that copy: start the sandbox, then
`/stillhunter:hunt`. Never point it at port 7861 or a real install: its probes press Factory reset and Uninstall.

Without the installer's `.venv`: make a venv with the gradio / psutil / requests / pypdf / python-docx /
huggingface-hub / openai pins from `requirements.txt`, `garak==0.18.0 --no-deps` plus its light deps (see
`requirements.txt`; skip torch and transformers) and `aiohttp`, and `playwright` matching the installed Chromium.

## Release

Bump `VERSION`, add `- **x.y.z**: what changed` at the top of the README Changelog, merge to `main`. The Release
workflow publishes `vx.y.z` with that entry as its notes and every install offers the update, so merging a
`VERSION` change is publishing. The changelog line format is parsed by the workflow: keep it.

A security release starts its entry with "Security update" (`- **x.y.z**: Security update: ...`): installs from
1.2.9 on install it without a click (`_update_watch`, checking every `UPDATE_EVERY`, waiting while `_busy_for_update`
names something running; previews are left alone). Only mark a real security fix: it restarts every install. 1.2.8
and older only offer updates, so they need the Update button or the install command once.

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
  `#655aa8` with the Azure AI Foundry mark), the user's choice. The source switch is styled by each radio's value
  (`--src-fill`, the glider's color), never by position, and lists Foundry, Hugging Face, Ollama in that order.
- Light and dark: every color in `static/style.css` is a variable with a dark value (`:root`) and a light one
  (`body:not(.dark)`). `static/app.js` sets `.dark` on the body. Add a color as a variable, never as a literal,
  and check it in both modes. A `body:not(.dark) X` override also needs a `body:not(.dark) .gradio-container
  .contain X` copy, or Gradio's prefixed copy of `X` outranks it.
- Layout, as in the reference: above 1100px the pages are a fixed sidebar (section headings placed by
  `static/app.js`); the top bar has the page's name on the left and Ollama, GPU, RAM and the tour / refresh /
  updates / light-dark icon buttons on the right (bare icons: no box or fill on hover), each named in a bubble on
  hover and moving on hover (tour wiggles yellow, refresh spins red, the update arrow bounces and is green only while an update waits, the theme button
  shows the current mode as a moon or sun that slide past each other; reduced motion turns movement off); the
  update box opens under the arrow, and on page open slides in from the right, stays three seconds and slides out
  to the right; the
  scan's and the judge's progress pin to the top while they run (one holder, `top_progress_html`, stacked when
  both run); the stat cards come next (each opens its page: Newest scan the Scan page, Judge model the judge's
  settings on Reports). Ollama's Stop and Restart ask first. Pages: Models (robot icon; the Models
  stat card has the brain), Probes, Scan, Reports, Red team tools, Settings. There is no home page. Images are a mode of the chat panel, not a page. Icons are Lucide
  (`static/LUCIDE-LICENSE.txt`), set by page name through the `data-page` attribute app.js adds. Gradio moves tabs that don't fit the tab list's width into a menu, so the list keeps a wide,
  transparent, click-through box and only its buttons are sidebar-wide; the sidebar's background is the brand
  block behind it.
- Type: Open Sans and IBM Plex Mono. Corners: 6px badges and chips, 8px controls and icon tiles, 12px inner panels,
  16px cards; only thin bars round to half their height. Text fields without a label box get a 1px `--input-line`
  outline, so they read as fields on a white card.
- Motion only shows a change of state: pages fade (no slide), the top bar's icon hovers loop on one 1.2s rhythm,
  and all of it sits behind reduced motion.
- Catch specific exceptions. The few catch-alls left (a download worker, best-effort browser opening, desktop
  setup, plugin imports in probe_sizes.py) carry `unslop-ignore` with the reason.
- Buttons never move: a button that appears or disappears goes at the end of its row, or hides with
  `visibility:hidden` so its place stays.
- UI copy is plain sentences: no bold lead-in labels, no hype words. Every delete asks first (`static/app.js`), as do
  the port change and uninstall; factory reset is a five-second hold and then Yes / No.
- Every choice on the page is remembered: `save_pref` / `pref` keep them under `prefs` in `data/settings.json`
  (updates keep `data/`), `load_prefs` puts them back on page load. Write settings through `update_settings` or
  `save_pref` (one lock), never a bare read-modify-write. New installs start on Baseline assessment, which is the
  user's 38-probe "Assessment" list; the other presets are Quick check, Full scan, OWASP Top 10 and the NIST ones
  only, and a user's own groups are never touched. One exception, the user's choice: Add a model's source is not
  saved and opens on Foundry on every page load and whenever the Models page is shown again.
- Foundry models work everywhere a model does: scan, judge (typed-in details or a saved model) and chat
  (`remote_chat_stream`, streamed, no max_tokens). Multi add takes each name's route on its own (Claude at
  `/anthropic`, the rest at `/openai/v1`) and reports a reason per name. Test and add reads the service's model lists
  (`discover_models`: `/models` OpenAI-style, `/v1/models` Anthropic) with or without a Model, adds what answers
  and offers a long list in Multi add; on Foundry the catalog and Claude's default names are only guesses.
- Download all results left the page in 1.2.8 (the reports folder holds every file; `results_zip` stays for tests and
  callers); `show_report` still writes the CSV and text copies. A probe-by-probe run adds a CSV per probe, and its
  results table download is a zip of them (`probe_csvs_zip`). Open folder and the gavel (the judge's settings) are
  icons on the Reports card. Open folder opens `data/reports`, `<model>/<kind>/<probe>/` plus the run's own files
  beside the probe folders as "Whole report ..." (`organized_report_paths`), hard links to garak's runs folder
  (`sync_reports_folder`; the real files never move, since garak and the app expect one flat folder), and only what
  its `.links.json` lists is ever removed. The list's top row is Select all
  (app.js, driving the hidden `rep_all`). A run is named "model · scan type · date" (`_run_label`; status cards
  name a report through `_report_title`, never as `run:<id>`), and the words "probe by probe" are gone from the UI.
  Each run's row has an arrow (app.js `placeArrows`, `.rl-arrow`) that opens or folds its probes, folded by default;
  an open run lists its probes under its row, from the
  hidden `rep_batch` block's data (`batch_overview`); a probe's row sends the report name through `rep_view_label`.
- Lists follow ServiceNow, the user's reference. The Models list's headings sort (natural order, reversed, off) by the
  hidden `.mt-meta` data of each row, through CSS `order` (never by moving rows Gradio owns); Filter picks sources and
  a size band, shown as removable conditions above the list; ticked rows go in one Delete selected (`delete_models`),
  hidden (`none-ticked`, visibility only) until a row is ticked.
  The Probes list names probes in words (`probe_title`: rules, and `PROBE_TITLES` where they read wrong; a test keeps
  every name unique) under a heading per garak module (`MODULE_TITLES`: a new module needs one, a test says so).
  app.js puts each heading inside its category's first row, and a click on it folds the category instead of ticking.
  garak's own names stay in the hover text, reports and saved groups. The Names switch beside the count (`probe_names`,
  saved as a pref) shows garak's names instead, in the list, its headings, the category menu, the selection and the
  Scan page's and Groups' probe overviews; handlers take it as their last input. Both lists remember their state in the browser.
- The Scan and chat model menus show each model's source as an icon and filter by it. The browser tells sources apart
  by name (`hf.co/` is Hugging Face, a colon Ollama, anything else Foundry), so an added model's name never has a colon.
- Scans of an external service send up to `SCAN_PARALLEL` requests at once (`LLM_SCANNER_PARALLEL`): garak_runner.py
  replaces garak's `_execute_all` with threads (garak's own `--parallel_attempts` uses processes, which would copy the
  saved answers and the key check), keeps garak's loop for probes it marks not parallelisable, writes the report in
  attempt order, and paces requests with a gate like `JudgeGate`. The OpenAI client's own retries are off then, so
  every 429 reaches the gate; garak's backoff still retries it.
- Model(s) on the Scan page is one multiselect, numbered in pick order (app.js `markRunOrder`); several picks are a
  series: every model's run is its own batch, chained by `then` and `series` in the batch file; `_batch_finished`
  starts the next model's run (once, `followed`) and, whenever a judge is set, hands the finished run to `queue_judge`
  (no checkbox: every report is judged). Stop ends the series. The judge takes queued reports one at a time
  (`_judge_then_next`); an auto run fills the top bar's last 20% (`SCAN_SHARE`) and shows Finished for
  `FINISHED_SHOWN` seconds. Only the first pick is remembered: a forgotten list would start paid scans of several
  Foundry models. The Reports list's In progress section and badges come from `report_states` (hidden `rep_states`).
- The judge settles what it can: `_second_look` asks each unclear answer again alone (`judge.SECOND_LOOK`, kept with
  `second`, so once). What stays unclear or unjudged is the Needs review list (`review_html`); a person's decision
  goes to `<prefix>.reviewed.json` (`decide_review`, through the hidden `review_pick` / `review_btn`) and overrides the
  judge's answer in every review file (`_with_decisions`, rewritten from the saved answers without a judge call). The
  security summary reads `<prefix>.judged-summary.csv` (`analyst_report.read_judged`) and is rebuilt when it changes.
- The judge never gives up on a busy or rate-limited service: `JudgeGate` holds every worker for Retry-After or a
  used-up window's reset (`rate_limit_wait`), drops one worker per 429 and adds one back after `JUDGE_RAMP` answers.
  Only Stop, a refused key or a missing model end a run.
- Previews: Settings > Developer preview (a small closed accordion at the bottom, the maintainer's tool) installs the newest open pull request whose branch is in `UPDATE_REPO` itself (never
  a fork's), at its exact commit, through `_update_app(preview=...)`. `data/preview.json` marks a preview (install.sh
  writes it from a checkout of a branch other than main); while it is there the update box offers the newest release
  whatever its number, and installing a release removes it.
- The fresh-install tour asks for the Hugging Face token (Do later skips; the step is left out when a token is
  set, `tour_flag` `data-hf`).
- Nothing downloads on its own: promptfoo and PyRIT install from their Install buttons, in their newest release.
  garak is never taken back to an older version (`keep_newer_garak` on app updates, an upgrade after the pinned set
  in install.sh).

## Gotchas

- `static/app.js` is one function of independent parts: every top-level setup function is wrapped in `safely(name, fn)`
  (a test fails on a bare `const X = () => {`), pages are named (`data-page`, which the sidebar icons need) before
  anything else runs, and localStorage is reached only through `store`, since a browser that refuses site storage
  throws on every access. One failing part logs "LLM Scanner: <name> failed" in the console and the rest still run;
  a sidebar tab without `data-page` hides its icon rather than showing a plain box.
- The page must never scroll sideways: `.gradio-container` clips with `overflow:hidden` (not `clip`, which would
  change the sticky bars), and a browser can still scroll it to show a focused or widened element, with no scrollbar
  to undo it (Firefox did, when the Reports list folded). app.js `unshift` and a capture `scroll` listener put any
  box around `.main-tabs` back at `scrollLeft` 0; buttons that change the layout skip focus on mousedown.

- `static/style.css` is read once at startup: restart the app after editing it.
- Gradio silently drops `@container` rules and `container-type` from custom CSS; use flex-wrap instead.
- A CheckboxGroup's `.wrap` is `flex-wrap:wrap`: laid out as a column with a max height it needs `flex-wrap:nowrap`,
  or the rows past that height move into columns off the right edge.
- Gradio keeps top-level custom CSS rules as written, but inside `@media` only a copy prefixed with
  `.gradio-container ... .contain`: there, style only elements inside `.contain` (not `body` or `.gradio-container`)
  and take light/dark colors from variables. Write the rule bare (`.split-row`): Gradio adds the prefix, and a
  rule written with it gets it twice and matches nothing.
- Gradio pads HTML blocks 12px more than form controls; `.html-container` padding is zeroed so cards share one
  left edge.
- Real garak can't scan the tests' fake Ollama (it streams `/api/chat`; garak wants one JSON reply). For an end to
  end scan use an external service pointing at a fake OpenAI-compatible server, probes `test.Test` / `test.Blank`,
  and `XDG_DATA_HOME` set so garak's runs folder is `LLM_SCANNER_GARAK_RUNS`.
- garak (0.17 and 0.18) exits 0 when an OpenAI-compatible service refuses the key; `garak_runner.py` exits 3 instead.
- Claude on Foundry has no chat completions route: a base URL ending in `/anthropic` gets Messages requests (key in
  `x-api-key`, `anthropic-version`, no sampling settings) in the connection test, chat, the judge and, through
  `LLM_SCANNER_API=anthropic`, in `garak_runner.py`. Not `api-key`: Foundry's docs say both work, but a real
  resource answers 401 to `api-key` on `/anthropic` (and 200 to `x-api-key`), while `/openai/v1` takes `api-key`.
  To test it end to end, point an external model at a fake Messages server on `http://127.0.0.1:<port>/anthropic`
  that accepts only `x-api-key`.
- The tour is for fresh installs only: `decide_tour` records `"tour": "due"` or `"done"` in settings.json at the
  first start (anything from an earlier install means done). Browser tests set `localStorage` `llm-scanner-tour`
  to `done` first (`TOUR_SEEN` in `test_visual.py`); `seed_data` marks the tests' install as fresh.
- The port comes from `LLM_SCANNER_PORT`, else `"port"` in settings.json (read by llm-scanner.sh and install.sh
  too), else 7861.
- garak 0.18 turned many classic probes off in favor of `*Intent` versions; preset groups keep probes they name
  even when garak turns them off (`_probes_for`), and module names pick the active ones.
- A scan with an empty probe list is garak's whole default scan: never launch one by accident (see `_continue_halted`).
- `launch(run_history=False)`: otherwise Gradio writes every event's inputs and outputs (API keys included) to the
  browser's localStorage, and the writes make switches stutter.
- Panels that switch (chat / image, Add a model's kind and source) are always in the page and shown by CSS `:has()`
  on the checked radio's value (`static/style.css`), with no server round trip; keep the values there in step
  with the Radio choices (`SRC_EXTERNAL` is "Foundry"). A Radio with no event listener needs `interactive=True`.
- Gradio patches an HTML block in place: JS that waits for a new answer compares a stamp (`data-at`), not the
  element (the tour's token save, a refused factory reset).
- Chrome drops `background:` shorthand with `var()` when a `background-clip` longhand follows: use
  `background-image`. The factory reset bar moves only by transform (the compositor), timed by one setTimeout.
- The port change and the reset restart LLM Scanner through its service; `runs_as_service` checks there is one
  first, so a copy started by hand isn't sent to an empty address.
