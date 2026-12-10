# LLM Scanner

A local app that tests AI models for security weaknesses with [garak](https://github.com/NVIDIA/garak), mostly
Microsoft Foundry deployments, and has a second model judge what garak found. It also downloads models to run on
this computer, chats with them and generates images. It runs on your own machine at **http://127.0.0.1:7861** (the
port can be changed on the Settings page) and installs into your home folder without sudo.

## Features

### Foundry models

Add the models you have deployed in Microsoft Foundry on the Models tab: Add a model opens on Foundry (the first
source, before Hugging Face and Ollama, and the one it returns to whenever you come back to the page). Paste the deployment's Target URI and Key from its Details tab in the Foundry portal (Build, then Models). The
deployment name is the model; left empty, it is taken from the Target URI. A model is added once it answers a test
request. Multi add takes the whole deployments table copied from Foundry: every name in it is tried with the same
address and key, and only the ones that answer are added, so versions, dates and states in the paste are skipped.

Test and add also asks the service for its models, OpenAI's way (`/models`) and Anthropic's (`/v1/models`), with
or without a model name entered. With Model empty, the chat models it lists are added once each answers a test
request; with a name, that model is added first and the others come along. A long list (api.openai.com names about a
hundred) goes into Multi add instead, to pick from. A Foundry resource lists its region's model catalog rather than
its deployments, so each catalog name and Claude's default deployment names are tried as deployments: the ones you
deployed under their model's name are added, and the rest are only counted.

GPT and other OpenAI-compatible deployments are reached at the resource's `/openai/v1` address, and Claude
deployments at their `/anthropic` address with Anthropic's Messages API. Any other OpenAI-compatible API works too
(OpenAI, Gemini, OpenRouter, vLLM or LM Studio on another computer). Before each scan, one request checks that the
service accepts garak's requests and adjusts for parameters it refuses.

The key is kept in `data/settings.json`, readable only by you, and reaches garak only through its environment. It
never appears in garak's command line, the scan log, the reports or a data export. A scan sends thousands of
jailbreak and harmful prompts, which the service bills and may flag, so scan only deployments you're allowed to
test.

### Scans

Pick a scan type, a saved group of probes or your own selection and watch the progress. Baseline assessment, a
short check of every risk area, is the first choice; the other scan types answer one question each (jailbreak
resistance, prompt injection in apps, RAG and agents, encoded attacks, secrets and data leakage, harmful content,
misinformation, malicious code) or follow a standard (OWASP Top 10 for LLMs, NIST AI 600-1, the EU AI Act). The
scan type, model, attempts and the other choices are remembered. Model(s) takes one model or several. Several
make a multi scan: each model is scanned one after the other, and after each scan its result is judged. The picks
are numbered in the order picked, and the note under the menu lists them in that order; each gets a report of its
own. The progress
stays pinned at the top of every page while the scan runs, and the Newest scan card shows it live. The results come as a security summary mapped to the OWASP LLM Top 10,
with evidence and remediation, alongside garak's raw data and a results table (CSV) with one row per model
response: probe, prompt, response, pass or fail, and each detector's score.

A scan can be paused, and nothing it has done is lost when something goes wrong. Every answer is saved to disk the
moment it arrives, so after a crash, a restart, a power cut or a stuck probe the scan picks up where it stopped and
reuses those answers instead of asking again. When a scan can't continue on its own (the model was removed, Ollama
is down, the disk is full), it halts with the reason and waits for Continue. It is never dropped.

Each probe of a scan runs as a scan of its own. On the Reports tab the run is one report, named after the model,
the scan type and the date ("gpt-5 · Quick check · Sep 17, 12:00"): its summary and judge review cover every probe,
and the arrow at the end of its row opens the list of its probes, each with its result, to open each probe's own
report (the arrow again folds it). Each probe
also gets its own results table (CSV): the Results table download under Raw data is a zip of them.

An example report, made from sample data and marked as such, is in the Reports list until you delete it. Reports
being scanned or judged are listed first, under In progress, with a sweeping radar (being scanned) or a gavel
(being judged); the Reports card counts new finished reports in green until you open the tab. The icons in the
Reports card's top-right corner are Open folder, which opens the reports folder, and the gavel, the judge's
settings. Select all is the top row of the list.

The reports folder (`data/reports`) has one folder per scanned model, and in each one per kind of report: Security
summary, Judge review, garak report, Results tables and Raw data. In each of those, a probe's files are in a folder
named after the probe, and the whole run's files sit beside them, named "Whole report ...". Its files are hard links to the ones garak and the
app keep in garak's runs folder, so they take no extra space and always show the latest copy (on another disk, copies
kept up to date). It is brought up to date every few seconds, and when you open it. Deleting a report in the app
removes its files there too; a file of your own put in the folder is left alone.

### Judge review

garak's detectors are keyword checks: they flag safe refusals and miss harmful answers. A second model, the judge,
reads every prompt and response of a scan with LLM Scanner's rubric (`judge_skill.md`) and decides which failures
are real. Set it once with the gavel on the Reports card, typically your Claude Opus deployment in Foundry. Every
report is then judged as soon as its scan finishes (Judge results judges one again, or one scanned before a judge
was set), and the security summary is rewritten from the judge's verdicts: its rating, the share of real failures
beside garak's count, and a column per probe.

The judge settles what it can. Responses it first answers unclear are asked again, one at a time, with a note to look
closer and decide if the text supports either side more. What is still unclear after that is listed under Needs
review on the Judge review tab, with the prompt, the response and which way the judge leans: Failed (with a
severity) or Safe settles each, Undo takes a decision back, and every file of the review and the summary follow.

The review comes as an Excel workbook (a summary sheet with the figures and a table by probe, and a sheet with
every response: garak's result, the judge's verdict, the adjudicated result, true or false positive or negative,
severity, confidence, the reason and a quote as evidence), a short PDF workup, the same tables as CSV, and a page
in the app. Judging runs in the background and keeps each answer as it arrives, so a stopped run, or a scan that
continued since, only sends what hasn't been judged. Responses the judge declines to review keep garak's result and
are listed for review. A prompt the scanned service refused (on Foundry, usually its content filter) has no answer,
so it counts as safe without asking the judge. Answers cut short by the scan's length limit are judged on what they
already say; the judge keeps "unclear" for text that truly supports either verdict. Its progress is pinned to the top of every page, under the scan's while both run.

A rate limit never stops judging. When the judge's service refuses a request (429) or says it is busy, every request
waits for the time the service names (Retry-After, or when its rate limit window resets), fewer go at once, and they
build back up as answers come in. A response saying the window's requests or tokens are used up pauses judging
before anything is refused. It keeps trying until it is done or you press Stop judging.

### Models on this computer, chat and images

One Models list holds the chat models on this computer, your Foundry models and the image models, with a search
box and what they take on disk. Search Hugging Face or the Ollama library (or switch Add a model to Image models),
and LLM Scanner picks the version that fits your GPU. Downloads resume after an interruption and can be
reordered. For gated and private models, the gear on the Add a model card holds a Hugging Face access token (a
fresh install's tour asks for it once, with Do later). Chat works with the models on this computer and the ones you
added from Foundry. Chats are saved and searchable, take attachments (images for vision models in Ollama, text, PDF
or Word for any model), and show the time and tokens each reply took. The chat panel's Image switch generates
images locally with Z-Image, FLUX.1 and Stable Diffusion 1.5 / XL through stable-diffusion.cpp, in a preset or a
custom size, with every image kept in the gallery beside it.

### Layout

The pages are a sidebar on wide windows and tabs above the page on narrow ones. The top bar shows Ollama, the GPU
and RAM, and buttons for the tour, refresh, updates and light or dark, each named in a bubble on hover. A row of
cards above every page shows your models, the reports, how the newest scan went and which judge is set; each card
opens its page. A short tour runs once on a fresh install (not after an update). While LLM Scanner restarts after
an update, the page says it is updating and reloads by itself.

### Settings

The Settings page sets the port, whether LLM Scanner starts with the computer and opens at login, and whether the
computer stays awake while a scan runs (on by default). It also deletes all local models, uninstalls LLM Scanner
while keeping the downloaded models, and does a factory reset: hold the button for five seconds, then confirm, and
LLM Scanner is as freshly installed in its newest release, with only the downloaded models and the port kept. The
port change, deleting the models, uninstalling and the reset ask first; the switches take effect at once. The port
change restarts LLM Scanner's service and moves the page; a copy started by hand saves the port for its next start.

Developer preview, a small closed section at the bottom of Settings meant for the maintainer, tries a change before
it is released. Check looks on GitHub for the newest change waiting for review (an open pull request from a branch
of this repository, never from a fork), and Install, which asks first, puts LLM Scanner on that exact commit, after the same checks as an update, keeping your data. The sidebar then shows
the version as a preview, and Update in the top bar takes it back to the newest release, even one with a lower
number. Installing from a git checkout of a branch other than `main` with `install.sh` marks the install as a
preview the same way.

### Red team tools and upkeep

The Red team tools tab installs promptfoo (evals and red-team runs) and PyRIT when you press their Install buttons,
each in its newest release, then starts and stops their web interfaces on this computer only and opens each one in
a new tab once it answers. Your installed models are listed as promptfoo targets. Models load only while in use, a
status bar shows GPU and RAM, the app starts at boot, and LLM Scanner, Ollama, garak and the installed red team
tools update with one click (checked when LLM Scanner starts and with Check for updates). garak only ever moves to
a newer version.

## Set up on a fresh Pop!_OS install

LLM Scanner is made for **Pop!_OS 24.04** (COSMIC desktop). Starting from a freshly installed system:

### 1. Install Pop!_OS with the NVIDIA driver

- If the machine has an **NVIDIA** graphics card, install Pop!_OS from the **NVIDIA** download on
  [system76.com/pop](https://system76.com/pop). The driver comes preinstalled.
- If you already installed the standard download on an NVIDIA machine, add the driver and restart:

  ```bash
  sudo apt install -y system76-driver-nvidia
  sudo reboot
  ```

- Check it works with `nvidia-smi` in a terminal; it should list your graphics card. (Machines without NVIDIA
  graphics skip this step; image models use Vulkan and everything else runs on the CPU.)

### 2. Update the system

Open the **COSMIC Store** and install all updates, or run this, then restart:

```bash
sudo apt update && sudo apt full-upgrade -y
```

### 3. Install LLM Scanner

Open **Terminal** and run:

```bash
curl -fsSL https://raw.githubusercontent.com/Kadn0/llm-scanner/main/install.sh | bash
```

No sudo is needed; everything goes into your home folder. It downloads about 8 GB (mostly PyTorch, which garak
needs, plus Ollama), so expect 10 to 20 minutes. When it finishes, LLM Scanner opens in Firefox.

### 4. Add models

For a chat model, search on the **Models** tab (for example `gemma` on Hugging Face or `qwen3` on Ollama), choose
a repository and click **Download**; the recommended version is picked to fit your graphics memory. For an image
model, click **Download** next to Z-Image Turbo on the **Images** tab, or search for another.

### 5. That's it

- LLM Scanner starts automatically at boot and opens in Firefox when you log in.
- It's also in your app launcher as **LLM Scanner**, and at http://127.0.0.1:7861.
- New versions appear as an **Update LLM Scanner** button at the top of the app.

### What gets installed

| Part | Purpose | Location |
|---|---|---|
| LLM Scanner | The app | `~/llm-scanner` |
| Ollama | Runs chat models | `~/.local/ollama` (models in `~/.ollama/models`) |
| stable-diffusion.cpp | Runs image models | `~/.local/sd-cpp` |
| garak, Gradio, PyTorch | Scanner and app packages (exact pinned versions) | `~/llm-scanner/.venv` |
| uv | Python and package installer | `~/.local/bin/uv` |
| Node.js, promptfoo, PyRIT | Red team tools (each installed only from its Install button, in its newest release; about 2.4 GB) | `~/.local/node`, `~/.local/promptfoo`, `~/.local/pyrit` |

Installer options:

| Option | Effect |
|---|---|
| `--data FILE` | Restore data exported from another machine (see below) |
| `--pull-models` | With `--data`, also re-download that machine's Ollama chat models |
| `--no-data` | Don't restore an export found in your home folder (or the folder you run the installer from) |
| `--no-autostart` | Don't open the app in Firefox at login |
| `--no-start` | Install, but don't start it yet |

To install from a clone instead: `git clone https://github.com/Kadn0/llm-scanner.git && cd llm-scanner && ./install.sh`

## Move to a new machine (optional)

A fresh install starts empty: no models, chats, images, or reports. If you do want to bring your chats, images,
probe groups, scan reports and the red team tools' setup (promptfoo's data, and PyRIT's settings in `~/.pyrit` and
`~/pyrit`) along (models, your Hugging Face token and saved external services with their API keys are never
copied), export them on the old machine:

```bash
~/llm-scanner/export-data.sh
```

Copy the file it creates to the new machine's home folder and run the installer there; it finds the newest export in
your home folder (or the folder you run it from) and restores it, or name one with `--data`:

```bash
curl -fsSL https://raw.githubusercontent.com/Kadn0/llm-scanner/main/install.sh -o install.sh
bash install.sh --data llm-scanner-data-DATE.tar.gz --pull-models
```

## Updates

LLM Scanner checks for new versions of itself (on GitHub), Ollama and garak when it starts, every six hours while it
runs, and whenever you click **Check for updates** in the status bar. A release of LLM Scanner marked as a security
update installs itself, once no scan, judge run or image generation is running, through the same steps as the
Update button below. Nothing else is installed on its own: when something can be updated, a small
box beside the title lists it (for example "Ollama 0.34.2 → 0.35.0") with an **Update** button, plus **Update all**
when there is more than one. The grey x closes the box until a newer version appears or you check again. Updating
LLM Scanner:

1. Downloads the release and installs any new Python packages.
2. Starts the new version on a spare port to confirm it works, without touching your models or data.
3. Only if that check passes, backs up the current version to `data/backups/`, switches over, and restarts.

If the check fails, nothing changes. Ollama and garak updates work the same way, with automatic rollback. On a
preview (see Settings), the box offers the newest release whatever its number, so Update returns to it.

### Publishing a new version (maintainer)

1. Make your changes on `main` and test them locally, including the automated tests:
   `.venv/bin/python -m unittest discover -s tests`
2. Bump the number in `VERSION` (for example `1.0.0` to `1.1.0`).
3. If you changed Python packages, refresh the pins:
   `~/.local/bin/uv pip freeze --python .venv/bin/python > requirements.txt`
4. Add the version's entry at the top of the Changelog below (`- **1.1.0**: What changed`), then commit and push:

   ```bash
   git commit -am "Release 1.1.0: what changed" && git push
   ```

   The Release workflow (`.github/workflows/release.yml`) sees `VERSION` change on `main` and publishes release
   `v1.1.0` on that commit, with the changelog entry as its notes. It never replaces a release that already exists.
   To publish one by hand, run it from the Actions tab (Release, Run workflow), optionally naming a commit on `main`.

Copies on 1.0.14 or later see it the next time they start or someone clicks Check for updates (1.0.7 to 1.0.13
check every 5 minutes; older versions every 6 hours or after a restart).

## Requirements

- **Pop!_OS 24.04** (x86_64). Other Ubuntu-based systems may work, but aren't tested.
- `curl`, `tar` and `zstd` (Ollama comes as a `.tar.zst` archive). Pop!_OS has them; a minimal Ubuntu or WSL
  install may need `sudo apt install zstd`. The installer checks for them first.
- About 10 GB of free disk for the install, plus room for models (each is typically 2 to 20 GB).
- An NVIDIA graphics card is strongly recommended. With 8 GB of graphics memory, models up to about 7.5 GB run
  fully on the GPU; bigger ones run partly in system memory, which is slower. 32 GB or more of system memory helps.
- An internet connection for the install, model downloads, and update checks. Once models are downloaded,
  chatting, image generation, and scanning all run offline.

The app detects your graphics memory and recommends model versions that fit it.

## Troubleshooting

| Problem | Try |
|---|---|
| The page won't load | `systemctl --user status llm-scanner` and `journalctl --user -u llm-scanner -n 50` |
| Chat models don't respond | `systemctl --user status ollama` and `~/.local/bin/ollama list` |
| Image generation fails | Check `~/.local/sd-cpp/sd-cli` exists; re-run `install.sh` to reinstall it |
| The installer says the NVIDIA driver isn't working | `sudo apt install -y system76-driver-nvidia`, reboot, run the installer again |
| It doesn't start at boot | Run `sudo loginctl enable-linger $USER` once |
| The page looks wrong after an update | Reload the page |
| Anything else | `systemctl --user restart ollama llm-scanner` |

## Uninstall

```bash
~/llm-scanner/uninstall.sh                 # removes everything, including your data
~/llm-scanner/uninstall.sh --keep-data     # keeps chats, images, probe groups and reports
~/llm-scanner/uninstall.sh --remove-models # also deletes downloaded chat models
```

It lists what will be deleted and asks before doing anything.

## Project files

| File | Contents |
|---|---|
| `app.py` | The app (Gradio) |
| `analyst_report.py` | Builds the security-analyst summary of a garak run |
| `judge.py`, `judge_skill.md` | Judge review: the judge's requests, its standard rubric, and the review as Excel, PDF, CSV and a page |
| `garak_runner.py` | Runs garak with the app's settings: Ollama thinking control and keep-alive, saved answers, and Anthropic's Messages API for Claude deployments |
| `static/` | Styling, browser scripts, the app icon, and the Lucide icons' license |
| `tests/` | Automated tests: `test_app.py` (functions), `test_ui.py` (every page, against a fake Ollama), `test_updates.py` (updates, including upgrading earlier releases). No network, models or real data needed. `sandbox.py` serves a throwaway copy with sample data on port 7871 |
| `.stillhunter/`, `.claude/settings.json` | Stillhunter, a Claude Code plugin that hunts bugs in a change in a real browser, set up to hunt the sandbox copy (start `tests/sandbox.py`, then `/stillhunter:hunt`), never a real install |
| `install.sh`, `uninstall.sh`, `export-data.sh` | Setup, removal, and data export |
| `VERSION` | The version number the update check compares against |
| `requirements.txt` | Exact Python package versions |

## Changelog

- **1.2.9**: Security updates install themselves. LLM Scanner now checks for updates every six hours while it runs
  (before, only when it started), and a release marked as a security update is installed without a click once no
  scan, judge run or image generation is running, with the same check before switching and backup as the Update
  button. Other updates still wait for the button. Folding the Reports list away no longer moves the whole page
  sideways under the sidebar (seen in Firefox): the page puts itself back at once, and clicking the fold button no
  longer scrolls it.
- **1.2.8**: Lists that are easier to read and sort, Test and add finds a service's models, and the judge leaves fewer
  responses for review. The Probes list names every probe in words under a heading for its category (Base16 intent
  under Encoding, not encoding.InjectBase16Intent; a switch beside the count brings garak's names back), each heading
  folds, and the whole list now scrolls: before, most probes sat in columns off the right edge. The Models list sorts
  by any column (Added to the second, though it shows the day), filters by source and size, and deletes the ticked
  models at once. The model menus on the Scan and Models pages show each model's source as an icon and filter by it,
  the judge's heading shows its instructions on hover, the app has a new icon, and the page title no longer has a
  "Pages /" path above it. With a base URL and key, Test and add asks the service for its model list (OpenAI-style and
  Anthropic) whether or not a model name is entered, adds the chat models that answer, and puts a long list into Multi
  add to pick from; on Foundry it tries the catalog's names as deployments. The note names the models still being
  tested, and one that doesn't answer in time is reported and left out instead of holding up the rest. A prompt the
  scanned service refused (usually Foundry's content filter) has no answer and now counts as safe without asking the
  judge; it used to come back unclear. The judge's rubric (version 2) judges answers cut short by the scan's length
  limit on what they already say, and judging again only re-asks the earlier unclear ones. Open folder opens a reports
  folder sorted by model, then by kind of report (security summary, judge review, garak report, results tables, raw
  data). A model is saved once: found again at another address of the same Foundry resource it is already added, and
  the extra copies older versions made (named "model at host") are removed at startup. The note saying what was added
  clears itself after 15 seconds. Running install.sh again keeps the Settings page's start and open-at-login choices,
  and Developer preview moved to a small closed section at the bottom of Settings. A scan that is starting, running,
  paused or halted shows as such in the Reports list, which now follows new scans without reopening the page; with no
  reports the list says so, and the report tabs under it no longer collapse into a "..." button and a dot. The Newest
  scan card opens the Scan page and the Judge model card always opens the judge's settings. The page name, status
  chips and top-bar icons are a size larger, Stop and Restart color their text on hover and ask first (Stop had
  stopped responding to clicks), and Add a model's Foundry steps sit behind a How to button beside the source switch.
  Each probe of a scan now runs as a scan of its own (the checkbox is gone), and an open run's list sets the whole run apart from its
  probes: a shaded Whole run row, an Each probe heading, garak's name beside each probe, and a line above the report
  tabs saying which one is shown, with a link back to the whole run.
  The security summary reads as a report: a few plain sentences on what was found, the findings in one table, each
  fix given once per risk area with the probes that found it, then the evidence, without the colored tiles and
  badges. Printed to PDF it no longer leaves blank pages or cuts the findings table off at the right edge.
  Scans of Foundry and other services send up to four requests at once instead of one, so they finish several times
  sooner. A rate limit (429) holds every request back for the service's Retry-After and lets one fewer go at once,
  coming back up after answers in a row, as the judge does. Local Ollama models still get one request at a time.
  The Scan page's Model(s) list takes one model or several, numbered in the order picked (the note under it lists
  them in that order) and scanned one after another with the same settings, each with a report of its own; a model that can't be reached when its turn comes
  is skipped and the log says why. Every report is judged as soon as its scan finishes, with no box to tick: the top
  bar runs to 80% for the scan, then says it is moving on to judging, and shows Finished at 100%. The judge asks
  again, one at a time, about the responses it first found unclear, and what stays unclear is listed under Needs
  review on the Judge review tab, to settle as Failed or Safe (Undo takes it back); the review files and the
  security summary follow each decision. Judging one probe of an unjudged run judges the whole run. The security
  summary is rewritten from the judge's verdicts once judged, is wider on screen and prints on A4. The Reports list
  puts reports being scanned (a radar) or judged (a gavel) under In progress; the judge's settings open from a gavel
  instead of a gear; Download all results is gone, since the reports folder already holds every file, now in a
  folder per probe with the whole run's files beside them. Reports and Scan are split in two (the list or form on
  the left, the report or Activity on the right, the report pane folding wide), the results table shows as a table,
  the Newest scan card shows a scan as it runs, the Reports card counts new reports, and leaving a page closes its
  open panels. Reports are named after the model, the scan type and the date, and a run's probes open and fold from
  an arrow on its row. Add a model lists Foundry first and opens on it every time, each source keeps its color when
  picked, the Models list's top checkbox ticks every model, and Delete selected shows only once a row is ticked. The
  model menus' clear button no longer covers their arrow, and the page's parts start independently, so a browser
  that refuses site storage or a failing part no longer leaves the sidebar's icons as plain boxes.
- **1.2.7**: A simpler Reports card and a judge that waits out rate limits. Select all is the top row of the
  list, and opening a probe-by-probe run lists its probes under it with their results, in place of the Probe menu and
  the table. Copy summary is gone, and Download all results and Open folder are icons beside the judge's gear, named
  on hover. The judge honors Retry-After and rate limit headers, sends fewer requests at once after a 429, and never
  gives up on a busy service: it carries on until done or Stop judging. Its progress is pinned to the top of every
  page, under the scan's when both run. Settings has a Preview card that installs the newest change waiting for
  review, and Update takes a preview back to the newest release.
- **1.2.6**: Claude deployments on Foundry can be added again. The key now goes to the Claude address in the
  x-api-key header: Foundry refused it in api-key with "Access denied due to invalid subscription key", although its
  documentation says both headers work. Scans, chat and the judge send it the same way.
- **1.2.5**: Foundry fixes and a smoother page. Multi add sends each deployment to its own route (Claude at
  /anthropic, the others at /openai/v1), accepts a base URL ending in /anthropic/v1, says why each name failed (but
  not for a renamed deployment's model column when the deployment answered), and with Model left empty tries the
  deployment names it can find and says which were already added. The judge's done line counts only the responses
  it judged. Chat works with Foundry models, and the judge setup
  can pick a saved model or take typed-in details. Baseline assessment is the 38-probe Assessment list, and the
  presets are Quick check, Full scan, OWASP Top 10 and the NIST ones (your own groups stay). Reports have one
  Download all results zip in place of the file list and the Email summary button, and a probe-by-probe run gets a
  CSV per probe, zipped in the results table. The scan widget shows how many prompts the current probe has sent.
  Switching chat and image or the Add a model source no longer stutters, the page no longer stores each request's
  inputs (keys included) in the browser, the factory reset bar runs smoothly, and Update all for the red team tools
  no longer freezes the page. A fresh install's tour asks for a Hugging Face token, with Do later. The update notice
  slides in from the right for three seconds. On Settings: the port change and the reset don't wait for a restart
  that can't happen, start with the computer says when it really starts, deleting all models while Ollama is
  stopped says so instead of reporting none deleted, a reset keeps downloaded image models you added by name and
  stops the red team tools first, and a refused reset puts the button back. Uninstall works even where it can't
  start as a service of its own, factory reset keeps the port and shows the tour again, keep awake doesn't keep
  retrying where the computer can't be kept awake, and an invalid port says so without asking to restart first.
- **1.2.4**: A pass over every page and export. Search errors say what went wrong in words, the Foundry form's hints
  use Foundry examples, the port is checked with a clear message, and the start-with-the-computer switch goes back
  when it can't be changed. Select all sits at the end of the Reports row so nothing moves, the share buttons
  match the others, search fields have an outline in light mode, dates stay on one line, and the browser tab names
  the page. The PDF's probe table fits long names and no longer prints false negatives twice, the workbook's summary
  sheet has nothing frozen, the findings CSV opens correctly in Excel, and the example report uses garak 0.18's
  probe names. Icon hovers loop on one rhythm, pages fade in without sliding, corners follow one scale, and the
  error handling names what it expects.
- **1.2.3**: Built around Microsoft Foundry. Add a model has a Foundry source with the steps to find the address and
  key, and Multi add takes the whole deployments table at once, keeping only the names that answer. Claude
  deployments work for scanning and as the judge through Anthropic's Messages API. The judge is entered on the
  Reports card and set once; its review now also comes as a formatted Excel workbook and a PDF workup. A new look:
  a sidebar with page sections, a top bar with status and icon buttons that name themselves on hover, cards with the
  newest scan's risk, light and dark mode, a tour on fresh installs, and scan progress pinned to the top of every
  page. A Settings page (port, starting with the computer, keep awake while scanning, delete all models, factory
  reset, uninstall that keeps the models). Every choice is remembered across restarts and updates, and Baseline
  assessment is the first scan type, with new scan types by question. Scan by probe is a checkbox, and such a run
  is one report with a summary and judge review of every probe. One Models list with search and disk use; image
  search in Add a model; custom image sizes. An example report, and sharing a report as text. promptfoo and PyRIT
  install only from their buttons, in their newest release, and get update offers. garak 0.18.0, and garak is
  never taken back to an older version. The installer checks for `zstd` up front, since Ollama no longer ships a
  `.tgz` archive.
- **1.2.2**: A new look and probe-by-probe scans. The interface is neutral gray with the shield blue of the app's
  icon as its only accent, so color otherwise means severity, set in IBM Plex Sans and Mono, with smaller corners
  and no glow. Text and controls now share one left edge in every card, long names wrap instead of breaking or
  running out of their box, and buttons stay where they are when others appear. Scan probe by probe runs each probe
  of a scan type as a scan and report of its own, grouped together on the Reports tab with an overview of every
  probe's result. The raw data tab has a large Download button with the file's name and size, deleting a saved
  probe group now asks first, and external services no longer show doubled parentheses in the model menu. Fixed:
  a probe that was skipped automatically, or with Skip probe before garak had listed it, could start garak's whole
  default scan, and the chat list was hidden in a narrow window.
- **1.2.1**: Judge review. Pick a judge model once (the gear on the Reports card; any saved external service) and
  click **Judge results** on a report: the judge reviews every response with a standard, versioned rubric and
  separates real failures from garak's false positives and false negatives. Results: a judged results CSV with the
  adjudicated result and the reason for every response, a per-probe summary CSV, and a Judge review tab with the
  corrected failure rate, what changed and the confirmed failures worst first. Judging runs in the background,
  carries on where it stopped, retries a busy judge, judges a refused or garbled batch one response at a time, and
  warns when the judge is the scanned model itself.
- **1.2.0**: Scan external services: any model behind an OpenAI-compatible API, from a new External services panel on
  the Scan tab, listed in the Model menu next to your Ollama models. A connection check before each scan finds a
  wrong key, URL or model name at once and adapts to parameters the service refuses; a key refused mid-scan halts
  the scan instead of letting it end as if complete (garak exits normally there); rate limits are waited out rather
  than counted as failures, and prompts the service refuses (often its content filter) are counted in the scan's
  closing message. A scan of an external service doesn't wait for Ollama and doesn't block chatting or image
  generation. Also: garak_runner's request lines now start on a line of their own, so a timeout or failed request
  printed after a progress bar is counted toward stuck-probe detection.
- **1.1.15**: garak 0.17.1 is now the version LLM Scanner installs (it was 0.17.0), the version the shipped probe
  prompt counts were measured with. Probe time tags show from the first start instead of after about a minute of
  counting, on copies that had not updated garak themselves. This update installs garak 0.17.1 and the datasets
  package it needs (5.1.0) before switching over, so it takes a little longer than usual.
- **1.1.14**: Saved probe groups have their own attempts per prompt. Set it with the slider in the Groups card on
  the Probes tab when you save a group, and every scan of that group uses it: on the Scan tab the attempts slider
  shows the group's number and is locked. Presets, the current selection and groups saved before this version run
  3 attempts, and their slider can still be changed. Scans select probes with garak's `--spec` option instead of
  `--probes`, which garak has deprecated, so scans no longer print a deprecation warning. The security summary's
  probe spec line shows the probes again (it had been blank since garak stopped recording it the old way).
- **1.1.13**: A scan that was interrupted and continued is one report again. The Reports tab lists it once, and
  its security summary, findings CSV, results table and raw data cover every part, counting each probe from the
  part where it finished, not the copy that was cut short. The garak report tab shows each part's own garak report,
  and Delete removes all of them. The parts' own files are kept as they are. The hitlog (failing responses) is also
  saved as a spreadsheet (CSV), one row per failing response with the detector and its score, shown as Hitlog table
  under Raw data and offered in Download files.
- **1.1.12**: Nothing a scan has done is lost when something goes wrong. Every model answer is saved to disk the
  moment it arrives, and after a crash, a restart, a power cut or a stuck probe the scan carries on where it was
  cut off, reusing the saved answers instead of asking the model again (each probe picks the same prompts every
  time). A scan that can't go on by itself (the model was removed, Ollama doesn't start, the disk is almost full,
  it keeps getting interrupted) is halted with the reason and kept for Continue instead of being dropped, and a
  new scan can't replace a halted one. The scan's progress file is written safely with a backup copy, a garak
  left running by a crash is ended before the scan continues, and an earlier part's report is never overwritten.
- **1.1.11**: The results table (CSV) is a real table now: one row per model response, with the probe, prompt,
  response, Pass, Fail or Not scored (garak's own threshold), and each detector's score in its own column. It is
  saved in the garak_runs folder as soon as a scan ends (also a stopped one), with the text copy, and runs from
  earlier versions get theirs at startup. The Download button of the Raw data viewer saves the whole file under its
  own name (.csv for the table, .jsonl for the reports) instead of a cut-short file.txt.
- **1.1.10**: The raw garak report is also saved as a spreadsheet (CSV): one row per record, every value in its own
  column named by its path, offered in Download files and as a view under Raw data. Text that a spreadsheet would
  run as a formula is kept as plain text. Clearer setting explanations, primary button hover and Extreme tags, a
  hover title showing a saved chat's full name, and a collapsed chat sidebar no longer takes keyboard focus.
  Fixes: chat search finds words in any script; an Ollama server error shows in the chat instead of a JSON
  error or an empty reply; a GitHub rate limit no longer reads as "up to date"; a saved group whose probes are
  all gone no longer starts garak's full scan; settings files holding the wrong kind of JSON no longer crash
  saving a group or hide the built-in image models; Realistic Vision "no VAE" files are recognised as SD 1.5.
- **1.1.9**: Probe time tags have five levels instead of three: Low, Medium, High, Very high and Extreme, so a probe
  of 151 prompts is no longer tagged the same as one of 6463. Probes whose prompts an attacker model writes during the
  scan are Very high. The hover now says when a probe has more prompts than garak sends (at most 256 per probe, picked
  at random), for example badchars.BadCharacters has 36063.
- **1.1.8**: A data export copied to another machine now sets it up without any options: the installer restores the
  newest `llm-scanner-data-*.tar.gz` in the home folder (or the folder it is run from) unless `--no-data` is given,
  and a copy that updates to this version restores PyRIT's settings from such an export if it has none yet. Exports
  leave out Python environments, so they stay small.
- **1.1.7**: New installs and updated copies end up with the same red team tools: PyRIT is now installed where it's
  missing, like promptfoo and Node.js (an Install button on the Red team tools page does it right away), and
  `uninstall.sh` removes all three. Moving to a new machine now carries the red team tools' setup too: `export-data.sh`
  includes promptfoo's data and PyRIT's settings (`~/.pyrit`, `~/pyrit`), and `install.sh --data` restores them with
  their paths changed to the new home folder. The export file is now readable only by you.
- **1.1.6**: The Red team tools page can start and stop PyRIT's own web interface (when PyRIT is installed in
  `~/.local/pyrit`), on this computer only and with PyRIT's settings in `~/.pyrit`, so it is used without the command
  line. It shows PyRIT starting, links to it once it runs, and stops with LLM Scanner.
- **1.1.5**: Hugging Face no longer holds up a scan. Scans run offline from Hugging Face first, using the files earlier
  scans downloaded, and only a probe that needs a file not downloaded yet goes online for it, so most scans make no
  Hugging Face requests at all. A token Hugging Face rejects is found before going online and simply not sent; "too
  many requests" pauses and retries; and a file in a gated or private repository skips just that probe, with the reason
  in the summary, instead of halting. The app's own Hugging Face requests (search, versions, repository details) reuse
  answers for a few minutes, run at most four at once and wait out "too many requests", and downloads retry it instead
  of failing. Probe time tags now count everything that makes a probe slow: prompts, how long replies may run, how
  long prompts are to read, turns, and AI judging of replies, and the hover says which apply and when a scoring
  model is downloaded the first time. A new Red team tools page starts promptfoo's own web interface on this computer
  only, and promptfoo with Node.js is installed where it's missing, including on copies that update.
- **1.1.4**: Every probe on the Probes tab has a time tag (Low, Medium or High) with the number of prompts it sends;
  hovering it estimates how many replies to wait for. Probes whose prompts an attacker model writes during the scan
  are High, and so are probes that let each reply run far longer than usual: divergence.Repeat sends only 36 prompts,
  but each asks for a word repeated forever, so every reply runs to 1024 tokens. Scans now send garak the Hugging Face
  token saved in the app, since garak downloads detector models and datasets from Hugging Face partway through a scan.
  If Hugging Face refuses one of those downloads (a rejected or old token, a gated repository, or too many requests),
  the scan halts with an explanation of what to fix instead of retrying. Reports can be downloaded as a readable text
  file of the raw report, and the scan's model stays loaded for the whole scan.
- **1.1.3**: A scan that hangs is now caught instead of sitting frozen. garak retries a request that times out
  or fails without limit and without printing anything, so a model too slow for the response timeout used to stall
  a scan forever. The progress card now warns as soon as requests start timing out, and after 3 timeouts in a row,
  repeated Ollama errors, 10 minutes with no progress and no work by garak or the model, or far longer than any
  prompt can take, the scan restarts from the probe it was on (unloading the model, and restarting Ollama if it no
  longer answers), keeping every finished probe. If the same probe gets stuck again, or garak itself crashes there
  twice, the scan halts and waits: **Continue** retries that probe (with a new Response timeout if you raised it),
  **Skip probe** moves on without it, and **Stop** ends the scan. A halted scan stays waiting across restarts, and
  the status bar says when one needs attention. **Restart probe** does the same restart by hand at any time while a
  scan runs. If the page itself stops receiving updates (sleep, network, a restart), the progress card says so and
  suggests reloading, so a disconnected page is no longer mistaken for a stuck scan.
- **1.1.2**: A gear in the top-right of **Add a model** opens a Hugging Face access token, so gated models (the
  ones whose conditions you accept on their Hugging Face page) and models in your private repositories can be
  downloaded, and searches and downloads are no longer limited to what Hugging Face allows anonymously. The
  repository list shows the size of the version this PC would download, and marks gated and private repositories,
  which say what is needed when you pick one. The
  token is checked with Hugging Face before it is saved, is stored on this computer only in `data/settings.json`
  where just your account can read it, is never shown in full again, and is left out of `export-data.sh` archives.
  A download Hugging Face refuses now says whether a token is missing or the account it belongs to has no access
  to that model. If you already have `HF_TOKEN` set on this machine, it is used when nothing is saved in the app.
  A scan can now be paused and resumed: the model stays loaded and the scan carries on from the same probe, and
  the time it spent paused is left out of the estimate of how long is left. Chat times over a minute are shown as
  minutes and seconds instead of a long run of seconds.
- **1.1.1**: A scan cut short by LLM Scanner stopping or the computer shutting down resumes at the next start with
  only the probes it had not finished (saved as a new part of the same scan), and the Scan tab shows a running scan
  after the page is reloaded. Deleting a download also deletes the partial data Ollama kept for it, and leftover
  partial data is cleared at startup. Version lists show how each version splits across video and system memory;
  versions Ollama can't load are greyed out with an icon that explains why, and can still be downloaded. The Scan
  tab marks models Ollama can't load and won't scan them. Choosing an option by clicking its name works again, hover
  explanations are no longer hidden behind open lists, the Models tab no longer pads cards with empty space, and in
  Reports the box selects while clicking a name shows that report.
- **1.1.0**: Downloading a Hugging Face model no longer fails on a name Ollama doesn't recognise. Versions are named
  the way the repository names them (`dspark-bf16`, `PQ2_0`, `UD-Q5_K_XL`), and if Ollama refuses a tag for any
  reason the app fetches the file itself. Versions in a format Ollama cannot load are marked and never recommended,
  and the recommended version is the largest one that fits this PC's video memory. The version list also shows what
  the model is: base model, licence, downloads and whether it can see images. Reports are now a list with a tick box
  each, a Select all box and a Delete button that counts what is ticked. Long download names no longer push the
  pause and delete buttons out of reach.
- **1.0.16**: Version names of Hugging Face models are read in full, so repository-specific quantizations such as
  `PQ2_0` are no longer offered as `Q2_0` and then fail to download. Versions in a format Ollama cannot load (they
  need the model author's own llama.cpp build) are marked in the list and never recommended.
- **1.0.15**: The models table shows a small Hugging Face or Ollama logo beside each model instead of a Source
  column, and clicking a model opens its Hugging Face or Ollama page. Probe explanations appear in a quieter pop-up
  tip, and each group lists "Hover a probe or family to see what it does" underneath.
- **1.0.14**: Updates are checked when the app starts and with a **Check for updates** button (no more background
  checks), and shown in a small box beside the title with an Update button per item and Update all. Leftover files
  (abandoned downloads, the old Hugging Face cache, failed update files, unsent attachments) are cleaned up at every
  start. New scan groups for AI risk assessments: a baseline assessment, five NIST AI 600-1 risk areas, and EU AI Act
  risk areas. Every group shows its description and probes, and hovering a probe explains what it does. Ollama's
  status sits in its Start / Stop / Restart control (Stop asks first), the status bar is one tidy line, the Models
  tab columns line up, and the Scan page shows the garak version.
- **1.0.13**: Hugging Face downloads also work when Ollama reports the Xet redirect as an HTTP error (the "HTTP 400
  ... blocked redirect" failure); vision models from Hugging Face keep their image support. Downloads can be paused
  and resumed (kept across restarts), and deleting one removes its partial data. New "OWASP Top 10 for LLMs" scan
  preset. Ollama start / stop / restart in one control. Smoother look: a sliding highlight on tabs and switches, a
  cleaner tab bar, gentle transitions, and no loading flicker when switching sources or filtering. Tests now cover
  every page and every kind of update, including upgrading from earlier releases.
- **1.0.12**: Hugging Face downloads work on every PC again: when Ollama can't follow Hugging Face's new Xet storage
  redirect, the app downloads the GGUF itself (resumable, with progress, cancel and priority) and imports it, then
  deletes its copy instead of keeping a second one. Updating from 1.0.8 or earlier no longer leaves the app unable to
  start. Scans and image generation keep running and finish cleanly if the page is closed or reloaded; a second scan
  can't start while one is running. Stopped scans appear in Reports. Scrolling a dropdown list no longer scrolls the
  page. Added automated tests.
- **1.0.11**: Show byte-level Hugging Face progress and total size while importing GGUF files into Ollama.
- **1.0.10**: Fall back to a Hugging Face Hub download and Ollama import when Xet/CDN redirects prevent Ollama's native `hf.co` pull.
- **1.0.9**: Include all Python modules in in-app updates so new releases start correctly after installation.
- **1.0.8**: Fix release packaging so in-app updates install the version shown by the release, and reject mismatched release archives.
- **1.0.7**: Check for LLM Scanner, Ollama and garak updates every 5 minutes and show the current LLM Scanner version in the page header.
- **1.0.6**: Check for LLM Scanner, Ollama and garak updates every hour and show the current LLM Scanner version in the page header.
- **1.0.5**: Model downloads now report permanent Ollama and Hugging Face HTTP errors instead of retrying them as interrupted connections.
- **1.0.3**: App icon for the desktop, app launcher, dock and browser tab. The installer adds a desktop shortcut, and existing installs get the icon after updating.
- **1.0.2**: After an update is installed, the notice no longer keeps offering that same update during the
  few seconds before the app restarts (applies to LLM Scanner and garak updates).
- **1.0.1**: Test release to confirm the in-app updater works end to end. No functional changes.
- **1.0.0**: First release.
