---
name: llm-scanner-release
description: Take an LLM Scanner (Kadn0/llm-scanner) branch from "code done" to a release-ready pull request - version bump, changelog entry, full tests, mechanical checks, PR - then stop and ask before merging, because merging publishes to every install. Use when the maintainer says "release the scanner", "ship 1.x.y", "cut a release", "get the scanner ready to release", "prep the scanner PR", or types /llm-scanner-release. Not for ordinary LLM Scanner coding or for other repos.
---

# LLM Scanner release

**Merging a `VERSION` change to `main` is publishing.** The Release workflow tags it and every install is offered it. If the changelog entry starts with "Security update", installs on 1.2.9 or later apply it and restart **without a click**. There is no unpublish: a bad release is fixed only by a higher version.

So: never merge, enable auto-merge, push to `main`, push a tag, or run the Release workflow without the maintainer's yes to the summary in step 5. A yes given earlier ("release it when ready") covers steps 1 to 4 only.

The repo's `CLAUDE.md` (Release section) wins if it disagrees with this file; then fix this file.

## 1. See where things really are

In the clone, `git fetch --all --prune --tags`, then read `origin/main:VERSION`, the last few commits on `origin/main`, and the branch being released. Trust the repo over notes and over a local `main`, which may be far behind. (In Git Bash, prefix `git show ref:.path` with `MSYS_NO_PATHCONV=1`.)

- Which branch? If more than one has unmerged work, show them and ask.
- Branch behind `origin/main`: merge `origin/main` into it first.
- Say in one line what will ship: `git log --oneline origin/main..HEAD`.

## 2. Prepare the release commit

1. **Version:** fixes and small additions raise the last number, a new area of the app the middle one. Never reuse a number.
2. **Changelog:** put `- **x.y.z**: what changed` at the top of `## Changelog` in `README.md`, continuation lines indented two spaces. The workflow parses this exact shape and publishes it as the release notes. Write what a user will notice, in the plain voice of the entries below it. Cover everything in the diff since the last release, and nothing that isn't in it.
3. **"Security update: "** opens the entry only for a real security fix. Ask the maintainer before using it, every time.
4. **New top-level file?** Add it to `APP_FILES` in `app.py` and the copy loop in `install.sh`, or installs will not get it.
5. **Packages changed?** Refresh `requirements.txt` as the README's "Publishing a new version" says.
6. New behavior has a test. UI changes follow "Design decisions" in the repo's `CLAUDE.md`.

Commit and push the branch. Never commit to `main`.

## 3. Prove it

Run both from the clone, after pushing. `$SKILL` is this skill's folder (`.claude/skills/llm-scanner-release` in the repo):

```bash
# Mechanical checks
python3 "$SKILL/release_check.py"      # Windows: python

# Full suite on the pushed branch, in a throwaway clone (run it in the background)
bash "$SKILL/run_tests.sh" <branch>
# The same from Windows, through WSL (Git Bash):
tr -d '\r' < "$SKILL/run_tests.sh" | MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash -s -- <branch>
```

- Every `FAIL` gets fixed. Every `WARN` goes into the summary.
- A skipped test is not a pass: report each one with its reason. The runner fails when a skip means a missing tool. `SKIP_VISUAL=1` runs the rest without a working Chromium; it is for a first look only, never for a release.
- A test that fails here: run it on `main` too. If `main` fails the same way it is not from this release, but still report it. Never edit, skip or loosen a test just to get to green.
- Never test against a real install (port 7861). To click through a change, use `tests/sandbox.py` (port 7871).
- For changes to keys, updates, downloads or network calls, also run a security review of the branch's changes.
- Any new commit after this point means running both again.

## 4. Open the PR

Title `Release x.y.z: <main change>`. Body: what changed, test result with counts, warnings, anything not tested. If `gh` is not signed in, give the maintainer the compare link (`https://github.com/Kadn0/llm-scanner/compare/main...<branch>?expand=1`) and the title and body to paste. Do not ask for a token.

## 5. Stop and ask

Reply with:

- **Version** and the PR link
- **What users get**, in two or three lines
- **Tests:** ran, failed, skipped
- **Warnings and anything not checked**
- **How it reaches people:** Update button, or installs itself (security update)

Then ask one question: merge and publish x.y.z, or hold? Stop there.

## 6. After a yes

1. Confirm the PR head is still the commit that was tested, then merge the PR (or the maintainer does).
2. Check that the Release workflow succeeded and `https://api.github.com/repos/Kadn0/llm-scanner/releases/latest` shows the new tag with the right notes.
3. Workflow failed: report the error. Do not create the tag or release by hand without asking.
4. If the maintainer keeps project notes you can reach, update the release number, next step and finished to-dos there, so the notes do not fall behind the repo.

Bad release already out? Say so at once and propose a fixed higher version. Do not delete the tag or release: installs may already be on it.
