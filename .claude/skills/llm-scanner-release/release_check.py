"""Mechanical release checks for LLM Scanner. Read-only: runs git, changes nothing.

    python release_check.py [--repo PATH] [--head REF] [--base REF]

Compares HEAD with origin/main and prints FAIL / WARN / ok lines, then the release notes exactly as the Release
workflow would publish them. Exit code 1 if anything failed. Fetch first; --head/--base let you replay an old release.
"""
import argparse
import re
import subprocess
import sys

SECRETS = re.compile(r"hf_[A-Za-z0-9]{30,}|sk-(?:ant-|proj-)?[A-Za-z0-9_-]{30,}|gh[pousr]_[A-Za-z0-9]{30,}"
                     r"|github_pat_\w{30,}|-----BEGIN [A-Z ]*PRIVATE KEY")
NOT_SHIPPED = {"CLAUDE.md", "tests"}  # top-level names that stay in the repo; dotfiles too


def notes_for(readme, version):
    """This version's changelog entry, parsed the way .github/workflows/release.yml does it."""
    head, out = f"- **{version}**: ", None
    for line in readme.splitlines():
        if out is None:
            if line.startswith(head):
                out = [line[len(head):]]
        elif line.startswith(("- **", "## ")):
            break
        else:
            out.append(line.removeprefix("  "))
    return "\n".join(out or []).strip()


def top_version(readme):
    m = re.search(r"^## Changelog\s+^- \*\*(.+?)\*\*: ", readme, re.M)
    return m and m[1]


def number(v):
    return tuple(map(int, v.split("."))) if re.fullmatch(r"\d+\.\d+\.\d+", v) else None


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--base", default="origin/main")
    a = ap.parse_args()

    def git(*args, ok=False):
        r = subprocess.run(["git", "-C", a.repo, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode and not ok:
            sys.exit(f"FAIL git {' '.join(args)}: {r.stderr.strip()}")
        return r.stdout if not r.returncode else ""

    failed = False

    def check(good, text, warn=False):
        nonlocal failed
        failed |= not good and not warn
        print(("ok   " if good else "WARN " if warn else "FAIL ") + text)

    def show(ref, path):
        return git("show", f"{ref}:{path}")

    version, live = show(a.head, "VERSION").strip(), show(a.base, "VERSION").strip()
    readme = show(a.head, "README.md")
    changed = git("diff", "--name-only", f"{a.base}...{a.head}").split("\n")

    if a.head == "HEAD":
        check(not git("status", "--porcelain").strip(), "working tree is clean")
        check(git("branch", "--show-current").strip() not in ("main", ""), "on a release branch, not main")
        up = git("rev-parse", "@{u}", ok=True).strip()
        check(up == git("rev-parse", "HEAD").strip(), "branch is pushed")
    behind = git("rev-list", "--count", f"{a.head}..{a.base}").strip()
    check(behind == "0", f"has everything on {a.base} (behind by {behind})")

    check(number(version) is not None, f"VERSION is x.y.z ({version})")
    if number(version) and number(live):
        check(number(version) > number(live), f"VERSION goes up ({live} -> {version})")
    tag = git("ls-remote", "--tags", "origin", f"refs/tags/v{version}").strip()
    check(not tag, f"v{version} is not released yet")

    notes = notes_for(readme, version)
    check(bool(notes), f"README changelog has a '- **{version}**: ' entry")
    check(top_version(readme) == version, f"that entry is at the top (top is {top_version(readme)})")

    top = {n for n in git("ls-tree", "--name-only", a.head).split("\n") if n}
    new = {n for n in top - set(git("ls-tree", "--name-only", a.base).split("\n"))
           if not n.startswith(".")} - NOT_SHIPPED
    app, install = show(a.head, "app.py"), show(a.head, "install.sh")
    m = re.search(r"^APP_FILES = \[(.*?)\]", app, re.M | re.S)
    check(m is not None, "APP_FILES found in app.py")
    for name in sorted(new):
        check(bool(m) and f'"{name}"' in m[1], f"new file {name} is in APP_FILES (app.py)")
        check(name in install, f"new file {name} is copied by install.sh")

    added = [ln for ln in git("diff", f"{a.base}...{a.head}").split("\n") if ln.startswith("+")]
    hits = sum(bool(SECRETS.search(ln)) for ln in added)
    check(not hits, f"no added line looks like a key or token ({hits} hits; the repo is public)")

    pins, tests = "requirements.txt" in changed, any(c.startswith("tests/") for c in changed)
    check(not pins, "requirements.txt " + ("CHANGED: every install downloads packages" if pins else "unchanged"), warn=True)
    check(tests, "tests changed along with the code" if tests else "no test changed in this release", warn=True)
    security = notes.startswith("Security update")
    check(not security, "normal release: installs wait for the Update button" if not security else
          "SECURITY UPDATE: installs 1.2.9 and later apply this WITHOUT A CLICK and restart", warn=True)

    print(f"\n--- v{version} notes as they will be published ---\n{notes or '(none)'}")
    return int(failed)


def self_check():
    r = "## Changelog\n\n- **1.2.0**: New\n  more\n- **1.1.9**: Old\n"
    assert notes_for(r, "1.2.0") == "New\nmore" and notes_for(r, "1.1.9") == "Old" and notes_for(r, "1.2") == ""
    assert top_version(r) == "1.2.0" and number("1.2.10") > number("1.2.9") and number("1.2") is None
    assert SECRETS.search("+k = 'hf_" + "a" * 34 + "'") and not SECRETS.search("+hf_token = load()")


if __name__ == "__main__":
    self_check()
    sys.exit(main())
