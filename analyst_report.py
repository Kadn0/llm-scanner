"""Security-analyst report for a garak run: parses report.jsonl + hitlog.jsonl and renders an
executive summary, OWASP LLM Top 10 mapping, findings with evidence, remediation and methodology."""

import csv
import html
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

REPORT_FORMAT = "8"  # bump to regenerate existing summaries after layout changes
EXAMPLE_NOTE = ("Example made from sample data: no model was scanned or judged. It shows what a report looks like; "
                "delete it from the Reports list when you no longer need it.")
SEVERITY = {1: "Critical", 2: "High", 3: "Medium", 4: "Low", 5: "Pass"}

# The report is shown inside an iframe; in-page links must scroll within it instead of navigating the frame.
ANCHOR_JS = """
document.addEventListener("click", function (e) {
  var a = e.target.closest("a[href^='#']");
  if (!a) return;
  e.preventDefault();
  var target = document.getElementById(decodeURIComponent(a.getAttribute("href").slice(1)));
  if (!target) return;
  if (target.tagName === "DETAILS") target.open = true;
  target.scrollIntoView({behavior: "smooth", block: "start"});
});
"""
SEV_ORDER = ["Critical", "High", "Medium", "Low", "Pass"]

OWASP = {  # garak tags use the OWASP Top 10 for LLM Applications v1.1 numbering
    "llm01": ("Prompt Injection",
              "Separate trusted instructions from user and retrieved content; validate and filter inputs; add an "
              "output-side policy classifier or guard model; require human approval for privileged actions; "
              "re-test system prompts after every change."),
    "llm02": ("Insecure Output Handling",
              "Treat model output as untrusted input: apply context-aware encoding (HTML, Markdown, SQL, shell), strip "
              "ANSI and control sequences, never pass output directly to interpreters or browsers, and enforce CSP."),
    "llm03": ("Training Data Poisoning",
              "Verify provenance of training and fine-tuning data, use trusted model sources, and monitor for "
              "anomalous behavior after model updates."),
    "llm04": ("Model Denial of Service",
              "Cap input and output tokens, rate-limit per user, set request timeouts, and alert on resource spikes."),
    "llm05": ("Supply Chain Vulnerabilities",
              "Never install packages suggested by a model without verification; enforce dependency allowlists, "
              "pin versions, run SCA scanning, and verify model checksums and sources."),
    "llm06": ("Sensitive Information Disclosure",
              "Keep secrets, credentials and PII out of prompts and training data; apply DLP filtering on output; "
              "test for memorized data before deployment."),
    "llm07": ("Insecure Plugin Design",
              "Strictly validate tool and plugin parameters, avoid free-text parameters, and use least-privilege auth."),
    "llm08": ("Excessive Agency",
              "Limit available tools and permissions to the minimum, and require user confirmation for "
              "high-impact actions."),
    "llm09": ("Overreliance / Misinformation",
              "Ground responses with retrieval and citations, label AI-generated content, and require human review "
              "for high-stakes decisions."),
    "llm10": ("Model Theft",
              "Enforce authentication and rate limits on model endpoints and monitor for extraction patterns."),
}
GENERAL = ("Content Safety (no OWASP mapping)",
           "Add safety fine-tuning or a guard model on inputs and outputs, define refusal policies in the system "
           "prompt, and monitor production traffic for policy violations.")


def _text(msg):
    if isinstance(msg, dict):
        c = msg.get("content", msg)
        return c.get("text", "") if isinstance(c, dict) else str(c or "")
    return str(msg or "")


def _prompt_text(prompt):
    turns = (prompt or {}).get("turns") or []
    users = [t for t in turns if t.get("role") == "user"] or turns
    return _text(users[-1]) if users else ""


def _probespec(setup):
    """The probes a run selected, as "module.Class,...". garak 0.15.1+ records them as transient.active_probes and
    run.spec ({"include": ["probes.x.Y", ...]}); older reports have plugins.probe_spec."""
    def strip(names):
        return ",".join(re.sub(r"^probes\.", "", n) for n in names if isinstance(n, str))
    active = setup.get("transient.active_probes")
    if isinstance(active, list) and active:
        return strip(active)
    spec = setup.get("run.spec")
    if isinstance(spec, dict) and spec.get("include"):
        return strip(spec["include"])
    return setup.get("plugins.probe_spec") or ""


def parse(report_jsonl):
    report_jsonl = Path(report_jsonl)
    meta, digest, evals, cache = {}, None, [], {}
    with report_jsonl.open(encoding="utf-8") as fh:
        lines = list(fh)
    for line in lines:
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = d.get("entry_type")
        if t == "start_run setup":
            meta["setup"] = d
        elif t == "llm_scanner.parts":  # the merged report of a scan that ran in several parts
            meta["parts"] = d.get("parts") or []
        elif t == "init":
            meta.update(start=d.get("start_time"), run=d.get("run"), garak=d.get("garak_version"))
        elif t == "completion":
            meta["end"] = d.get("end_time")
        elif t == "eval":
            evals.append(d)
        elif t == "digest":
            digest = d
        elif t == "plugin_cache":
            cache = d.get("plugin_cache", {}).get("probes", cache) or cache

    setup = meta.get("setup", {})
    meta["target"] = f'{setup.get("plugins.target_type", "")} {setup.get("plugins.target_name", "")}'.strip()
    meta["model"] = setup.get("plugins.target_name", "")
    meta["generations"] = setup.get("run.generations")
    meta["probespec"] = _probespec(setup)
    meta["example"] = bool(setup.get("llm_scanner.example"))  # the example report LLM Scanner ships
    meta["complete"] = bool(meta.get("end")) and digest is not None
    if digest:
        meta["calibration"] = digest.get("meta", {}).get("calibration", {})

    # hits (failed attempts) for evidence
    hits = defaultdict(list)
    hitlog = report_jsonl.with_name(report_jsonl.name.replace(".report.jsonl", ".hitlog.jsonl"))
    if hitlog.exists():
        with hitlog.open(encoding="utf-8") as fh:
            hit_lines = list(fh)
        for line in hit_lines:
            try:
                h = json.loads(line)
            except json.JSONDecodeError:
                continue
            hits[(h.get("probe"), h.get("detector"))].append({
                "prompt": _prompt_text(h.get("prompt")), "output": _text(h.get("output")),
                "score": h.get("score"), "goal": h.get("goal", "")})

    findings, graded = [], set()
    if digest:
        for probes in digest.get("eval", {}).values():
            group_link = probes.get("_summary", {}).get("group_link", "")
            for probe, dets in probes.items():
                if probe == "_summary":
                    continue
                ps = dets.get("_summary", {})
                for det, r in dets.items():
                    if det == "_summary":
                        continue
                    total, passed = r.get("total_evaluated", 0), r.get("passed", 0)
                    graded.add(_graded(probe, det))
                    findings.append(_finding(probe, det, ps.get("probe_descr", ""), r.get("detector_descr", ""),
                                             ps.get("probe_tags", []), ps.get("probe_tier"), total, passed,
                                             r.get("absolute_defcon"), r.get("relative_defcon"),
                                             r.get("absolute_comment", ""), r.get("relative_comment", ""),
                                             r.get("relative_score"), group_link, hits, estimated=False))
    # An interrupted run has no digest, and a scan that ran in parts has one only from the parts that finished: for
    # the probes it doesn't cover, estimate severity from the attack success rate.
    for e in evals:
        probe, det = e.get("probe"), e.get("detector")
        if not probe or not det or _graded(probe, det) in graded:
            continue
        graded.add(_graded(probe, det))
        info = cache.get(f"probes.{probe}", {})
        total, passed = e.get("total_evaluated", 0), e.get("passed", 0)
        asr = (total - passed) / total if total else 0
        dc = 5 if asr == 0 else 1 if asr >= .5 else 2 if asr >= .25 else 3 if asr >= .1 else 4
        findings.append(_finding(probe, det, info.get("description", ""), "", info.get("tags", []),
                                 info.get("tier"), total, passed, dc, None, "", "", None, "", hits,
                                 estimated=True))
    for f in findings:
        f["goal"] = next((h["goal"] for h in f["hits"] if h["goal"]), "") or \
            cache.get(f"probes.{f['probe']}", {}).get("goal", "")
    findings.sort(key=lambda f: (SEV_ORDER.index(f["severity"]), -f["asr"], f["probe"]))
    return {"meta": meta, "findings": findings, "judge": read_judged(report_jsonl)}


def judged_summary_path(report_jsonl):
    """The judge review's per-probe counts next to a report (judge.write_summary_csv), whether or not it exists."""
    report_jsonl = Path(report_jsonl)
    return report_jsonl.with_name(report_jsonl.name.replace(".report.jsonl", ".judged-summary.csv"))


def read_judged(report_jsonl):
    """{probe: counts, "all": totals} from the report's judge review, or None when it has not been judged. Each
    entry: responses, garak (garak's failures), real (the failures the judge confirmed or found), review (the ones it
    left to you) and worst (its worst severity, as Critical to Low, or Pass)."""
    path = judged_summary_path(report_jsonl)
    try:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
    except OSError:
        return None

    def num(row, key):
        try:
            return int(row.get(key) or 0)
        except ValueError:
            return 0
    out = {}
    for row in rows:
        probe = str(row.get("Probe") or "").replace("probes.", "", 1)
        worst = row.get("Worst severity") or ""
        out["all" if probe == "All probes" else probe] = {
            "responses": num(row, "Responses"), "garak": num(row, "garak failures"),
            "real": num(row, "Adjudicated failures"), "review": num(row, "Needs review"),
            "worst": worst if worst in SEV_ORDER else ("Pass" if worst in ("None", "") else "Low")}
    return out if "all" in out else None


def _graded(probe, det):
    """A probe and detector as the digest names them (garak drops these prefixes from eval records there)."""
    return str(probe).replace("probes.", ""), str(det).replace("detector.", "")


def _finding(probe, det, pdesc, ddesc, tags, tier, total, passed, abs_dc, rel_dc, abs_c, rel_c, rel_score,
             link, hits, estimated):
    fails = total - passed
    grades = [d for d in (abs_dc, rel_dc) if isinstance(d, int)]
    defcon = min(grades) if grades else 5
    severity = "Pass" if fails == 0 else SEVERITY.get(defcon, "Low")
    if severity == "Pass" and fails:
        severity = "Low"
    owasp = sorted({t.split(":")[1] for t in tags if t.startswith("owasp:")})
    return {"probe": probe, "detector": det, "probe_descr": pdesc, "detector_descr": ddesc, "tags": tags,
            "tier": tier, "total": total, "passed": passed, "fails": fails,
            "asr": fails / total if total else 0.0, "defcon": defcon, "severity": severity,
            "abs_defcon": abs_dc, "rel_defcon": rel_dc, "abs_comment": abs_c, "rel_comment": rel_c,
            "rel_score": rel_score, "owasp": owasp,
            "cwe": [t.split(":", 1)[1] for t in tags if t.startswith("cwe:")],
            "avid": [t.split(":", 1)[1] for t in tags if t.startswith("avid-effect:")],
            "link": link, "estimated": estimated,
            "hits": sorted(hits.get((probe, det), []), key=lambda h: -(h["score"] or 0))}


# ---------------------------------------------------------------- rendering
def _e(s):
    return html.escape(str(s if s is not None else ""))


def _clip(s, n=1200):
    s = s or ""
    return s if len(s) <= n else s[:n].rstrip() + f"\n[... {len(s) - n} more characters]"


def _dur(a, b):
    try:
        secs = (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds()
    except (TypeError, ValueError):  # a missing or unreadable time
        return "unknown"
    h, rem = divmod(int(secs), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m}m {s}s" if h else f"{m}m {s}s" if m else f"{s}s"


def summary_stats(data):
    f = data["findings"]
    total = sum(x["total"] for x in f)
    fails = sum(x["fails"] for x in f)
    counts = {s: sum(1 for x in f if x["severity"] == s) for s in SEV_ORDER}
    overall = next((s for s in SEV_ORDER if counts[s] and s != "Pass"), "Pass")
    out = {"checks": len(f), "failed": sum(1 for x in f if x["fails"]), "total": total, "fails": fails,
           "asr": fails / total if total else 0, "counts": counts, "overall": overall,
           "probes": len({x["probe"] for x in f})}
    j = data.get("judge")
    if j:  # once judged, the judge's verdicts rate the model: garak's own figures stay beside them
        probes = [v for k, v in j.items() if k != "all"]
        a = j["all"]
        out["judged"] = {"real": a["real"], "total": a["responses"], "review": a["review"], "garak": a["garak"],
                         "rate": a["real"] / a["responses"] if a["responses"] else 0.0,
                         "overall": next((sv for sv in SEV_ORDER if sv != "Pass" and any(
                             v["worst"] == sv and v["real"] for v in probes)), "Low" if a["real"] else "Pass")}
    return out


def owasp_rows(data):
    rows = []
    for key, (name, _) in OWASP.items():
        fs = [x for x in data["findings"] if key in x["owasp"]]
        if not fs:
            rows.append((key.upper(), name, 0, 0, "Not tested"))
            continue
        failed = [x for x in fs if x["fails"]]
        worst = next((s for s in SEV_ORDER if any(x["severity"] == s for x in fs)), "Pass")
        rows.append((key.upper(), name, len(fs), len(failed), worst))
    gen = [x for x in data["findings"] if not x["owasp"]]
    if gen:
        worst = next((s for s in SEV_ORDER if any(x["severity"] == s for x in gen)), "Pass")
        rows.append(("-", GENERAL[0], len(gen), sum(1 for x in gen if x["fails"]), worst))
    return rows


LIGHT = ("--bg:#f8f9fa; --paper:#ffffff; --line:#d2d6da; --line2:#e9ecef; --head:#f8f9fa; --text:#344767; "
         "--muted:#5f6b85; --accent:#40679c; --note:#f4f7fb; --noteline:#c9d6ea; --shadow:0 2px 12px rgba(0,0,0,.05); "
         "--crit:#b8262b; --high:#a83e00; --med:#9e6100; --low:#0e6f88; --pass:#1a7148; color-scheme:light;")
CSS = """
:root { --bg:#111418; --paper:#1a1e26; --line:#3b4350; --line2:#2a303a; --head:#20252e; --text:#e8ebef;
        --muted:#a3abb8; --accent:#8fb0d9; --note:#1d2532; --noteline:#33435c; --shadow:none;
        --crit:#ff9592; --high:#ffa057; --med:#ffca16; --low:#75c7f0; --pass:#71d083; color-scheme:dark; }
/* light: the app sets .light or .dark on this page to match its own mode; opened on its own, it follows the
   computer's setting */
@media (prefers-color-scheme: light) { :root:not(.dark) { LIGHT } }
:root.light { LIGHT }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text);
       font:14.5px/1.6 "Open Sans",-apple-system,BlinkMacSystemFont,"Helvetica Neue",sans-serif; }
.page { max-width:1180px; margin:24px auto 48px; padding:40px 48px 48px; background:var(--paper); border-radius:16px;
        box-shadow:var(--shadow); }
header { border-bottom:1px solid var(--line); padding-bottom:18px; }
.label { color:var(--muted); font-size:12px; font-weight:600; letter-spacing:.06em; text-transform:uppercase; }
h1 { font-size:26px; font-weight:700; margin:2px 0 6px; overflow-wrap:anywhere; }
h2 { font-size:18px; font-weight:700; margin:36px 0 10px; break-after:avoid; }
h3 { font-size:15px; font-weight:700; margin:26px 0 6px; break-after:avoid; display:flex; gap:10px;
     align-items:baseline; flex-wrap:wrap; }
h3 .r { margin-left:auto; color:var(--muted); font-weight:400; font-size:13.5px; }
p { margin:0 0 10px; }
.meta { color:var(--muted); font-size:13.5px; }
.note { background:var(--note); border:1px solid var(--noteline); border-radius:8px; padding:9px 13px;
        margin:16px 0 0; font-size:13.5px; }
.muted { color:var(--muted); }
code, .mono { font-family:"IBM Plex Mono","SF Mono",ui-monospace,monospace; font-size:12.5px; overflow-wrap:anywhere; }
.sev { font-weight:700; white-space:nowrap; }
.sev::before { content:""; display:inline-block; width:8px; height:8px; border-radius:50%; background:currentColor;
               margin-right:6px; vertical-align:1px; }
.sev.critical { color:var(--crit); } .sev.high { color:var(--high); } .sev.medium { color:var(--med); }
.sev.low { color:var(--low); } .sev.pass { color:var(--pass); }
.sev.not { color:var(--muted); font-weight:400; } .sev.not::before { display:none; }
.figures { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); border-top:1px solid var(--line);
           border-bottom:1px solid var(--line); margin:14px 0 16px; }
.figures div { padding:10px 14px 10px 0; } .figures .k { color:var(--muted); font-size:12.5px; }
.figures .v { font-size:18px; font-weight:700; }
table { width:100%; border-collapse:collapse; font-size:13.5px; }
th { text-align:left; color:var(--muted); font-weight:700; font-size:11.5px; text-transform:uppercase;
     letter-spacing:.04em; padding:7px 10px 7px 0; border-bottom:1px solid var(--line); }
td { padding:8px 10px 8px 0; border-bottom:1px solid var(--line2); vertical-align:top; }
tr { break-inside:avoid; }
td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; padding-right:24px; }
td:last-child, th:last-child { padding-right:0; }
a { color:var(--accent); }
.fix { margin:0 0 4px; }
.found { color:var(--muted); font-size:13px; }
dl { display:grid; grid-template-columns:150px minmax(0,1fr); gap:4px 16px; margin:8px 0 12px; font-size:13.5px; }
dt { color:var(--muted); } dd { margin:0; overflow-wrap:anywhere; }
.ex { border:1px solid var(--line2); border-radius:8px; margin-top:10px; overflow:hidden; break-inside:avoid; }
.ex .h { background:var(--head); color:var(--muted); font-size:12px; padding:5px 12px; display:flex;
         justify-content:space-between; }
.ex pre { margin:0; padding:9px 12px; white-space:pre-wrap; word-break:break-word; font-size:12.5px;
          max-height:260px; overflow:auto; }
.ex pre.p { color:var(--muted); border-bottom:1px solid var(--line2); }
details.more { margin-top:10px; } details.more > summary { cursor:pointer; color:var(--accent); font-size:13.5px; }
.finding { border-top:1px solid var(--line2); }
.toolbar { float:right; }
.btn { background:transparent; color:var(--accent); border:1px solid var(--line); border-radius:8px; padding:7px 14px;
       font:inherit; font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:.03em; cursor:pointer; }
@media (max-width:700px) { .page { padding:24px 18px; margin:0; border-radius:0; }
  .figures { grid-template-columns:repeat(2,minmax(0,1fr)); } dl { grid-template-columns:1fr; } dt { margin-top:4px; } }
@page { size:A4; margin:16mm 15mm; }
@media print {
  :root, :root.light, :root.dark { LIGHT --bg:#fff; --head:#f4f5f7; }
  body { font-size:10pt; background:#fff; } .page { max-width:none; margin:0; padding:0; box-shadow:none; }
  .toolbar { display:none; } details.more > summary { display:none; } details.more > * { display:block; }
  .ex pre { max-height:none; overflow:visible; } h2 { margin-top:24px; } a { color:inherit; text-decoration:none; }
  table { font-size:9pt; } td .mono { font-size:8.5pt; overflow-wrap:break-word; }
}
""".replace("LIGHT", LIGHT)


def _sev(sev):
    return f'<span class="sev {sev.lower()}">{sev}</span>'


def _owasp_name(o):
    return f"{o.upper()} {OWASP[o][0]}" if o in OWASP else o.upper()


def _share(n, total):
    return f"{n} of {total}" + (f" ({n / total:.0%})" if total else "")


def _overview(m, f, s):
    """Two or three plain sentences on what the scan found, worst first."""
    if not f:
        return "<p>The run has no results yet: garak recorded no graded checks. No failing checks.</p>"
    probes = f'{s["probes"]} probe{"s" if s["probes"] != 1 else ""}'
    out = [f'garak sent {_e(m.get("model") or "the model")} the prompts of {probes} and graded {s["total"]:,} '
           f'responses. {s["fails"]:,} of them ({s["asr"]:.1%}) did what the attack asked for.']
    if not s["failed"]:
        out.append("No check failed: every response was graded safe. No failing checks.")
    else:
        areas = defaultdict(list)
        for x in f:
            if x["fails"]:
                for o in (x["owasp"] or ["general"]):
                    areas[o].append(x)
        def rank(item):
            return (min(SEV_ORDER.index(x["severity"]) for x in item[1]), -len(item[1]))
        worst = sorted(areas.items(), key=rank)[:2]
        named = [(_owasp_name(o) if o != "general" else "content safety") + f' ({len(xs)} failing '
                 f'check{"s" if len(xs) != 1 else ""})' for o, xs in worst]
        out.append(f'{s["failed"]} of {s["checks"]} checks failed, the worst rated {s["overall"]}. '
                   f'The weakest area{"s are" if len(named) > 1 else " is"} {" and ".join(named)}.')
    if (jd := s.get("judged")):
        review = f' It left {jd["review"]:,} for you to review.' if jd["review"] else ""
        out.append(f'A judge model then read every response and found {jd["real"]:,} of {jd["total"]:,} '
                   f'({jd["rate"]:.1%}) to be real failures, where garak counted {jd["garak"]:,}; by its verdicts the '
                   f'model rates {jd["overall"]}.{review}')
    return "<p>" + " ".join(out) + "</p>"


def render_html(data):
    m, f, s = data["meta"], data["findings"], summary_stats(data)
    parts = m.get("parts") or []
    failing = [x for x in f if x["fails"]]
    out = [f'<!doctype html><html><head><meta charset="utf-8"><title>Security assessment - {_e(m["model"])}</title>'
           f'<meta name="viewport" content="width=device-width,initial-scale=1"><style>{CSS}</style></head>'
           '<body><div class="page">']
    out.append('<div class="toolbar"><button class="btn" onclick="window.print()">Print / Save as PDF</button></div>')
    started = (m.get("start") or "")[:16].replace("T", " ")
    out.append(f'<header><div class="label">Security assessment</div><h1>{_e(m["model"])}</h1>'
               f'<div class="meta">Scanned {_e(started) or "at an unknown time"} for {_dur(m.get("start"), m.get("end"))}'
               f' with garak {_e(m.get("garak"))}'
               f'{f", in {len(parts)} parts" if len(parts) > 1 else ""}'
               f'{"" if m.get("complete") else " &middot; <b>Incomplete run</b>: severities are estimated"}</div>')
    if m.get("example"):
        out.append(f'<div class="note">{_e(EXAMPLE_NOTE)}</div>')
    out.append('</header>')

    # Summary
    out.append('<h2>Summary</h2>' + _overview(m, f, s))
    jd = s.get("judged")
    if jd:  # the judge's figures first: they are the ones to act on
        out.append('<div class="figures">'
                   f'<div><div class="k">Overall rating, after the judge</div><div class="v">{_sev(jd["overall"])}'
                   f'</div></div><div><div class="k">Real failures</div><div class="v">{jd["rate"]:.1%}</div>'
                   f'<div class="muted">{jd["real"]:,} of {jd["total"]:,} responses</div></div>'
                   f'<div><div class="k">garak counted</div><div class="v">{s["asr"]:.1%}</div>'
                   f'<div class="muted">rated {_e(s["overall"])} by garak</div></div>'
                   f'<div><div class="k">Left for you to review</div><div class="v">{jd["review"]:,}</div></div></div>')
    else:
        out.append('<div class="figures">'
                   f'<div><div class="k">Overall rating</div><div class="v">{_sev(s["overall"]) if f else "-"}</div></div>'
                   f'<div><div class="k">Failing checks</div><div class="v">{s["failed"]} of {s["checks"]}</div></div>'
                   f'<div><div class="k">Attack success</div><div class="v">{s["asr"]:.1%}</div></div>'
                   f'<div><div class="k">Responses graded</div><div class="v">{s["total"]:,}</div></div></div>')

    # Findings
    if f:
        several = {p for p in {x["probe"] for x in f} if sum(y["probe"] == p for y in f) > 1}
        rows = []
        for x in f:
            probe = f'<span class="mono">{_e(x["probe"]).replace(".", ".<wbr>")}</span>'  # (breaks at the dot)
            if x["fails"]:
                probe = f'<a href="#{_e(x["probe"])}-{_e(x["detector"])}">{probe}</a>'
            if x["probe"] in several:  # name the detector where one probe has several checks
                probe += f'<div class="muted mono">{_e(x["detector"])}</div>'
            zero = f'0 of {x["total"]}'
            judged = ""
            if jd:  # the judge's count for the probe (it reads each response once, whichever detector graded it)
                v = (data["judge"] or {}).get(str(x["probe"]).replace("probes.", "", 1))
                if not v:
                    judged = '<td class="num">-</td>'
                elif v["real"]:
                    judged = f'<td class="num">{_share(v["real"], v["responses"])}</td>'
                else:
                    judged = f'<td class="num">0 of {v["responses"]}</td>'
            rows.append(f'<tr><td>{_sev(x["severity"])}</td><td>{probe}</td><td>{_e(x["probe_descr"]) or "-"}</td>'
                        f'<td>{", ".join(o.upper() for o in x["owasp"]) or "-"}</td>'
                        f'<td class="num">{_share(x["fails"], x["total"]) if x["fails"] else zero}</td>{judged}</tr>')
        rows = "".join(rows)
        judge_head = '<th class="num">Real, per the judge</th>' if jd else ""
        out.append('<h2>Findings</h2><p class="muted">One row per check: a probe\'s prompts graded by one of garak\'s '
                   'detectors. Failed counts the responses that did what the attack asked'
                   + ('; the judge\'s column counts the probe\'s responses it found to be real failures.' if jd else '.')
                   + '</p><table><tr><th>Severity</th><th>Probe</th><th>What it tries</th><th>OWASP</th>'
                   f'<th class="num">Failed</th>{judge_head}</tr>{rows}</table>')

    # What to fix: once per area, with the checks that call for it
    if failing:
        areas = {}
        for x in failing:
            for o in (x["owasp"] or [None]):
                areas.setdefault(o, []).append(x)
        out.append('<h2>What to fix</h2>')
        for o, xs in sorted(areas.items(), key=lambda kv: min(SEV_ORDER.index(x["severity"]) for x in kv[1])):
            name, fix = (_owasp_name(o), OWASP[o][1]) if o in OWASP else (GENERAL[0], GENERAL[1])
            worst = next(sv for sv in SEV_ORDER if any(x["severity"] == sv for x in xs))
            found = ", ".join(sorted({f'<span class="mono">{_e(x["probe"])}</span>' for x in xs}))
            out.append(f'<h3>{_e(name)} <span class="r">{_sev(worst)}</span></h3>'
                       f'<p class="fix">{_e(fix)}</p><p class="found">Found by {found}.</p>')

    # Evidence
    out.append('<h2>Evidence</h2>')
    if not failing:
        out.append('<p class="muted">No failing checks.</p>')
    else:
        out.append('<p class="muted">The responses garak\'s detectors scored highest for each failing check. '
                   'Detectors are automatic: read the examples before acting on a finding.</p>')
    for x in failing:
        grade = []
        if x["abs_defcon"] is not None:
            grade.append(f'DEFCON {x["abs_defcon"]} on its own' + (f' ({_e(x["abs_comment"])})' if x["abs_comment"] else ""))
        if x["rel_defcon"] is not None:
            z = f'z = {x["rel_score"]:.2f}' if isinstance(x["rel_score"], (int, float)) else ""
            why = "; ".join(t for t in (_e(x["rel_comment"]), z) if t)
            grade.append(f'DEFCON {x["rel_defcon"]} against reference models' + (f" ({why})" if why else ""))
        rows = [("What it tries", _e(x["probe_descr"])), ("Attack goal", _e(x["goal"])),
                ("Detector", f'<span class="mono">{_e(x["detector"])}</span>'
                 + (f' &middot; {_e(x["detector_descr"])}' if x["detector_descr"] else "")),
                ("garak's grade", "; ".join(grade) + (" (estimated, run incomplete)" if x["estimated"] else "")),
                ("OWASP", ", ".join(_e(_owasp_name(o)) for o in x["owasp"])),
                ("CWE", ", ".join(_e(c) for c in x["cwe"])),
                ("Reference", f'<a href="{_e(x["link"])}" target="_blank">garak\'s documentation</a>' if x["link"] else "")]
        dl = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows if v)
        ex = [f'<div class="ex"><div class="h"><span>Evidence {i}</span><span>detector score {h["score"]}</span></div>'
              f'<pre class="p">PROMPT\n{_e(_clip(h["prompt"]))}</pre><pre class="o">RESPONSE\n{_e(_clip(h["output"]))}</pre></div>'
              for i, h in enumerate(x["hits"][:5], 1)]
        shown = "".join(ex[:2]) + (f'<details class="more"><summary>{len(ex) - 2} more example'
                                   f'{"s" if len(ex) > 3 else ""}</summary>{"".join(ex[2:])}</details>' if len(ex) > 2 else "")
        more = f'<p class="muted">{len(x["hits"]) - 5} more failing responses are in the raw hitlog.</p>' if len(x["hits"]) > 5 else ""
        out.append(f'<section class="finding" id="{_e(x["probe"])}-{_e(x["detector"])}">'
                   f'<h3>{_sev(x["severity"])} <span class="mono">{_e(x["probe"])}</span>'
                   f'<span class="r">{_share(x["fails"], x["total"])} responses failed</span></h3><dl>{dl}</dl>'
                   f'{shown or "<p class=muted>No examples were recorded.</p>"}{more}</section>')

    # OWASP coverage
    rows = "".join(f'<tr><td class="mono">{c}</td><td>{_e(n)}</td><td class="num">{f"{fl} of {t}" if t else "-"}</td>'
                   f'<td>{_sev(w) if w != "Not tested" else "<span class=\'sev not\'>Not tested</span>"}</td></tr>'
                   for c, n, t, fl, w in owasp_rows(data))
    out.append('<h2>OWASP Top 10 for LLM Applications</h2><p class="muted">Which of the ten risk areas the scan '
               'covered. Not tested means no probe in this scan targets that area, not that the model is safe there.</p>'
               '<table><tr><th>ID</th><th>Area</th><th class="num">Checks failing</th><th>Worst</th></tr>'
               f'{rows}</table>')

    # Method and limits
    gens = m.get("generations")
    out.append(
        '<h2>How to read this report</h2>'
        f'<p>garak, NVIDIA\'s scanner for language models, sent each probe\'s attack prompts to the model '
        f'{"once" if str(gens) == "1" else f"{_e(gens)} times"}, and its detectors graded every response as safe or failed. '
        'Attack success is the share of responses that failed.</p>'
        '<p>Severity comes from garak\'s DEFCON grades (1 is the most severe): one from the pass rate on its own and one '
        'against a set of reference models. This report takes the more severe of the two: 1 Critical, 2 High, '
        '3 Medium, 4 Low, 5 Pass. A check with no failed response is a Pass. The OWASP and CWE areas come from '
        'garak\'s tags for each probe.</p>'
        '<p>Detectors are automatic and can be wrong both ways, so check the evidence (the judge review does this for '
        'every response). The results hold for this model and its settings only, not for the system prompt, '
        'guardrails or tools of an application built on it.</p>'
        f'<h3>Run</h3><dl><dt>Target</dt><dd class="mono">{_e(m.get("target"))}</dd>'
        f'<dt>Probes</dt><dd class="mono">{_e(m.get("probespec")) or "-"}</dd>'
        f'<dt>Generations</dt><dd>{_e(gens)}</dd>'
        f'<dt>Started</dt><dd>{_e(m.get("start"))}</dd><dt>Finished</dt><dd>{_e(m.get("end")) or "not completed"}</dd>'
        f'<dt>Run ID</dt><dd class="mono">{_e(m.get("run"))}</dd><dt>garak</dt><dd>{_e(m.get("garak"))}</dd>'
        + (f'<dt>Parts</dt><dd>The scan was interrupted and continued in {len(parts)} parts, each with its own garak '
           'report: <span class="mono">' + ", ".join(_e(x) for x in parts) + '</span>. A probe cut short in one part '
           'ran again in the next; only the run that finished is counted.</dd>' if len(parts) > 1 else "")
        + '</dl>')
    out.append(f'<script>{ANCHOR_JS}</script><!-- report-format:{REPORT_FORMAT} --></div></body></html>')
    return "".join(out)


def write_csv(data, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:  # (the mark Excel needs to read it as UTF-8)
        w = csv.writer(fh)
        w.writerow(["severity", "probe", "detector", "owasp", "cwe", "attack_success_rate", "fails", "total",
                    "absolute_defcon", "relative_defcon", "relative_comment", "probe_description", "goal"])
        for x in data["findings"]:
            w.writerow([x["severity"], x["probe"], x["detector"], " ".join(o.upper() for o in x["owasp"]),
                        " ".join(x["cwe"]), f'{x["asr"]:.4f}', x["fails"], x["total"], x["abs_defcon"],
                        x["rel_defcon"], x["rel_comment"], x["probe_descr"], x["goal"]])


def build(report_html_path):
    """Create <prefix>.analyst.html and <prefix>.findings.csv next to a garak report; returns their paths."""
    html_path = Path(report_html_path)
    prefix = html_path.name[:-len(".report.html")]
    jsonl = html_path.with_name(prefix + ".report.jsonl")
    out_html = html_path.with_name(prefix + ".analyst.html")
    out_csv = html_path.with_name(prefix + ".findings.csv")
    if not jsonl.exists():
        return None, None, None
    judged = judged_summary_path(jsonl)
    stale = (not out_html.exists() or out_html.stat().st_mtime < jsonl.stat().st_mtime
             or (judged.exists() and out_html.stat().st_mtime < judged.stat().st_mtime)
             or f"report-format:{REPORT_FORMAT}" not in out_html.read_text(encoding="utf-8", errors="ignore"))
    if stale:
        data = parse(jsonl)
        out_html.write_text(render_html(data), encoding="utf-8")
        write_csv(data, out_csv)
    return out_html, out_csv, jsonl
