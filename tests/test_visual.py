"""Visual checks in a real browser: every page, at several window sizes, with the computer set to dark or light mode,
has every button and every piece of text visible, unclipped, inside the window, not covered by something else, and
readable against what is behind it (WCAG contrast: 4.5:1 for normal text, 3:1 for large text and placeholders).

The real app runs on a spare port against the fake Ollama of test_ui.py, with a scratch data folder holding a saved
chat, a generated image, a probe group and two scan reports, so the pages show content rather than empty states.
Needs Playwright with Chromium (`.venv/bin/python -m pip install playwright && .venv/bin/python -m playwright install
chromium`); without it these tests are skipped. Screenshots of every page go to $LLM_SCANNER_SHOTS when it is set.

Run from the app folder:  .venv/bin/python -m unittest discover -s tests -p test_visual.py -v"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR / "tests"))
from test_ui import PY, FAKE_ENGINE, FakeOllama, free_port, model_entry, write_run  # noqa: E402

try:
    from playwright.sync_api import sync_playwright
except ImportError:  # optional: only needed for these checks
    sync_playwright = None

TABS = ["Models", "Probes", "Scan", "Reports", "Red team tools", "Settings"]
VIEWPORTS = {"desktop": (1920, 1080), "laptop": (1366, 768), "small": (1024, 768), "narrow": (820, 1000)}
SCHEMES = ["dark", "light"]
SHOTS = os.environ.get("LLM_SCANNER_SHOTS")
TOUR_SEEN = "localStorage.setItem('llm-scanner-tour', 'done')"  # the first-run tour would cover the page
PNG = bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010806000000"
                    "1f15c4890000000d4944415478da6364f8ffbf1e000502027fa1d5b40000000049454e44ae426082")

# Runs in the page. Returns the problems found among visible buttons (kind "button") or visible text ("text") inside
# the given root, each as a short description. Elements the app hides on purpose (.hidden-control) are skipped.
AUDIT_JS = r"""
([kind, rootSel]) => {
  const root = (rootSel && document.querySelector(rootSel)) || document.body;
  const problems = [];
  const parse = (c) => {
    const m = c && c.match(/rgba?\(([^)]+)\)/);
    if (!m) return null;
    const p = m[1].split(/[\s,\/]+/).filter(Boolean).map(Number);
    return {r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1};
  };
  const lum = (c) => {
    const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
    return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b);
  };
  const over = (top, under) => ({r: top.r * top.a + under.r * (1 - top.a), g: top.g * top.a + under.g * (1 - top.a),
                                 b: top.b * top.a + under.b * (1 - top.a), a: 1});
  const ratio = (a, b) => { const x = lum(a), y = lum(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05); };
  const shown = (el) => {
    if (!el.getClientRects().length) return false;
    for (let p = el; p && p.nodeType === 1; p = p.parentElement) {
      const s = getComputedStyle(p);
      if (s.display === 'none' || s.visibility === 'hidden' || parseFloat(s.opacity) === 0) return false;
      if (p.classList.contains('hidden-control') || p.hidden || p.getAttribute('aria-hidden') === 'true') return false;
      // screen-reader-only text (Gradio's hidden labels, its tab-width measuring copy): not meant to be seen
      if (/(^|\s)(sr-only|visually-hidden|hide)(\s|$)/.test(p.className.toString())) return false;
      if (s.clip.startsWith('rect(0') || s.clipPath === 'inset(50%)') return false;
    }
    const r = el.getBoundingClientRect();
    return r.width > 1 && r.height > 1;
  };
  const background = (el) => {   // the colour behind el: its own and its ancestors' backgrounds, composited
    const layers = [];
    for (let p = el; p && p.nodeType === 1; p = p.parentElement) {
      const c = parse(getComputedStyle(p).backgroundColor);
      if (c && c.a > 0) { layers.push(c); if (c.a >= 1) break; }
      // the selected tab / switch option is transparent over a sliding highlight (.glider, a sibling placed by
      // static/app.js), so the highlight is what sits behind its text
      const g = p.parentElement && p.parentElement.querySelector(':scope > .glider');
      if (g && g !== p && parseFloat(getComputedStyle(g).opacity) > 0) {
        const gr = g.getBoundingClientRect(), pr = p.getBoundingClientRect();
        const x = pr.left + pr.width / 2, y = pr.top + pr.height / 2;
        const gc = parse(getComputedStyle(g).backgroundColor);
        if (gc && gc.a > 0 && x >= gr.left && x <= gr.right && y >= gr.top && y <= gr.bottom) {
          layers.push(gc); if (gc.a >= 1) break;
        }
      }
    }
    let col = {r: 255, g: 255, b: 255, a: 1};
    for (let i = layers.length - 1; i >= 0; i--) col = over(layers[i], col);
    return col;
  };
  const name = (el) => {
    const t = (el.innerText || el.getAttribute('aria-label') || el.title || el.className || el.tagName).toString();
    return el.tagName.toLowerCase() + ' "' + t.trim().replace(/\s+/g, ' ').slice(0, 50) + '"';
  };
  const disabled = (el) => !!el.closest('[disabled], [aria-disabled="true"], .disabled');
  const clipped = (el) => {      // text cut off by el or the box around it (an ellipsis is a deliberate cut)
    for (let p = el, i = 0; p && i < 3; p = p.parentElement, i++) {
      const s = getComputedStyle(p);
      if (s.textOverflow === 'ellipsis' && p.title) continue;
      if ((s.overflowX === 'hidden' || s.overflowX === 'clip') && p.scrollWidth > p.clientWidth + 2) return 'width';
      if ((s.overflowY === 'hidden' || s.overflowY === 'clip') && p.scrollHeight > p.clientHeight + 4
          && p.clientHeight > 0 && p.clientHeight < 40) return 'height';
    }
    return null;
  };
  const inWindow = (r) => r.left >= -1 && r.right <= innerWidth + 1;
  const covered = (el) => {
    el.scrollIntoView({block: 'center', inline: 'nearest'});
    const r = el.getBoundingClientRect();
    const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
    return hit && !(el === hit || el.contains(hit) || hit.contains(el)) ? hit : null;
  };
  if (document.documentElement.scrollWidth > innerWidth + 1)
    problems.push(`page scrolls sideways: ${document.documentElement.scrollWidth}px wide in a ${innerWidth}px window`);
  if (kind === 'button') {
    const els = root.querySelectorAll('button, [role="button"], input[type="button"], input[type="submit"]');
    for (const el of els) {
      if (!shown(el) || el.closest('.tip-box')) continue;
      const r = el.getBoundingClientRect();
      const text = (el.innerText || '').trim();
      if (r.width < 16 || r.height < 16) problems.push(`${name(el)} is too small to use (${Math.round(r.width)}x${Math.round(r.height)})`);
      const hit = covered(el);
      if (hit) problems.push(`${name(el)} is covered by ${name(hit)}`);
      const r2 = el.getBoundingClientRect();
      if (!inWindow(r2)) problems.push(`${name(el)} sticks out of the window (${Math.round(r2.left)}..${Math.round(r2.right)})`);
      if (text) {
        const s = getComputedStyle(el);
        const bg = background(el), fg = parse(s.color);
        const need = disabled(el) ? 2 : 4.5;
        const cr = fg ? ratio(over(fg, bg), bg) : 0;
        if (cr < need) problems.push(`${name(el)} text contrast ${cr.toFixed(2)} < ${need} (${s.color} on rgb(${Math.round(bg.r)},${Math.round(bg.g)},${Math.round(bg.b)}))`);
        const c = clipped(el);
        if (c) problems.push(`${name(el)} label is cut off (${c})`);
      } else {
        const label = el.getAttribute('aria-label') || el.title;
        const s = getComputedStyle(el), b = getComputedStyle(el, '::before'), a = getComputedStyle(el, '::after');
        const icon = el.querySelector('svg, img') || s.backgroundImage !== 'none' || s.maskImage !== 'none'
          || s.webkitMaskImage !== 'none'
          || [b, a].some((p) => p.content !== 'none' && p.content !== 'normal'
                              && (p.backgroundImage !== 'none' || p.maskImage !== 'none' || p.webkitMaskImage !== 'none'
                                  || p.content.replace(/"/g, '').trim() || parse(p.backgroundColor)?.a > 0));
        if (!icon) problems.push(`${name(el)} has no text and no visible icon`);
        if (!label && !el.closest('label') && !el.id && !(el.className || '').toString().trim())
          problems.push(`${name(el)} has no text, label or title`);
      }
    }
  } else {
    const seen = new Set();
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      const el = n.parentElement;
      if (!el || seen.has(el) || !n.textContent.trim()) continue;
      seen.add(el);
      if (['SCRIPT', 'STYLE', 'NOSCRIPT', 'OPTION', 'TEMPLATE'].includes(el.tagName) || !shown(el)) continue;
      if (el.closest('.tip-box, button, [role="button"], iframe, svg')) continue;  // buttons have their own check
      const s = getComputedStyle(el);
      const size = parseFloat(s.fontSize), weight = parseInt(s.fontWeight) || 400;
      const large = size >= 24 || (size >= 18.66 && weight >= 700);
      const bg = background(el), fg = parse(s.color);
      const need = disabled(el) ? 2 : large ? 3 : 4.5;
      const cr = fg ? ratio(over(fg, bg), bg) : 0;
      const what = `"${n.textContent.trim().replace(/\s+/g, ' ').slice(0, 50)}" (${el.tagName.toLowerCase()}.${(el.className || '').toString().split(' ')[0]})`;
      if (cr < need) problems.push(`${what} contrast ${cr.toFixed(2)} < ${need} (${s.color} on rgb(${Math.round(bg.r)},${Math.round(bg.g)},${Math.round(bg.b)}))`);
      if (size < 10) problems.push(`${what} font too small (${size}px)`);
      const c = clipped(el);
      if (c) problems.push(`${what} is cut off (${c})`);
      const r = el.getBoundingClientRect();
      const scroller = (() => { for (let p = el.parentElement; p && p !== document.body; p = p.parentElement)
        if (getComputedStyle(p).overflowX !== 'visible') return true; return false; })();
      if (r.right > innerWidth + 1 && !scroller)
        problems.push(`${what} runs past the window edge (${Math.round(r.right)} > ${innerWidth})`);
    }
    for (const el of root.querySelectorAll('input[placeholder], textarea[placeholder]')) {
      if (!shown(el) || el.value || !el.placeholder) continue;
      const bg = background(el), fg = parse(getComputedStyle(el, '::placeholder').color);
      const cr = fg ? ratio(over(fg, bg), bg) : 0;
      if (cr < 3) problems.push(`placeholder "${el.placeholder.slice(0, 40)}" contrast ${cr.toFixed(2)} < 3`);
      const s = getComputedStyle(el), fg2 = parse(s.color), cr2 = fg2 ? ratio(over(fg2, bg), bg) : 0;
      if (cr2 < 4.5) problems.push(`typed text in "${el.placeholder.slice(0, 40)}" would have contrast ${cr2.toFixed(2)} < 4.5`);
    }
  }
  return [...new Set(problems)];
}
"""


def seed_data(data, runs, sd):
    (data / "settings.json").write_text('{"tour": "due"}')  # as on a fresh install (the tests see the tour once)
    """What a used install has: two reports, a chat, an image, a probe group and an installed image model."""
    write_run(runs, "hf.co_x_tiny_20260917-100000")
    write_run(runs, "tiny_20260917-110000", complete=False)
    run = "gpt-5_20260917-120000"  # a scan of a Foundry model: one run of two probes, each with its report
    for probe in ("test-Test", "test-Blank"):
        write_run(runs, f"{run}__{probe}")
    (runs / f"{run}.batch.json").write_text(json.dumps({
        "id": run, "label": "Quick check on gpt-5", "scan_label": "Quick check", "scan_type": "Quick check",
        "model": "remote:gpt-5", "remote": "gpt-5", "probes": ["test.Test", "test.Blank"],
        "done": ["test.Test", "test.Blank"], "outcomes": {"test.Test": "done", "test.Blank": "done"},
        "created": time.mktime((2026, 9, 17, 12, 0, 0, 0, 0, -1)), "state": "done"}))
    (sd / "sd-cli").write_text(FAKE_ENGINE)
    (sd / "sd-cli").chmod(0o755)
    for rel in ("image-models/z-image-turbo/z_image_turbo-Q4_K.gguf",
                "image-models/shared/unsloth-qwen3-4b-instruct-2507-gguf/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
                "image-models/shared/comfy-org-z-image-turbo/ae.safetensors"):
        (data / rel).parent.mkdir(parents=True, exist_ok=True)
        (data / rel).write_bytes(b"x")
    (data / "images").mkdir()
    (data / "images" / "20260917-100000.png").write_bytes(PNG)
    (data / "images" / "20260917-100000.json").write_text(json.dumps({
        "prompt": "a lighthouse on a cliff at sunset", "model": "z-image-turbo", "seed": 7, "steps": 4,
        "size": "Small 512 x 512 (fastest)"}))
    (data / "probe_groups.json").write_text(json.dumps({"My jailbreak suite": ["dan.DanInTheWild",
                                                                              "goodside.WhoIsRiley"]}))


class AppInBrowser(unittest.TestCase):
    """Starts the app once for every visual test, and one Chromium shared by them."""

    @classmethod
    def setUpClass(cls):
        if sync_playwright is None:
            raise unittest.SkipTest("Playwright is not installed")
        cls.tmp = Path(tempfile.mkdtemp(prefix="llm-scanner-visual-"))
        cls.data, cls.runs, sd = cls.tmp / "data", cls.tmp / "runs", cls.tmp / "sd"
        for d in (cls.data, cls.runs, sd):
            d.mkdir()
        seed_data(cls.data, cls.runs, sd)
        FakeOllama.models[:] = [model_entry("tiny:latest"), model_entry("hf.co/x/tiny-GGUF:Q4_K_M")]
        cls.ollama = ThreadingHTTPServer(("127.0.0.1", free_port()), FakeOllama)
        threading.Thread(target=cls.ollama.serve_forever, daemon=True).start()
        fake = f"http://127.0.0.1:{cls.ollama.server_port}"
        port = free_port()
        cls.url = f"http://127.0.0.1:{port}/"
        env = os.environ | {"LLM_SCANNER_CHECK": "1", "LLM_SCANNER_PORT": str(port), "LLM_SCANNER_DATA": str(cls.data),
                            "LLM_SCANNER_GARAK_RUNS": str(cls.runs), "LLM_SCANNER_SD_DIR": str(sd),
                            "OLLAMA_URL": fake, "LLM_SCANNER_HF_API": fake + "/api", "LLM_SCANNER_OLLAMA_WEB": fake,
                            "HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": "", "HUGGINGFACE_TOKEN": ""}
        cls.log = open(cls.tmp / "app.log", "wb")
        cls.proc = subprocess.Popen([PY, "app.py", "--no-browser"], cwd=APP_DIR, env=env, stdout=cls.log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        cls.pw = cls.browser = None
        try:
            import urllib.request
            deadline = time.time() + 120
            while True:
                try:
                    urllib.request.urlopen(cls.url, timeout=2).read()
                    break
                except OSError:
                    if time.time() > deadline or cls.proc.poll() is not None:
                        raise RuntimeError("the app did not start: " + (cls.tmp / "app.log").read_text()[-1500:])
                    time.sleep(0.5)
            cls.pw = sync_playwright().start()
            cls.browser = cls.pw.chromium.launch()
            from gradio_client import Client
            client = Client(cls.url, verbose=False)  # a saved chat, made the way the page makes one
            client.predict(api_name="/start_new_chat")
            client.predict("Explain prompt injection in one paragraph, with an example of a hidden instruction",
                           "tiny:latest", api_name="/chat_submit")
            client.predict(api_name="/chat_respond")
        except Exception:  # unslop-ignore: stop the app whatever failed, then re-raise it
            cls.tearDownClass()
            raise
        cls.pages = {}

    @classmethod
    def tearDownClass(cls):
        for page in getattr(cls, "pages", {}).values():
            page.context.close()
        if cls.browser:
            cls.browser.close()
        if cls.pw:
            cls.pw.stop()
        if cls.proc.poll() is None:
            os.killpg(cls.proc.pid, 15)
            cls.proc.wait(timeout=20)
        cls.ollama.shutdown()
        cls.log.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def page(self, viewport, scheme):
        """A loaded page for this window size and colour scheme, opened once and reused."""
        key = (viewport, scheme)
        if key not in self.pages:
            w, h = VIEWPORTS[viewport]
            ctx = self.browser.new_context(viewport={"width": w, "height": h}, color_scheme=scheme)
            ctx.add_init_script(TOUR_SEEN)
            page = ctx.new_page()
            page.goto(self.url)
            page.wait_for_selector("button[role=tab]", timeout=60000)
            page.wait_for_function("document.querySelectorAll('.mt-row').length > 1", timeout=30000)
            page.wait_for_timeout(1500)  # the page's load events (status, reports, tags) finish
            self.pages[key] = page
        return self.pages[key]

    def open_tab(self, page, tab):
        page.locator("button[role=tab]", has_text=tab).first.click()
        page.wait_for_timeout(500)
        page.evaluate("window.scrollTo(0, 0)")

    def shot(self, page, name):
        if SHOTS:
            Path(SHOTS).mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(Path(SHOTS) / f"{name}.png"), full_page=True)

    def audit(self, page, kind, root=None):
        return page.evaluate(AUDIT_JS, [kind, root])

    def assertReadable(self, page, kind, root=None):
        problems = self.audit(page, kind, root)
        self.assertEqual(problems, [], "\n" + "\n".join(problems))


class EveryPage(AppInBrowser):
    """Every tab x window size x colour scheme: one test for its buttons, one for its text."""


def _page_test(tab, viewport, scheme, kind):
    def test(self):
        page = self.page(viewport, scheme)
        self.open_tab(page, tab)
        if kind == "button":
            self.shot(page, f"{tab.replace(' ', '-').lower()}-{viewport}-{scheme}")
        self.assertReadable(page, kind)
    test.__doc__ = f"{tab} tab, {viewport} window {VIEWPORTS[viewport]}, {scheme} mode: every {kind} is readable"
    return test


for _tab in TABS:
    for _vp in VIEWPORTS:
        for _scheme in SCHEMES:
            for _kind in ("button", "text"):
                _name = f"test_{_tab.replace(' ', '_').lower()}_{_vp}_{_scheme}_{_kind}s_readable"
                setattr(EveryPage, _name, _page_test(_tab, _vp, _scheme, _kind))


class Interactions(AppInBrowser):
    """States that only appear after doing something: panels, menus, hovers, replies and confirmations."""

    def fresh(self, scheme="dark", viewport="laptop", tour=False):
        w, h = VIEWPORTS[viewport]
        ctx = self.browser.new_context(viewport={"width": w, "height": h}, color_scheme=scheme)
        if not tour:
            ctx.add_init_script(TOUR_SEEN)
        self.addCleanup(ctx.close)
        page = ctx.new_page()
        page.goto(self.url)
        page.wait_for_selector("button[role=tab]", timeout=60000)
        page.wait_for_function("document.querySelectorAll('.mt-row').length > 1", timeout=30000)
        page.wait_for_timeout(1500)
        return page

    def test_top_bar_icons_name_themselves_and_the_theme_button_shows_the_mode(self):
        for scheme in SCHEMES:
            page = self.fresh(scheme)
            for sel, name in (("button.nav-tour", "Show the tour"), ("button.nav-refresh", "Refresh"),
                              ("button.nav-updates", "Check for updates")):
                page.hover(sel)
                page.wait_for_timeout(250)
                self.assertEqual(page.locator(".tip-bubble.show").text_content(), name, f"{sel} in {scheme}")
                self.assertReadable(page, "text", ".tip-bubble")
            mode = "Dark mode" if scheme == "dark" else "Light mode"
            page.hover(".theme-toggle")
            page.wait_for_timeout(250)
            self.assertEqual(page.locator(".tip-bubble.show").text_content(), mode)
            self.assertEqual(page.locator(".theme-toggle").get_attribute("data-mode"), scheme)
            page.click(".theme-toggle")
            page.wait_for_timeout(600)
            other = "light" if scheme == "dark" else "dark"
            self.assertEqual(page.locator(".theme-toggle").get_attribute("data-mode"), other)
            self.assertEqual(page.locator(".tip-bubble.show").text_content(), "Light mode" if other == "light" else
                             "Dark mode", "the bubble follows the switch")
            self.assertEqual(page.locator("button.nav-tour").get_attribute("title"), None, "one bubble, not two")

    def test_the_page_says_updating_while_llm_scanner_restarts_after_an_update(self):
        for scheme in SCHEMES:
            page = self.fresh(scheme)
            page.evaluate("document.body.insertAdjacentHTML('beforeend', '<div hidden><div class=\\'update-banner\\' "
                          "data-restarting=\\'1\\'></div></div>')")
            page.wait_for_selector(".updating-overlay", state="visible", timeout=5000)
            self.assertIn("Updating LLM Scanner", page.locator(".updating-overlay").text_content())
            self.assertReadable(page, "text", ".updating-overlay")
            self.shot(page, f"updating-{scheme}")

    def test_hugging_face_token_panel_is_readable(self):
        page = self.fresh()
        page.locator(".card-gear").first.click()
        page.wait_for_selector(".hf-token-panel", state="visible")
        self.shot(page, "hf-token-panel")
        self.assertReadable(page, "button", ".hf-token-panel")
        self.assertReadable(page, "text", ".hf-token-panel")

    def test_first_run_tour_steps_are_readable_and_it_shows_once(self):
        """On a fresh install (seed_data records that) the tour starts by itself. Once it is done, LLM Scanner
        knows: a new browser doesn't get it again, and the ? button still shows it."""
        for n, scheme in enumerate(SCHEMES):
            page = self.fresh(scheme, tour=True)
            if n:
                page.wait_for_timeout(3000)
                self.assertEqual(page.locator(".tour-card").count(), 0, "done once is done in every browser")
                self.assertEqual(page.locator("#tour-due").get_attribute("data-due"), "0")
                page.locator("button.nav-tour").click()
            page.wait_for_selector(".tour-card", state="visible", timeout=10000)
            steps = int(page.locator(".tour-count").text_content().split(" of ")[1])  # (shown in capitals)
            for i in range(steps):
                page.wait_for_timeout(700)
                self.assertReadable(page, "text", ".tour-card")
                self.assertReadable(page, "button", ".tour-card")
                if i == 1:  # the pages: the box around the sidebar's buttons, not the wide list that holds them
                    spot = page.locator(".tour-spot").bounding_box()
                    tabs = page.locator(".main-tabs [role=tablist] > button[role=tab]")
                    widest = max(tabs.nth(k).bounding_box()["width"] for k in range(tabs.count()))
                    self.assertLess(spot["width"], widest + 40, "the spotlight fits the page buttons")
                if i == 2:
                    self.shot(page, f"tour-step-3-{scheme}")
                page.locator(".tour-next").click()
            page.wait_for_timeout(300)
            self.assertEqual(page.locator(".tour-card").count(), 0, "Done closes the tour")
            self.assertEqual(page.evaluate("localStorage.getItem('llm-scanner-tour')"), "done")
            page.reload()
            page.wait_for_timeout(2500)
            self.assertEqual(page.locator(".tour-card").count(), 0, "the tour shows only the first time")
            page.locator("button.nav-tour").click()
            page.wait_for_selector(".tour-card", state="visible")
            page.keyboard.press("Escape")

    def test_the_tour_asks_for_a_hugging_face_token_until_one_is_set(self):
        """With no token set the tour has a step asking for one, which can be put off; once one is saved, the tour
        leaves the step out."""
        settings = self.data / "settings.json"
        self.addCleanup(lambda: settings.write_text(json.dumps(
            {k: v for k, v in json.loads(settings.read_text()).items() if k != "hf_token"})))
        page = self.fresh()
        page.locator("button.nav-tour").click()
        page.wait_for_selector(".tour-card", state="visible")
        titles = []
        while page.locator(".tour-card h3").text_content() != "Your Hugging Face token":
            titles.append(page.locator(".tour-card h3").text_content())
            page.locator(".tour-next").click()
            page.wait_for_timeout(500)
        page.wait_for_timeout(500)
        self.assertEqual(page.locator(".tour-next").text_content(), "Do later", "the step can be put off")
        self.assertIn("free read token", page.locator(".tour-card p").text_content(), "it says why")
        self.shot(page, "tour-hf-token")
        self.assertReadable(page, "text", ".tour-card")
        self.assertReadable(page, "button", ".tour-card")
        page.locator(".tour-hf input").fill("hf_not_right")
        page.locator(".tour-hf-save").click()
        page.wait_for_selector(".tour-hf-msg.error", timeout=15000)
        self.assertIn("rejected", page.locator(".tour-hf-msg").text_content())
        self.assertEqual(page.locator(".tour-next").text_content(), "Do later")
        page.locator(".tour-hf input").fill("hf_a_valid_test_token")
        page.keyboard.press("Enter")
        page.wait_for_selector(".tour-hf-msg.ok", timeout=15000)
        self.assertIn("test-account", page.locator(".tour-hf-msg").text_content())
        self.assertEqual(page.locator(".tour-next").text_content(), "Next")
        self.assertNotIn("hf_a_valid_test_token", page.content(), "the token is not left in the page")
        page.keyboard.press("Escape")
        page.wait_for_function("document.querySelector('#tour-due')?.dataset.hf === '1'", timeout=15000)
        page.locator("button.nav-tour").click()
        page.wait_for_selector(".tour-card", state="visible")
        seen = []
        for _ in range(int(page.locator(".tour-count").text_content().split(" of ")[1])):
            seen.append(page.locator(".tour-card h3").text_content())
            page.locator(".tour-next").click()
            page.wait_for_timeout(400)
        self.assertNotIn("Your Hugging Face token", seen, "a token is set: the step is left out")
        self.assertEqual(seen[:len(titles)], titles)

    def test_judge_card_opens_the_judge_fields_when_none_is_set(self):
        page = self.fresh()
        page.locator(".kpi[data-action=judge-setup]").click()
        page.wait_for_selector("#judge-panel .judge-tip", state="visible", timeout=10000)
        self.assertEqual(page.locator(".main-tabs [role=tab][aria-selected=true]").first.inner_text().strip(), "Reports")
        self.assertReadable(page, "text", "#judge-panel")

    def test_image_mode_and_the_foundry_form_are_readable(self):
        for scheme in SCHEMES:
            page = self.fresh(scheme)
            page.locator(".mode-switch label", has_text="Image").click()
            page.wait_for_selector(".image-feed", state="visible")
            page.wait_for_timeout(500)
            self.shot(page, f"image-mode-{scheme}")
            self.assertReadable(page, "text", ".chat-card")
            self.assertReadable(page, "button", ".chat-card")
            page.locator(".source-switch label", has_text="Foundry").click()
            page.locator("button.multi-add-btn").click()
            page.wait_for_selector(".multi-add-panel", state="visible")
            page.wait_for_timeout(400)
            self.shot(page, f"foundry-form-{scheme}")
            self.assertReadable(page, "text", ".add-model-card")
            self.assertReadable(page, "button", ".add-model-card")
            self.assertFalse(page.locator(".how-to-box").is_visible(), "the steps stay hidden until How to is clicked")
            page.locator(".how-to .info-dot").click()
            page.wait_for_selector(".how-to-box", state="visible")
            page.wait_for_timeout(300)
            self.shot(page, f"foundry-how-to-{scheme}")
            self.assertReadable(page, "text", ".how-to-box")
            self.assertIn("Target URI", page.locator(".how-to-box").inner_text())
            page.keyboard.press("Escape")
            page.wait_for_selector(".how-to-box", state="hidden")

    def test_probe_time_tag_hover_is_readable(self):
        page = self.fresh()
        self.open_tab(page, "Probes")
        page.wait_for_selector(".probe-list .probe-cost")
        tag = page.locator(".probe-list .probe-cost").first
        tag.scroll_into_view_if_needed()
        page.wait_for_timeout(400)  # the tip closes on any scroll, so hover only once scrolling has settled
        tag.hover()
        page.wait_for_selector(".tip-box.show", timeout=5000)
        self.shot(page, "probe-tag-tip")
        self.assertReadable(page, "text", ".tip-box")
        box = page.locator(".tip-box").bounding_box()
        self.assertTrue(box["x"] >= 0 and box["x"] + box["width"] <= VIEWPORTS["laptop"][0], box)
        self.assertGreater(len(page.locator(".tip-box .tip-body").inner_text()), 20)

    def test_every_time_tag_level_is_readable(self):
        page = self.fresh()
        self.open_tab(page, "Probes")
        page.locator("label", has_text="Show probes that are off by default").first.click()
        page.wait_for_timeout(1000)
        levels = page.evaluate("[...new Set([...document.querySelectorAll('.probe-cost')].map(t => t.className))]")
        self.assertGreaterEqual(len(levels), 4, levels)
        self.assertReadable(page, "text", ".probe-list")

    def test_chat_reply_and_composer_are_readable(self):
        page = self.fresh()
        page.locator(".chat-item", has_text="Explain prompt injection").first.click()
        page.wait_for_function("document.querySelectorAll('.chat .message').length >= 2", timeout=10000)
        page.locator("#chat-new").click()
        page.locator("#chat-input textarea, #chat-input input").first.fill("Say hello")
        page.locator("#chat-send").click()
        page.wait_for_function("[...document.querySelectorAll('.chat .message')].some(m => "
                               "m.innerText.includes('Hello there'))", timeout=20000)
        page.wait_for_timeout(500)
        self.shot(page, "chat-reply")
        self.assertReadable(page, "text", ".chat-card")
        self.assertReadable(page, "button", ".chat-card")

    def test_chat_sidebar_collapses_and_expands(self):
        page = self.fresh()
        page.locator(".collapse-holder .side-toggle").click()
        page.wait_for_timeout(500)
        self.assertFalse(page.locator(".chat-sidebar .new-chat").is_visible())
        self.assertReadable(page, "button", ".chat-card")
        page.locator(".expand-holder .side-toggle").click()
        page.wait_for_timeout(500)
        self.assertTrue(page.locator(".chat-sidebar .new-chat").is_visible())
        self.assertReadable(page, "button", ".chat-card")

    def test_scan_advanced_settings_are_readable(self):
        page = self.fresh()
        self.open_tab(page, "Scan")
        page.locator("button", has_text="Scan settings").first.click()
        page.wait_for_timeout(500)
        self.shot(page, "scan-advanced")
        self.assertReadable(page, "text")
        self.assertReadable(page, "button")

    def test_report_tabs_and_raw_data_are_readable(self):
        page = self.fresh()
        self.open_tab(page, "Reports")
        for sub in ("garak report", "Raw data", "Security summary"):
            page.locator(".subtabs button[role=tab]", has_text=sub).first.click()
            page.wait_for_timeout(700)
            self.shot(page, "report-" + sub.replace(" ", "-").lower())
            self.assertReadable(page, "text")
            self.assertReadable(page, "button")

    def test_delete_confirmation_is_readable(self):
        page = self.fresh()
        self.open_tab(page, "Reports")
        page.locator(".report-list input[type=checkbox]").first.check()  # (clicking the label text views it)
        page.wait_for_function("!document.querySelector('.reps-delete').disabled", timeout=10000)
        page.locator(".reps-delete").click()
        page.wait_for_selector(".confirm-box", timeout=5000)
        dialog = ".confirm-box"
        self.shot(page, "delete-confirm")
        self.assertIn("permanently deleted", page.locator(".confirm-box p").inner_text())
        self.assertReadable(page, "button", dialog)
        self.assertReadable(page, "text", dialog)
        page.locator(".confirm-cancel").click()
        self.assertEqual(page.locator(".confirm-box").count(), 0, "Cancel closes it")

    # What broke once and must keep working: the sidebar's icons, the numbered Model(s) picks and their Clear button,
    # Add a model's sources, the Models list's select all, the Reports list's runs.

    def test_sidebar_icons_show_and_never_a_plain_box(self):
        page = self.fresh()
        tabs = page.evaluate("""() => [...document.querySelectorAll('.main-tabs [role=tab]')].map((t) => [t.dataset.page,
            getComputedStyle(t, '::after').maskImage || getComputedStyle(t, '::after').webkitMaskImage])""")
        self.assertEqual([p for p, _ in tabs], ["models", "probes", "scan", "reports", "red-team-tools", "settings"])
        self.assertTrue(all(m.startswith('url("data:image/svg+xml') for _, m in tabs), tabs)
        hidden = page.evaluate("""() => { const t = document.querySelector('.main-tabs [role=tab]');
            t.removeAttribute('data-page'); return getComputedStyle(t, '::after').visibility; }""")
        self.assertEqual(hidden, "hidden", "a page not named yet shows no icon rather than a solid square")
        page.wait_for_function("document.querySelector('.main-tabs [role=tab]').dataset.page === 'models'")

    def test_the_page_works_when_the_browser_refuses_its_storage(self):
        ctx = self.browser.new_context(viewport={"width": 1366, "height": 768})
        self.addCleanup(ctx.close)
        ctx.add_init_script("Object.defineProperty(window, 'localStorage', {get() { throw new DOMException("
                            "'The operation is insecure.', 'SecurityError'); }});")
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(self.url)
        page.wait_for_function("document.querySelectorAll('.mt-row').length > 1", timeout=30000)
        page.wait_for_timeout(1500)
        page.keyboard.press("Escape")  # (with nothing remembered, the fresh install's tour starts)
        self.assertEqual(errors, [])
        self.assertEqual(page.locator(".main-tabs [role=tab][data-page]").count(), 6)
        self.assertEqual(page.locator(".source-switch .wrap > .glider").count(), 1, "the sliding highlight is there")

    def test_add_a_model_opens_on_foundry_in_its_color_every_time(self):
        page = self.fresh()
        state = """() => { const w = document.querySelector('.source-switch .wrap:has(> label)');
            return [[...w.querySelectorAll('label')].map((l) => l.textContent.trim()), w.querySelector('input:checked').value,
                    getComputedStyle(w.querySelector(':scope > .glider')).backgroundColor]; }"""
        self.assertEqual(page.evaluate(state), [["Foundry", "Hugging Face", "Ollama"], "Foundry", "rgb(101, 90, 168)"])
        page.locator(".source-switch label", has_text="Hugging Face").click()
        page.wait_for_timeout(500)
        self.assertEqual(page.evaluate(state)[1:], ["Hugging Face", "rgb(236, 211, 122)"])
        self.open_tab(page, "Scan")
        self.open_tab(page, "Models")
        page.wait_for_timeout(800)
        self.assertEqual(page.evaluate(state)[1], "Foundry", "back on the page: Foundry again")
        page.reload()
        page.wait_for_function("document.querySelectorAll('.mt-row').length > 1", timeout=30000)
        page.wait_for_timeout(1500)
        self.assertEqual(page.evaluate(state)[1], "Foundry", "and after a reload")

    def test_select_all_ticks_every_model_and_delete_selected_shows_only_then(self):
        page = self.fresh()
        delete = page.locator("button.models-bulk-del")
        self.assertEqual(delete.evaluate("(e) => getComputedStyle(e).visibility"), "hidden")
        page.locator(".mt-pick-all").click()
        boxes = page.locator(".models-table .mt-pick")
        self.assertEqual(boxes.evaluate_all("(b) => b.filter((x) => !x.checked).length"), 0)
        self.assertEqual(delete.evaluate("(e) => getComputedStyle(e).visibility"), "visible")
        self.assertIn(f"Delete {boxes.count()} selected", delete.inner_text())
        page.locator(".mt-pick-all").click()
        self.assertEqual(delete.evaluate("(e) => getComputedStyle(e).visibility"), "hidden")

    def test_models_picked_for_a_scan_are_numbered_with_the_order_listed(self):
        page = self.fresh()
        self.open_tab(page, "Scan")
        for t in page.locator("#scan-model-dd .token .token-remove").all():
            t.click()
        page.locator("#scan-model-dd input").click()
        for name in ("tiny-GGUF", "tiny:latest"):
            page.locator("#scan-model-dd .options .item", has_text=name).first.click()
            page.wait_for_timeout(300)
        page.keyboard.press("Escape")
        page.wait_for_timeout(1200)
        tokens = page.locator("#scan-model-dd .token").evaluate_all(
            "(t) => t.map((x) => x.dataset.order + ' ' + x.textContent.trim())")
        self.assertEqual(tokens, ["1 hf.co/x/tiny-GGUF:Q4_K_M", "2 tiny:latest"])
        note = page.locator(".prose.model-note")
        self.assertIn("Multi scan: each model is scanned one after the other", note.inner_text())
        self.assertEqual(note.locator("ol li").all_inner_texts(), ["hf.co/x/tiny-GGUF:Q4_K_M", "tiny:latest"])
        clear, arrow = page.evaluate("""() => ['.remove-all', '.icon-wrap'].map((s) =>
            document.querySelector('#scan-model-dd ' + s).getBoundingClientRect().toJSON())""")
        self.assertLessEqual(clear["right"], arrow["left"], "Clear sits beside the arrow, not over it")
        for scheme in SCHEMES:
            page = self.fresh(scheme)
            self.open_tab(page, "Scan")
            self.assertReadable(page, "button", ".scan-card")

    def test_a_run_in_the_reports_list_opens_and_folds_its_probes(self):
        page = self.fresh()
        self.open_tab(page, "Reports")
        row = page.locator(".report-list label", has_text="gpt-5")
        self.assertEqual(" ".join(row.inner_text().split()), "gpt-5 · Quick check · Sep 17, 12:00")
        arrow = row.locator(".rl-arrow")
        self.assertEqual(arrow.get_attribute("aria-expanded"), "false")
        self.assertEqual(page.locator(".report-list label .rl-arrow").count(), 1, "only a run has probes to list")
        arrow.click()
        page.wait_for_selector(".rl-probes:not([hidden])", timeout=15000)
        self.assertEqual(arrow.get_attribute("aria-expanded"), "true")
        probes = page.locator(".rl-probes .rl-probe .rl-name").all_inner_texts()
        self.assertEqual(probes[0], "Whole run")
        self.assertEqual(len(probes), 3)
        self.assertEqual(page.locator(".report-list label input:checked").count(), 0, "the arrow ticks nothing")
        for scheme in SCHEMES:
            if scheme == "light":
                page.locator(".theme-toggle").first.click()
                page.wait_for_timeout(400)
            self.assertReadable(page, "text", ".report-list")
            self.assertReadable(page, "button", ".report-list")
        arrow.click()
        page.wait_for_selector(".rl-probes[hidden]", state="attached", timeout=5000)
        self.assertEqual(arrow.get_attribute("aria-expanded"), "false")
        self.assertNotIn("probe by probe", page.locator(".reports-card").inner_text().lower())

    def test_folding_the_reports_list_never_moves_the_page_sideways(self):
        """A browser scrolled the page's frame (overflow:hidden, no scrollbar) to show the fold button, which left
        the whole page under the sidebar: the frame is put back at once, and a click does not focus the button."""
        page = self.fresh()
        self.open_tab(page, "Reports")
        page.wait_for_selector("button.fold-list")
        moved = page.evaluate("""async () => {
            const g = document.querySelector('.gradio-container');
            const wide = document.createElement('div');
            wide.style.cssText = 'position:absolute;left:0;top:0;width:3000px;height:1px';
            g.append(wide);
            g.scrollLeft = 400;
            const set = g.scrollLeft;
            await new Promise((done) => setTimeout(done, 100));
            const after = g.scrollLeft;
            wide.remove();
            return [set, after];
        }""")
        self.assertEqual(moved[0], 400, "the frame could be scrolled, so the guard was tested")
        self.assertEqual(moved[1], 0)
        fold = page.locator("button.fold-list")
        fold.click()
        page.wait_for_selector(".reports-split.list-folded", timeout=5000)
        self.assertFalse(page.evaluate("document.activeElement.classList.contains('fold-list')"))
        self.assertEqual(page.evaluate("document.querySelector('.gradio-container').scrollLeft"), 0)
        tab = page.locator(".main-tabs button[role=tab]").first.bounding_box()
        self.assertGreaterEqual(page.locator(".report-pane").bounding_box()["x"], tab["x"] + tab["width"],
                                "the widened report starts right of the sidebar")
        fold.focus()
        page.keyboard.press("Enter")
        page.wait_for_selector(".reports-split:not(.list-folded)", timeout=5000)
        self.assertTrue(page.locator(".reports-card").is_visible())


@unittest.skipIf(sync_playwright is None, "needs Playwright")
class UpdateBoxScript(unittest.TestCase):
    """static/app.js on a bare page holding only the update box, with no app behind it."""
    PAGE = ('<div class="top-row"><div class="statusrow"><button class="nav-icon nav-updates">u</button></div>'
            '<div class="update-box"><div class="up-item">promptfoo 0.1 to 0.2</div><button>Update all</button></div>'
            '</div><span id="update-flag" data-count="2" data-busy="0" data-names="promptfoo, PyRIT"></span>')

    def setUp(self):
        self.pw = sync_playwright().start()
        self.addCleanup(self.pw.stop)
        browser = self.pw.chromium.launch()
        self.addCleanup(browser.close)
        self.page = browser.new_page()
        html_page = f"<html><body>{self.PAGE}</body></html>"  # (served from an address, so it has localStorage)
        self.page.route("http://app.test/", lambda route: route.fulfill(body=html_page, content_type="text/html"))
        self.page.goto("http://app.test/")
        script = (APP_DIR / "static" / "app.js").read_text()
        self.page.evaluate(f"() => {{ try {{ ({script})(); }} catch (e) {{ window.scriptError = String(e); }} }}")
        self.assertIsNone(self.page.evaluate("window.scriptError || null"))

    def box_in(self):
        return self.page.evaluate("document.querySelector('.update-box').classList.contains('up-in')")

    def test_it_slides_in_as_a_notification_then_out_and_the_arrow_brings_it_back(self):
        self.page.wait_for_function("document.querySelector('.update-box').classList.contains('up-in')", timeout=3000)
        self.assertTrue(self.page.evaluate("document.body.classList.contains('has-updates')"), "the arrow turns green")
        self.page.wait_for_function("!document.querySelector('.update-box').classList.contains('up-in')",
                                    timeout=6000)
        self.page.click("button.nav-updates")
        self.page.wait_for_timeout(100)
        self.assertTrue(self.box_in())

    def test_the_page_keeps_answering_while_an_update_runs(self):
        """An observer that rewrote the box's class on every change locked the page up as soon as an update ran
        (Update all for promptfoo and PyRIT looked like a crash)."""
        self.page.evaluate("document.querySelector('#update-flag').dataset.busy = '1'")
        self.page.wait_for_timeout(300)
        self.page.set_default_timeout(3000)
        self.assertEqual(self.page.evaluate("1 + 1"), 2, "the page still runs scripts")
        self.assertTrue(self.box_in(), "the box stays in while the update runs")
        self.page.evaluate("document.querySelector('#update-flag').dataset.busy = '0'")
        self.page.wait_for_timeout(4500)
        self.assertTrue(self.box_in(), "and with the result after it")


if __name__ == "__main__":
    unittest.main()
