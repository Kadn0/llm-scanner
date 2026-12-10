() => {
  // Each part of the page's set-up runs on its own: one that fails (logged in the browser's console) leaves the rest
  // working, as a sidebar without icons, menus without numbers and lists that no longer select would otherwise show.
  const safely = (name, fn) => (...args) => {
    try { return fn(...args); } catch (err) { console.error(`LLM Scanner: ${name} failed`, err); return undefined; }
  };
  // The browser's storage, where choices made on this page are kept; a browser that refuses it (site data blocked)
  // throws on every use, so the page then just doesn't remember them.
  const store = {
    get: (key) => { try { return localStorage.getItem(key); } catch (err) { return null; } },
    set: (key, value) => { try { localStorage.setItem(key, value); } catch (err) { /* not kept */ } },
    remove: (key) => { try { localStorage.removeItem(key); } catch (err) { /* nothing kept */ } },
  };
  // Light or dark: the computer's setting until the switch at the end of the status row is used, then that choice.
  // The report pages shown in frames get the same mode (their CSS has both palettes).
  const THEME_KEY = 'llm-scanner-theme';
  const systemDark = window.matchMedia('(prefers-color-scheme: dark)');
  const wantDark = safely('wantDark', () => {
    const saved = store.get(THEME_KEY);
    return saved ? saved === 'dark' : systemDark.matches;
  });
  const paintFrame = (frame) => {
    try {
      const root = frame.contentDocument && frame.contentDocument.documentElement;
      if (!root) return;
      const dark = document.body.classList.contains('dark');
      root.classList.toggle('dark', dark);
      root.classList.toggle('light', !dark);
    } catch (e) { /* not a report page of this app */ }
  };
  const applyTheme = safely('applyTheme', () => {
    const dark = wantDark();
    document.body.classList.toggle('dark', dark);
    document.documentElement.style.colorScheme = dark ? 'dark' : 'light';
    const label = dark ? 'Dark mode. Switch to light mode' : 'Light mode. Switch to dark mode';
    document.querySelectorAll('.theme-toggle').forEach((b) => {
      b.setAttribute('aria-label', label);
      b.removeAttribute('title');  // (the bubble says it)
      b.dataset.bubble = dark ? 'Dark mode' : 'Light mode';  // the mode the page is in, as its icon shows
      b.dataset.mode = dark ? 'dark' : 'light';
    });
    document.querySelectorAll('iframe.report').forEach(paintFrame);
  });
  applyTheme();
  systemDark.addEventListener('change', applyTheme);
  document.addEventListener('click', (e) => {
    if (!e.target.closest('.theme-toggle')) return;
    store.set(THEME_KEY, document.body.classList.contains('dark') ? 'light' : 'dark');
    applyTheme();
  });
  document.addEventListener('load', (e) => {
    if (e.target.matches && e.target.matches('iframe.report')) paintFrame(e.target);
  }, true);
  // Gradio sets the body's mode once it has loaded; put the chosen one back if it does so after this ran.
  new MutationObserver(() => {
    if (document.body.classList.contains('dark') !== wantDark()) applyTheme();
  }).observe(document.body, {attributes: true, attributeFilter: ['class']});

  // The header names the page shown, and each stat card above the pages opens its page.
  const PAGE_SUBS = {
    'Models': 'Add your Foundry deployments, download models to run here, chat with them and make images.',
    'Probes': 'What each of garak\'s probes tests, and how long it takes to run.',
    'Scan': 'Test a model for vulnerabilities with garak, one probe at a time.',
    'Reports': 'The results of past scans, and a judge model\'s review of them.',
    'Red team tools': 'Install and run promptfoo and PyRIT for evals and red-team runs.',
    'Settings': 'The port, starting with the computer, and resetting or removing LLM Scanner.',
  };
  const mainTabs = () => [...document.querySelectorAll('.main-tabs > .tab-wrapper > [role="tablist"] > button[role="tab"]')];
  // Each page's name as an attribute: static/style.css gives each sidebar button its icon by it (set first, so nothing
  // later in this file can leave the sidebar without icons).
  const namePages = safely('namePages', () => mainTabs().forEach((tab) => {
    const page = tab.textContent.trim().toLowerCase().replace(/[^a-z0-9]+/g, '-');
    if (page && tab.dataset.page !== page) tab.dataset.page = page;
  }));
  namePages();
  new MutationObserver(namePages).observe(document.body, {subtree: true, childList: true});
  const showPageName = safely('showPageName', () => {
    const tab = mainTabs().find((b) => b.getAttribute('aria-selected') === 'true');
    if (!tab) return;
    const name = tab.textContent.trim();
    document.querySelectorAll('.page-title').forEach((el) => { if (el.textContent !== name) el.textContent = name; });
    const sub = document.querySelector('.page-sub');
    if (sub && PAGE_SUBS[name] && sub.textContent !== PAGE_SUBS[name]) sub.textContent = PAGE_SUBS[name];
    const title = `${name} · LLM Scanner`;  // the browser tab says which page this is
    if (document.title !== title) document.title = title;
  });
  new MutationObserver(showPageName).observe(document.body, {subtree: true, attributes: true, attributeFilter: ['aria-selected']});
  showPageName();
  document.addEventListener('click', (e) => {
    const card = e.target.closest('.kpi[data-go], .scan-mini[data-go]');
    if (!card) return;
    // (on a narrow window Gradio moves the tabs that don't fit into its "..." menu: the page is looked for there too)
    const tab = [...mainTabs(), ...document.querySelectorAll('.main-tabs > .tab-wrapper .overflow-dropdown button')]
      .find((b) => b.textContent.trim() === card.dataset.go);
    if (!tab) return;
    keepJudge = card.dataset.action === 'judge-setup';  // (it opens the judge's fields: they aren't closed first)
    tab.click();
    keepJudge = false;
    if (card.dataset.action === 'judge-setup') {  // the Judge model card: open the judge's fields on the Reports card
      setTimeout(() => document.getElementById('judge-setup-btn')?.click(), 250);
    } else {
      window.scrollTo({top: 0, behavior: 'smooth'});
    }
  });

  // The Reports card: a green +N beside the count for the reports finished since this browser last had the Reports
  // tab open (the card lists the finished ones, app.py overview_html). A first visit counts everything as seen.
  const SEEN_KEY = 'llm-scanner-reports-seen';
  const markUnseen = safely('markUnseen', () => {
    const card = document.querySelector('.kpi[data-runs]');
    if (!card) return;
    let runs = [], seen = null;
    try { runs = JSON.parse(card.dataset.runs || '[]'); } catch (e) { runs = []; }
    try { seen = JSON.parse(store.get(SEEN_KEY)); } catch (e) { seen = null; }
    const onReports = mainTabs().some((b) => b.getAttribute('aria-selected') === 'true' && b.textContent.trim() === 'Reports');
    if (!Array.isArray(seen) || onReports) {
      seen = [...new Set([...(Array.isArray(seen) ? seen : []), ...runs])].filter((r) => runs.includes(r));
      store.set(SEEN_KEY, JSON.stringify(seen));
    }
    const n = runs.filter((r) => !seen.includes(r)).length;
    const value = card.querySelector('.kpi-v');
    let badge = value.querySelector('.kpi-new');
    if (!n) { badge?.remove(); return; }
    if (!badge) {
      badge = document.createElement('span');
      badge.className = 'kpi-new';
      value.appendChild(badge);
    }
    const text = `+${n}`, tip = `${n} new report${n === 1 ? '' : 's'} since you last opened Reports`;
    if (badge.textContent !== text) badge.textContent = text;
    if (badge.title !== tip) { badge.title = tip; badge.setAttribute('aria-label', tip); }
  });
  new MutationObserver(markUnseen).observe(document.body, {subtree: true, childList: true, attributes: true,
                                                          attributeFilter: ['aria-selected', 'data-runs']});
  markUnseen();

  // Leaving a page resets it: its open sections fold, and the judge's fields on the Reports card close (the Judge
  // model stat card opens them again). The page is left from the sidebar, its "..." menu or a stat card.
  let keepJudge = false;
  document.addEventListener('click', (e) => {
    const tab = e.target.closest('.main-tabs > .tab-wrapper > [role="tablist"] > button[role="tab"], '
                                 + '.main-tabs > .tab-wrapper .overflow-dropdown button');
    if (!tab || tab.getAttribute('aria-selected') === 'true') return;
    document.querySelectorAll('.main-tabs .gr-accordion > button.label-wrap.open').forEach((b) => b.click());
    if (!keepJudge && document.getElementById('judge-panel')) document.getElementById('judge-close-btn')?.click();
    // Add a model opens on Foundry each time the page is shown again, whichever source was picked last
    const foundry = document.querySelector('.source-switch input[value="Foundry"]');
    if (foundry && !foundry.checked) foundry.click();
  }, true);

  // The top bar's icon buttons: their names, read out and shown in a bubble on hover.
  const ICON_NAMES = {'nav-refresh': ['Refresh', 'Refresh models, reports and status'],
                      'nav-updates': ['Check for updates', 'Check for updates, or see the updates waiting'],
                      'nav-tour': ['Show the tour', 'Show the tour of LLM Scanner'],
                      'share-folder': ['Open folder', 'Open the folder with the report files'],
                      'judge-gear': ['Judge settings', 'Set the judge model']};
  const nameIconButtons = safely('nameIconButtons', () => {
    for (const [cls, [name, label]] of Object.entries(ICON_NAMES)) {
      document.querySelectorAll(`button.${cls}`).forEach((b) => {
        if (!b.dataset.bubble) { b.setAttribute('aria-label', label); b.removeAttribute('title'); b.dataset.bubble = name; }
      });
    }
  });
  nameIconButtons();
  new MutationObserver(nameIconButtons).observe(document.body, {subtree: true, childList: true});
  // Movement follows the system's reduced-motion setting (the icons keep their colors).
  const lessMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const applyMotion = () => document.body.classList.toggle('reduce-motion', lessMotion.matches);
  applyMotion();
  lessMotion.addEventListener('change', applyMotion);
  let bubble = null, bubbleFor = null;
  const hideBubble = () => { if (bubble) bubble.classList.remove('show'); bubbleFor = null; };
  const showBubble = (el) => {
    if (!bubble) { bubble = document.createElement('div'); bubble.className = 'tip-bubble'; bubble.setAttribute('aria-hidden', 'true'); document.body.appendChild(bubble); }
    bubbleFor = el;
    bubble.textContent = el.dataset.bubble;
    const r = el.getBoundingClientRect();
    const w = bubble.offsetWidth;
    const left = Math.max(8, Math.min(window.innerWidth - w - 8, r.left + r.width / 2 - w / 2));
    bubble.style.left = `${left}px`;
    bubble.style.top = `${r.bottom + 9}px`;
    bubble.style.setProperty('--tip-arrow', `${r.left + r.width / 2 - left}px`);
    bubble.classList.add('show');
  };
  document.addEventListener('mouseover', (e) => {
    const el = e.target.closest && e.target.closest('[data-bubble]');
    if (el && el !== bubbleFor) showBubble(el); else if (!el && bubbleFor) hideBubble();
  });
  document.addEventListener('focusin', (e) => { const el = e.target.closest && e.target.closest('[data-bubble]'); if (el) showBubble(el); });
  document.addEventListener('focusout', hideBubble);
  document.addEventListener('click', (e) => {  // (the theme button's bubble changes with the mode)
    const el = e.target.closest && e.target.closest('[data-bubble]');
    if (el) setTimeout(() => { if (bubbleFor === el) showBubble(el); }, 0);
  });
  window.addEventListener('scroll', hideBubble, true);

  // The tour: shown once on a fresh install (LLM Scanner decides that, in #tour-due: never after an update), and again
  // from the ? button in the top bar. Each step lights up one part of the page and says what it is for. Finishing or
  // skipping it tells LLM Scanner, so it doesn't come back in another browser either.
  const TOUR_KEY = 'llm-scanner-tour';
  const TOUR = [
    {title: 'Welcome to LLM Scanner', text: 'It tests AI models for security problems with garak: your Microsoft Foundry deployments, or models running on this computer. This tour shows where everything is; it takes about a minute.'},
    {sel: '.main-tabs > .tab-wrapper > [role="tablist"] > button[role="tab"]', all: true, page: 'Models', title: 'The pages',
     text: 'Models is where you add models, chat with them and make images. Probes, Scan and Reports are for testing a model and reading the results. Red team tools runs promptfoo and PyRIT for more testing.'},
    {sel: '.add-model-card', page: 'Models', title: 'Add a model',
     text: 'Add your Microsoft Foundry deployments under Foundry: the steps say where to find the address and key. Multi add takes the whole deployments table at once. Hugging Face and Ollama download models to run on this computer, and Image models finds models for making images.'},
    {sel: '.add-model-card', page: 'Models', title: 'Your Hugging Face token', hf: true,
     skip: () => document.querySelector('#tour-due')?.dataset.hf === '1',
     text: 'garak downloads some of its probes and detectors from Hugging Face, and the models you add from there come from it too. With a free read token (huggingface.co/settings/tokens) Hugging Face doesn\'t slow those downloads down, and gated models open. It stays on this computer. You can add it later with the gear on this card.'},
    {sel: '.chat-card', page: 'Models', title: 'Chat and images',
     text: 'Talk to a model on this computer or one you added from Foundry, or switch to Image to generate pictures. Your chats and images are kept on the left.'},
    {sel: '.top-row > .statusrow', page: 'Models', title: 'Status and settings',
     text: 'Ollama, the graphics card and memory at a glance. The buttons replay this tour, refresh everything, check for updates and switch between light and dark.'},
    {sel: '.kpis', page: 'Models', title: 'At a glance',
     text: 'Your models, your reports, how the newest scan went and which judge is set. Click a card to open its page.'},
    {sel: '.scan-card', page: 'Scan', title: 'Run a scan',
     text: 'Pick a model and a scan type, then Start scan. Each probe runs as a scan of its own, and the run is one report. Scans keep going in the background.'},
    {sel: '.reports-card', page: 'Reports', title: 'Read the results',
     text: 'Every scan is listed here with a security summary. Judge results has a second model check what garak flagged and drop its false alarms; set the judge once with the gear.'},
    {sel: '.main-tabs > .tab-wrapper > [role="tablist"] > button[role="tab"][data-page="settings"]', page: 'Settings', title: 'Settings',
     text: 'The port, starting with the computer, keeping it awake during scans, and resetting or removing LLM Scanner.'},
    {sel: 'button.nav-tour', page: 'Models', title: 'That is it',
     text: 'Run this tour again any time with this button.'},
  ];
  let tourAt = -1;
  let tourSteps = TOUR;  // the steps of this run of the tour: TOUR without the ones that don't apply
  const tourEls = {};
  const closeTour = (done) => {
    tourAt = -1;
    Object.values(tourEls).forEach((el) => el.remove());
    if (done) {
      store.set(TOUR_KEY, 'done');
      document.querySelector('#tour-done-btn')?.click();
    }
  };
  const placeTour = safely('placeTour', () => {
    if (tourAt < 0) return;
    const step = tourSteps[tourAt];
    // the part to light up: its first visible match, or with all: the box around every visible match (the page
    // buttons, not the wide and invisible list that holds them)
    const shown = step.sel ? [...document.querySelectorAll(step.sel)].filter((el) => el.offsetParent || el.getClientRects().length) : [];
    const target = step.all ? (shown.length ? shown : null) : shown[0];
    const {spot, card} = tourEls;
    const pad = 8;
    if (target) {
      const rects = (step.all ? target : [target]).map((el) => el.getBoundingClientRect());
      const r = {left: Math.min(...rects.map((x) => x.left)), top: Math.min(...rects.map((x) => x.top)),
                 right: Math.max(...rects.map((x) => x.right)), bottom: Math.max(...rects.map((x) => x.bottom))};
      r.width = r.right - r.left;
      r.height = r.bottom - r.top;
      Object.assign(spot.style, {display: 'block', left: `${r.left - pad}px`, top: `${r.top - pad}px`,
                                 width: `${r.width + 2 * pad}px`, height: `${r.height + 2 * pad}px`});
      spot.classList.remove('center');
      const cw = card.offsetWidth, ch = card.offsetHeight;
      let left = r.right + 20, top = r.top;  // beside the part, else below it, else above it
      if (left + cw > innerWidth - 16) { left = Math.min(r.left, innerWidth - cw - 16); top = r.bottom + 20; }
      if (top + ch > innerHeight - 16) top = Math.max(16, r.top - ch - 20);
      card.style.left = `${Math.max(16, left)}px`;
      card.style.top = `${Math.max(16, Math.min(top, innerHeight - ch - 16))}px`;
    } else {
      spot.style.display = 'block';
      spot.classList.add('center');
      Object.assign(spot.style, {left: '50%', top: '50%', width: '0px', height: '0px'});
      card.style.left = `${(innerWidth - card.offsetWidth) / 2}px`;
      card.style.top = `${(innerHeight - card.offsetHeight) / 2}px`;
    }
  });
  const showStep = (i) => {
    tourAt = i;
    const step = tourSteps[i];
    const {card} = tourEls;
    card.querySelector('.tour-count').textContent = `${i + 1} of ${tourSteps.length}`;
    card.querySelector('h3').textContent = step.title;
    card.querySelector('p').textContent = step.text;
    card.querySelector('.tour-back').style.visibility = i ? 'visible' : 'hidden';
    const hf = card.querySelector('.tour-hf');
    hf.hidden = !step.hf;
    if (step.hf) {
      hf.querySelector('input').value = '';
      hf.querySelector('.tour-hf-msg').textContent = '';
      hf.querySelector('.tour-hf-msg').className = 'tour-hf-msg';
    }
    // the token step can be put off: its Next says Do later until a token is saved
    card.querySelector('.tour-next').textContent = i === tourSteps.length - 1 ? 'Done' : step.hf ? 'Do later' : 'Next';
    const tab = step.page && mainTabs().find((b) => b.textContent.trim() === step.page);
    if (tab && tab.getAttribute('aria-selected') !== 'true') tab.click();
    setTimeout(() => {
      const target = step.sel && document.querySelector(step.sel);
      if (target) target.scrollIntoView({block: 'center', behavior: 'instant'});
      placeTour();
      (step.hf ? card.querySelector('.tour-hf input') : card.querySelector('.tour-next')).focus({preventScroll: true});
    }, tab ? 450 : 60);
  };
  // The token step's Save: the token goes to LLM Scanner through hidden fields (#tour-hf-token, #tour-hf-save), which
  // checks it with Hugging Face and answers in #tour-hf-note.
  const saveTourToken = safely('saveTourToken', () => {
    const {card} = tourEls;
    const input = card.querySelector('.tour-hf input');
    const msg = card.querySelector('.tour-hf-msg');
    const token = input.value.trim();
    if (!token) { msg.textContent = 'Paste the token first, or press Do later.'; msg.className = 'tour-hf-msg error'; return; }
    const box = document.querySelector('#tour-hf-token input, #tour-hf-token textarea');
    const note = document.querySelector('#tour-hf-note');
    if (!box || !note) return;
    const answer = () => note.querySelector('.tour-answer');
    const before = answer()?.dataset.at;
    box.value = token;
    box.dispatchEvent(new Event('input', {bubbles: true}));
    input.value = '';
    msg.textContent = 'Checking the token with Hugging Face...';
    msg.className = 'tour-hf-msg';
    card.querySelector('.tour-hf-save').disabled = true;
    const done = (text, error) => {
      msg.textContent = text;
      msg.className = 'tour-hf-msg' + (error ? ' error' : ' ok');
      card.querySelector('.tour-hf-save').disabled = false;
      if (!error) card.querySelector('.tour-next').textContent = 'Next';
    };
    const waitNote = new MutationObserver(() => {
      const got = answer();
      if (!got || got.dataset.at === before) return;
      waitNote.disconnect();
      done(got.textContent.trim(), !!got.querySelector('.error'));
    });
    waitNote.observe(note, {subtree: true, childList: true, characterData: true});
    setTimeout(() => document.querySelector('#tour-hf-save')?.click(), 50);  // (after Gradio has the token)
  });
  const startTour = safely('startTour', () => {
    closeTour(false);
    tourSteps = TOUR.filter((step) => !(step.skip && step.skip()));
    const spot = document.createElement('div');
    spot.className = 'tour-spot';
    const card = document.createElement('div');
    card.className = 'tour-card';
    card.setAttribute('role', 'dialog');
    card.setAttribute('aria-label', 'Tour of LLM Scanner');
    card.innerHTML = '<span class="tour-count"></span><h3></h3><p></p>'
      + '<div class="tour-hf" hidden><div class="tour-hf-row"><input type="password" autocomplete="off" '
      + 'placeholder="hf_..." aria-label="Hugging Face token"><button type="button" class="tour-hf-save">Save</button>'
      + '</div><span class="tour-hf-msg" role="status"></span></div><div class="tour-actions">'
      + '<button type="button" class="tour-skip">Skip tour</button><span class="tour-gap"></span>'
      + '<button type="button" class="tour-back">Back</button><button type="button" class="tour-next">Next</button></div>';
    document.body.append(spot, card);
    Object.assign(tourEls, {spot, card});
    card.querySelector('.tour-skip').addEventListener('click', () => closeTour(true));
    card.querySelector('.tour-back').addEventListener('click', () => showStep(Math.max(0, tourAt - 1)));
    card.querySelector('.tour-next').addEventListener('click', () => (tourAt >= tourSteps.length - 1 ? closeTour(true) : showStep(tourAt + 1)));
    card.querySelector('.tour-hf-save').addEventListener('click', saveTourToken);
    card.querySelector('.tour-hf input').addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { e.preventDefault(); e.stopPropagation(); saveTourToken(); }
    });
    showStep(0);
  });
  document.addEventListener('keydown', (e) => {
    if (tourAt < 0) return;
    if (e.key === 'Escape') closeTour(true);
    else if (e.target.closest && e.target.closest('.tour-hf input')) return;  // (arrows move the cursor there)
    else if (e.key === 'ArrowRight') tourEls.card.querySelector('.tour-next').click();
    else if (e.key === 'ArrowLeft' && tourAt > 0) showStep(tourAt - 1);
  });
  window.addEventListener('resize', placeTour);
  window.addEventListener('scroll', placeTour, true);
  document.addEventListener('click', (e) => { if (e.target.closest('button.nav-tour')) startTour(); });
  if (store.get(TOUR_KEY) !== 'done') {
    let waited = 0;
    const tourDue = setInterval(() => {  // (the flag arrives with the page's first update)
      const flag = document.querySelector('#tour-due');
      waited += 250;
      if (flag || waited > 20000) clearInterval(tourDue);
      if (flag && flag.dataset.due === '1') setTimeout(startTour, 1200);
    }, 250);
  }

  // Image mode: a thumbnail in the gallery scrolls the image history to that image.
  document.addEventListener('click', (e) => {
    const img = e.target.closest('.image-sidebar .g-tile img');
    if (!img) return;
    const name = img.closest('.g-tile').querySelector('.g-del')?.dataset.name || '';
    const item = document.getElementById('img-' + name.replace(/\.png$/, ''));
    if (item) item.scrollIntoView({block: 'center', behavior: 'smooth'});
  });

  // Section headings in the sidebar, above the page they start (only while the pages are a sidebar).
  const NAV_SECTIONS = {'Probes': 'Security testing', 'Red team tools': 'Tools', 'Settings': 'App'};
  const placeSections = safely('placeSections', () => {
    const list = document.querySelector('.main-tabs > .tab-wrapper > [role="tablist"]');
    if (!list) return;
    const asSidebar = getComputedStyle(list).position === 'fixed';
    for (const tab of mainTabs()) {
      const title = NAV_SECTIONS[tab.textContent.trim()];
      if (!title) continue;
      let head = list.querySelector(`:scope > .nav-section[data-for="${title}"]`);
      if (!head) {
        head = document.createElement('span');
        head.className = 'nav-section';
        head.dataset.for = title;
        head.textContent = title;
        head.setAttribute('aria-hidden', 'true');
        list.prepend(head);
      }
      head.hidden = !asSidebar;
      if (asSidebar) head.style.transform = `translate(${tab.offsetLeft + 12}px, ${tab.offsetTop - 30}px)`;
    }
  });
  placeSections();
  window.addEventListener('resize', placeSections);
  setInterval(() => { namePages(); nameIconButtons(); placeSections(); }, 1500);

  // Clicking anywhere in a dropdown's box opens it; clicking outside an open list closes it.
  document.addEventListener('pointerdown', (e) => {
    const box = e.target.closest('.wrap:has(> .wrap-inner)');
    const combo = box && box.querySelector('input[role="combobox"]');
    if (combo && e.target !== combo && !e.target.closest('.options')) {
      e.preventDefault();
      combo.focus();
      combo.click();
    }
    const inOptions = e.target.closest('.options');
    document.querySelectorAll('input[role="combobox"][aria-expanded="true"]').forEach((input) => {
      if (!inOptions && !input.closest('.wrap').contains(e.target)) {
        input.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}));
        input.blur();
      }
    });
  }, true);
  // A highlight that slides to the selected item, for the page tabs, sub-tabs and two-way switches
  // (Hugging Face / Ollama, report views), instead of the selection jumping from one item to the next.
  const gliderGroups = () => [
    ...[...document.querySelectorAll('[role="tablist"]')].map((el) => [el, 'button[role="tab"][aria-selected="true"]']),
    ...[...document.querySelectorAll('.segmented .wrap:has(> label)')].map((el) => [el, 'label.selected, label:has(input:checked)']),
  ];
  const placeGliders = safely('placeGliders', () => {
    // every size is read first, then written, and only what changed: one layout, not one per group
    const places = gliderGroups().map(([group, selector]) => {
      let glider = group.querySelector(':scope > .glider');
      if (!glider) {
        glider = document.createElement('span');
        glider.className = 'glider';
        glider.setAttribute('aria-hidden', 'true');
        group.prepend(glider);
        group.classList.add('has-glider');
      }
      const item = group.querySelector(selector);
      return [glider, item && item.offsetWidth ? [item.offsetWidth, item.offsetHeight, item.offsetLeft, item.offsetTop] : null];
    });
    for (const [glider, box] of places) {
      const key = box ? box.join(',') : 'none';
      if (glider.dataset.at === key) continue;
      glider.dataset.at = key;
      if (!box) { glider.style.opacity = '0'; continue; }
      const [w, h, x, y] = box;
      glider.style.opacity = '';
      glider.style.width = `${w}px`;
      glider.style.height = `${h}px`;
      glider.style.transform = `translate(${x}px, ${y}px)`;
      if (!glider.classList.contains('ready')) requestAnimationFrame(() => glider.classList.add('ready'));  // no slide on first paint
    }
  });
  let gliderFrame = 0;
  const queueGliders = () => { cancelAnimationFrame(gliderFrame); gliderFrame = requestAnimationFrame(placeGliders); };
  new MutationObserver(queueGliders).observe(document.body, {subtree: true, attributes: true, attributeFilter: ['class', 'aria-selected']});
  window.addEventListener('resize', queueGliders);
  document.addEventListener('click', () => setTimeout(queueGliders, 0), true);
  setInterval(placeGliders, 1500);  // tabs rendered later (sub-tabs, lazy panels)

  // Hover explanations: anything with data-tip (probes and families in a group's probe list), and every probe in the
  // Probes tab's list (its text comes from the hidden #probe-tips element). One floating panel, so cards never clip it.
  const tipBox = document.createElement('div');
  tipBox.className = 'tip-box';
  tipBox.innerHTML = '<span class="pt-icon"></span><div class="pt-text"><div class="tip-title"></div><div class="tip-body"></div></div>';
  document.body.appendChild(tipBox);
  let probeData = null;
  const probeInfo = safely('probeInfo', () => {
    if (!probeData) {
      try { probeData = JSON.parse(document.querySelector('#probe-tips')?.dataset.tips || ''); } catch (err) { probeData = null; }
    }
    return probeData || {probes: {}, sections: {}};
  });
  // The Probes tab's Names switch: garak's own names (encoding.InjectBase16Intent under "encoding") or names in words.
  const garakNames = () => document.querySelector('.probe-names input:checked')?.value === 'garak names';
  let tipTimer = 0;
  let tipFor = null;
  const tipFrom = (el) => {
    if (el.dataset.tip !== undefined) return [el.dataset.tipTitle || '', el.dataset.tip];
    const name = el.querySelector('input')?.name;
    const probe = probeInfo().probes[name];
    return probe ? [garakNames() ? name : probe.title, probe.tip] : null;
  };
  const hideTip = () => { clearTimeout(tipTimer); tipFor = null; tipBox.classList.remove('show'); };
  document.addEventListener('mouseover', (e) => {
    const el = e.target.closest('[data-tip], .probe-list label');
    if (el === tipFor) return;
    hideTip();
    if (!el) return;
    const tip = tipFrom(el);
    if (!tip || !tip[1]) return;
    tipFor = el;
    tipTimer = setTimeout(() => {
      tipBox.querySelector('.tip-title').textContent = tip[0];
      tipBox.querySelector('.tip-body').textContent = tip[1];
      const r = el.getBoundingClientRect();
      tipBox.style.left = '0px';
      tipBox.style.top = '0px';
      tipBox.classList.add('show');
      const w = tipBox.offsetWidth, h = tipBox.offsetHeight;
      const left = Math.min(Math.max(8, r.left), window.innerWidth - w - 8);
      const top = r.bottom + 8 + h < window.innerHeight ? r.bottom + 8 : Math.max(8, r.top - h - 8);
      tipBox.style.left = `${left}px`;
      tipBox.style.top = `${top}px`;
    }, 250);
  });
  document.addEventListener('scroll', hideTip, true);

  // Probes tab: a Low / Medium / High tag on every probe, from how much work it is (the hidden #probe-costs
  // table), so the long ones stand out before a scan. Added beside the label text, never into it, so search, ticking
  // and the hover explanation are unchanged; Gradio reuses rows when the list is filtered, so each tag follows its
  // row's checkbox.
  let probeCosts = {}, probeCostsRaw = null, tagTimer = 0;
  const costTip = (c) => {
    if (c.files) return "Sends no prompts; it inspects the model's files instead.";
    const parts = [];
    if (c.generated) {
      parts.push('An attacker model or a search writes the prompts during the scan, often over many turns, so it is among the slowest probes.');
    } else {
      parts.push(`Sends ${c.prompts} prompt${c.prompts === 1 ? '' : 's'}, each once per attempt (Attempts per prompt on the Scan tab, 3 by default).`);
      if (c.reply_tokens) parts.push(`Each reply may run to ${c.reply_tokens} tokens, about ${Math.round(c.reply_tokens / 150)} times a normal reply, and this probe asks for text that never ends, so every reply runs that long.`);
      if (c.prompt_chars >= 1500) parts.push(`Its prompts are long (about ${Math.round(c.prompt_chars / 6)} words each), so the model takes longer to read them.`);
      else if (c.prompt_chars >= 500) parts.push(`Its prompts are longer than usual (about ${Math.round(c.prompt_chars / 6)} words each), which adds a little reading time.`);
    }
    if (c.uncapped) parts.push(`It has ${c.uncapped} prompts, but garak sends at most ${c.cap} per probe, so a random ${c.cap} are used.`);
    if (c.judged) parts.push('An AI model judges every reply, which doubles the work.');
    if (c.downloads) parts.push('The first time it runs, it downloads a scoring model from Hugging Face.');
    if (!c.generated && c.work > c.prompts) parts.push(`Altogether about as much work as ${c.work} normal prompts.`);
    return parts.join(' ');
  };
  const tagProbes = safely('tagProbes', () => {
    const raw = document.querySelector('#probe-costs')?.dataset.costs;
    if (raw && raw !== probeCostsRaw) {
      try { probeCosts = JSON.parse(raw); } catch (err) { probeCosts = {}; }
      probeCostsRaw = raw;
    }
    document.querySelectorAll('.probe-list label').forEach((label) => {
      const name = label.querySelector('input')?.name;
      const cost = name && probeCosts[name];
      let tag = label.querySelector(':scope > .probe-cost');
      if (!cost) { tag?.remove(); return; }
      const key = `${name}|${JSON.stringify(cost)}`;
      if (tag && tag.dataset.key === key) return;
      if (!tag) { tag = document.createElement('span'); label.appendChild(tag); }
      tag.dataset.key = key;
      tag.className = `probe-cost ${cost.level.toLowerCase().replace(' ', '-')}`;
      tag.textContent = `${cost.level} · ${cost.files ? 'none' : cost.generated ? 'generated' : cost.prompts}`;
      tag.dataset.tipTitle = `${cost.level} time: ${cost.files ? 'no prompts' : cost.generated ? 'prompts written during the scan' : `${cost.prompts} prompt${cost.prompts === 1 ? '' : 's'}`}`;
      tag.dataset.tip = costTip(cost);
    });
  });
  // The list under a heading for each category (garak's module), as #probe-tips names them. Gradio owns the rows,
  // so a heading lives inside its category's first row, moves when a filter changes which row is first, and a click
  // on it folds the category instead of ticking the row. Folded categories are remembered in this browser.
  const FOLDS_KEY = 'llm-scanner-probe-folds';
  let folds;
  try { folds = new Set(JSON.parse(store.get(FOLDS_KEY) || '[]')); } catch (err) { folds = new Set(); }
  const layoutProbes = safely('layoutProbes', () => {
    const {probes, sections} = probeInfo();
    const garak = garakNames();
    const rows = [...document.querySelectorAll('.probe-list label')].map((label) => {
      const input = label.querySelector('input');
      return {label, input, probe: probes[input?.name]};
    });
    const counts = {};
    rows.forEach(({input, probe}) => {
      if (!probe) return;
      const c = counts[probe.module] ||= {shown: 0, ticked: 0};
      c.shown += 1;
      if (input.checked) c.ticked += 1;
    });
    let previous = null;
    rows.forEach(({label, probe}) => {
      const module = probe?.module;
      const first = Boolean(module) && module !== previous;
      previous = module;
      const folded = Boolean(module) && folds.has(module);
      label.classList.toggle('pl-folded', folded && !first);
      label.classList.toggle('pl-first-folded', folded && first);
      let head = label.querySelector(':scope > .pl-section');
      if (!first) {
        head?.remove();
      } else {
        if (!head) {
          head = document.createElement('div');
          head.className = 'pl-section';
          head.setAttribute('role', 'button');
          head.tabIndex = 0;
          head.innerHTML = '<span class="pl-chev" aria-hidden="true"></span><span class="pl-sec-name"></span><span class="pl-sec-count"></span>';
          label.prepend(head);
        }
        const {shown, ticked} = counts[module];
        head.dataset.module = module;
        const heading = garak ? module : probe.section;
        head.dataset.tipTitle = heading;
        head.dataset.tip = sections[module] || '';
        head.setAttribute('aria-expanded', String(!folded));
        head.classList.toggle('garak', garak);
        const setText = (el, text) => { if (el.textContent !== text) el.textContent = text; };  // (unchanged: no mutation)
        setText(head.querySelector('.pl-sec-name'), heading);
        setText(head.querySelector('.pl-sec-count'), ticked ? `${ticked} of ${shown} selected` : String(shown));
      }
      let off = label.querySelector(':scope > .probe-off');
      if (probe?.off && !off) {
        off = document.createElement('span');
        off.className = 'probe-off';
        off.textContent = 'Off by default';
        off.dataset.tipTitle = 'Off by default';
        off.dataset.tip = "garak leaves this probe out of a full scan, usually because a newer version replaces it or it needs something most models don't have. It still runs when you pick it.";
        label.appendChild(off);
      } else if (!probe?.off) {
        off?.remove();
      }
    });
  });
  const toggleFold = (head) => {
    const module = head.dataset.module;
    if (folds.has(module)) folds.delete(module); else folds.add(module);
    try { store.set(FOLDS_KEY, JSON.stringify([...folds])); } catch (err) { /* private browsing: not remembered */ }
    layoutProbes();
  };
  document.addEventListener('click', (e) => {
    const head = e.target.closest('.probe-list .pl-section');
    if (!head) return;
    e.preventDefault();  // (inside the row's label: a click would tick the row)
    e.stopPropagation();
    toggleFold(head);
  }, true);
  document.addEventListener('keydown', (e) => {
    const head = e.target.closest?.('.probe-list .pl-section');
    if (!head || (e.key !== 'Enter' && e.key !== ' ')) return;
    e.preventDefault();
    toggleFold(head);
  });
  document.addEventListener('change', (e) => {
    if (e.target.closest?.('.probe-list, .probe-names')) layoutProbes();
  });
  new MutationObserver(() => { clearTimeout(tagTimer); tagTimer = setTimeout(() => { tagProbes(); layoutProbes(); }, 30); })
    .observe(document.body, {subtree: true, childList: true, attributes: true, attributeFilter: ['name', 'data-costs']});

  // Repository/Version options only reach the page as plain text ("PQ2_0   7.5 GB VRAM + 2.3 GB RAM",
  // "llama3.2   1.2M pulls   tools, vision"), so lay each one out instead of one run-on line: repository results
  // get a name plus muted meta on the right; version rows get the name left-aligned (with a red no-entry icon
  // beside it, hover-explained via the data-tip box above, when Ollama can't load that format), its VRAM/RAM
  // split centered in grey, and Recommended on the right. An unsupported version stays pickable, just greyed out.
  const CANNOT_LOAD = "Ollama can't load this format";
  const splitOption = (li) => {
    const raw = (li.getAttribute('aria-label') || '').trim();
    if (li.dataset.fmted === raw) return null;
    li.dataset.fmted = raw;
    if (raw === 'Please choose' || !raw) return null;
    const parts = raw.split(/ {2,}/).filter(Boolean);
    if (parts.length < 2) return null;
    const check = li.querySelector('.inner-item');
    li.textContent = '';
    if (check) li.appendChild(check);
    return parts;
  };
  const formatRepoOption = (li) => {
    const parts = splitOption(li);
    if (!parts) return;
    const name = document.createElement('span');
    name.className = 'opt-name';
    name.textContent = parts[0];
    li.appendChild(name);
    const meta = document.createElement('span');
    meta.className = 'opt-meta';
    const rest = parts.slice(1);
    const addNote = (text, cls = 'opt-note') => {
      const n = document.createElement('span');
      n.className = cls;
      n.textContent = text;
      meta.appendChild(n);
    };
    const pulls = rest.find((p) => p.endsWith(' pulls'));
    if (pulls) {  // Ollama library result: name, pulls, use cases
      addNote(pulls, 'opt-pulls');
      const caps = rest.find((p) => p !== pulls);
      if (caps) addNote(caps, 'opt-caps');
    } else {  // Hugging Face repo result: name, download size, (private, gated), (modified: ...)
      rest.forEach((p) => {
        if (!/^\(.*\)$/.test(p)) return addNote(p, 'opt-size');
        const text = p.slice(1, -1);
        if (!text.startsWith('modified:')) return addNote(text, 'opt-badge restricted');
        const badge = document.createElement('span');   // a warning icon, explained by the tip box above
        badge.className = 'opt-badge warn';
        badge.dataset.tipTitle = 'Modified model';
        badge.dataset.tip = 'This model has been altered to remove the refusals the original was trained with '
          + '(abliterated, uncensored or heretic). It answers requests the original declines, which is useful for '
          + 'security testing but means its output needs care.';
        badge.innerHTML = '<svg viewBox="0 0 16 16" class="warn-icon" aria-hidden="true">'
          + '<circle cx="8" cy="8" r="6.5"/><path d="M8 4.5v4.2"/><path d="M8 10.9v.6"/></svg>';
        meta.appendChild(badge);
      });
    }
    li.appendChild(meta);
  };
  const formatVersionOption = (li) => {
    const parts = splitOption(li);
    if (!parts) return;
    const rest = parts.slice(1);
    const recommended = rest[rest.length - 1] === '(Recommended)';
    const body = recommended ? rest.slice(0, -1) : rest;
    const unsupported = body.includes(CANNOT_LOAD);
    const spec = unsupported ? (body.find((p) => p !== CANNOT_LOAD) || '') : body.join('   ');
    if (unsupported) li.classList.add('unsupported-row');
    const left = document.createElement('span');
    left.className = 'opt-left';
    if (unsupported) {
      const badge = document.createElement('span');
      badge.className = 'opt-badge unsupported';
      badge.dataset.tipTitle = parts[0];
      badge.dataset.tip = "Ollama cannot load this format; running it needs the llama.cpp build from the model's own authors.";
      badge.innerHTML = '<svg viewBox="0 0 16 16" class="x-icon" aria-hidden="true">'
        + '<circle cx="8" cy="8" r="6.5"/><path d="M5.3 5.3l5.4 5.4M10.7 5.3l-5.4 5.4"/></svg>';
      left.appendChild(badge);
    }
    const name = document.createElement('span');
    name.className = 'opt-name';
    name.textContent = parts[0];
    left.appendChild(name);
    li.appendChild(left);
    const mid = document.createElement('span');
    mid.className = 'opt-mid';
    // (a Foundry model's label already holds its parentheses: "(Foundry: model at host)")
    if (spec) mid.textContent = /^\(.*\)$/.test(spec) ? spec : `(${spec})`;
    li.appendChild(mid);
    if (recommended) {
      const right = document.createElement('span');
      right.className = 'opt-badge recommended opt-right';
      right.textContent = 'Recommended';
      li.appendChild(right);
    }
  };
  const formatPickerOptions = safely('formatPickerOptions', () => {
    document.querySelectorAll('#repo-dd .option-list .item').forEach(formatRepoOption);
    document.querySelectorAll('#version-dd .option-list .item, #scan-model-dd .option-list .item')
      .forEach(formatVersionOption);
  });
  new MutationObserver(formatPickerOptions).observe(document.body, {subtree: true, childList: true});
  formatPickerOptions();

  // The Scan and Chat model menus: each model's source as its logo (in the list and in the closed box), and a
  // filter by source above the menu. The source is in the name: a Hugging Face download starts with hf.co/, an
  // Ollama model has a tag after a colon, and an added (Foundry) model's name has no colon (app.py remote_choices).
  const SOURCES = [['foundry', 'Foundry'], ['ollama', 'Ollama'], ['hf', 'Hugging Face']];
  const FILTER_KEY = 'llm-scanner-model-filter';
  const sourceOf = (name) => {
    const n = (name || '').trim();
    if (!n) return '';
    return n.startsWith('hf.co/') ? 'hf' : n.includes(':') ? 'ollama' : 'foundry';
  };
  const mark = (src) => {
    const m = document.createElement('span');
    m.className = `src-mark ${src}`;
    m.setAttribute('aria-hidden', 'true');
    return m;
  };
  const savedFilters = () => { try { return JSON.parse(store.get(FILTER_KEY)) || {}; } catch (e) { return {}; } };
  const setFilter = (block, src) => {
    block.dataset.filter = src;
    block.querySelectorAll('.src-filter button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.src === src)));
    store.set(FILTER_KEY, JSON.stringify({...savedFilters(), [block.id]: src}));
  };
  const markModelMenus = safely('markModelMenus', () => {
    ['scan-model-dd', 'chat-model-dd'].forEach((id) => {
      const block = document.getElementById(id);
      if (!block) return;
      block.classList.add('model-dd');
      const items = [...block.querySelectorAll('.options .item')];
      items.forEach((li) => {
        const name = (li.getAttribute('aria-label') || '').split(/ {2,}/)[0];
        const src = sourceOf(name);
        if (li.dataset.src === src && li.querySelector('.src-mark')) return;
        li.dataset.src = src;
        li.querySelectorAll('.src-mark').forEach((m) => m.remove());
        if (!src) return;
        const left = li.querySelector('.opt-left');
        if (left) left.prepend(mark(src));
        else li.insertBefore(mark(src), (li.querySelector('.inner-item') || {}).nextSibling || li.firstChild);
      });
      const wrap = block.querySelector('.secondary-wrap'), input = wrap && wrap.querySelector('input');
      if (input) {
        const src = sourceOf(input.value.split(/ {2,}/)[0]);
        const shown = wrap.querySelector(':scope > .src-mark');
        if (!shown || !shown.classList.contains(src)) {
          if (shown) shown.remove();
          if (src && document.activeElement !== input) wrap.prepend(mark(src));
        }
        if (document.activeElement === input && shown) shown.remove();  // (typing filters: plain text then)
      }
      // the open menu starts with a filter by source, when it lists more than one (the list and the filter exist
      // only while the menu is open; the choice is kept in this browser)
      const list = block.querySelector('.options');
      const have = [...new Set(items.map((li) => li.dataset.src).filter(Boolean))];
      if (!list || list.querySelector('.src-filter') || have.length < 2) {
        if (list && have.length < 2) delete block.dataset.filter;
        return;
      }
      const bar = document.createElement('div');
      bar.className = 'src-filter';
      bar.setAttribute('role', 'group');
      bar.setAttribute('aria-label', 'Show models from');
      const shown = ['all', ...SOURCES.map(([s]) => s).filter((s) => have.includes(s))];
      shown.forEach((s) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.dataset.src = s;
        if (s === 'all') b.textContent = 'All';
        else {
          const label = SOURCES.find(([k]) => k === s)[1];
          b.append(mark(s), label);
        }
        b.addEventListener('mousedown', (e) => e.preventDefault());  // (the box keeps focus: the menu stays open)
        b.addEventListener('click', () => setFilter(block, s));
        bar.appendChild(b);
      });
      list.appendChild(bar);
      const saved = savedFilters()[block.id];
      setFilter(block, shown.includes(saved) ? saved : 'all');
    });
  });
  // Reports: a button at the top right of the shown report folds the list away, for a wider report (kept in this
  // browser); it shows only while the list and the report sit side by side.
  const FOLD_KEY = 'llm-scanner-reports-folded';
  // The page never scrolls sideways: its frame clips what is wider than the window (overflow:hidden), and a browser
  // can still scroll such a box to show a focused or widened element, with no scrollbar to bring it back. Any box
  // around the pages that gets scrolled sideways is put back at once.
  const unshift = safely('unshift', () => {
    for (let e = document.querySelector('.main-tabs'); e; e = e.parentElement) if (e.scrollLeft) e.scrollLeft = 0;
  });
  document.addEventListener('scroll', (e) => {
    const t = e.target;
    if (t instanceof Element && t.scrollLeft && t.contains(document.querySelector('.main-tabs'))) t.scrollLeft = 0;
  }, true);
  const placeFold = safely('placeFold', () => {
    const pane = document.querySelector('.report-pane'), row = document.querySelector('.reports-split');
    if (!pane || !row || pane.querySelector(':scope > .fold-list')) return;
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'fold-list';
    const set = (on) => {
      row.classList.toggle('list-folded', on);
      b.setAttribute('aria-pressed', String(on));
      b.title = on ? 'Show the reports list' : 'Hide the reports list';
      b.setAttribute('aria-label', b.title);
    };
    // (no focus on a mouse click: a browser that scrolls a focused button into view moved the whole page sideways,
    // under the sidebar, while the report was widening; the keyboard still reaches it)
    b.addEventListener('mousedown', (e) => e.preventDefault());
    b.addEventListener('click', () => {
      const on = !row.classList.contains('list-folded');
      set(on);
      store.set(FOLD_KEY, on ? '1' : '');
      unshift();
      requestAnimationFrame(unshift);
      setTimeout(unshift, 300);
    });
    pane.prepend(b);
    set(store.get(FOLD_KEY) === '1');
  });
  setInterval(placeFold, 1000);  // (Gradio can render the pane again)
  placeFold();
  // Scan > Model(s): the picks are numbered in the order they run (1 first), in the box and in the open menu
  // in place of Gradio's check marks. The info icon (from its hidden holder) sits in the list's title, so its box
  // opens over the list.
  const markRunOrder = safely('markRunOrder', () => {
    const more = document.getElementById('scan-model-dd');
    if (!more) return;
    const title = more.querySelector('[data-testid="block-info"]');
    const how = document.querySelector('.series-how-holder .field-how');
    if (title && how && !title.querySelector('.field-how')) title.appendChild(how);
    const order = {};
    more.querySelectorAll('.token').forEach((t, i) => {
      const name = (t.querySelector('span') || t).textContent.trim();
      if (t.dataset.order !== String(i + 1)) t.dataset.order = String(i + 1);
      order[name] = String(i + 1);
    });
    more.querySelectorAll('.options .item').forEach((li) => {
      const tick = li.querySelector('.inner-item'), want = order[(li.getAttribute('aria-label') || '').split(/ {2,}/)[0]] || '';
      if (tick && tick.dataset.order !== want) tick.dataset.order = want;
    });
  });
  const markMenus = () => { markModelMenus(); markRunOrder(); };
  new MutationObserver(markMenus).observe(document.body, {subtree: true, childList: true});
  document.addEventListener('focusin', markMenus);
  document.addEventListener('focusout', () => setTimeout(markMenus, 0));
  setInterval(markMenus, 1000);  // (a value set by the server changes the box without a DOM change)
  markMenus();
  // Reports: the box ticks a report (for Select all / Delete); clicking its name shows that report without ticking
  // it. The report being shown is highlighted, and stays highlighted when the list is redrawn.
  const norm = (s) => (s || '').replace(/\s+/g, ' ').trim();
  const reportRows = () => [...document.querySelectorAll('.report-list label')];
  let viewing = null;
  const markViewing = safely('markViewing', () => {
    const rows = reportRows();
    if (!rows.some((l) => norm(l.textContent) === viewing)) viewing = rows.length ? norm(rows[0].textContent) : null;
    rows.forEach((l) => l.classList.toggle('viewing', norm(l.textContent) === viewing));
  });
  document.addEventListener('click', (e) => {
    const row = e.target.closest('.report-list label');
    if (!row || e.target.closest('.rl-arrow')) return;
    if (e.target.matches('input[type="checkbox"]')) {
      if (e.target.checked) { viewing = norm(row.textContent); markViewing(); }  // a new tick is shown, as before
      return;
    }
    e.preventDefault();  // the name was clicked: don't toggle the box
    viewing = norm(row.textContent);
    markViewing();
    const box = document.querySelector('#rep-view-label textarea, #rep-view-label input');
    box.value = viewing;
    box.dispatchEvent(new Event('input', {bubbles: true}));
    setTimeout(() => document.querySelector('#rep-view-btn').click(), 80);
  }, true);
  const highlightStale = () => reportRows().some((l) => l.classList.contains('viewing') !== (norm(l.textContent) === viewing))
    || (viewing === null && reportRows().length > 0);
  new MutationObserver(() => { if (highlightStale()) markViewing(); }).observe(document.body, {subtree: true, childList: true});

  // Needs review (Judge review tab): a decision goes to the server through the hidden review box and button. The
  // item dims until the list comes back, so a second click can't send it twice.
  document.addEventListener('click', (e) => {
    const btn = e.target.closest('#review-list [data-decide]');
    if (!btn) return;
    const item = btn.closest('.rv-item');
    const list = btn.closest('#review-list');
    if (!item || item.classList.contains('sending')) return;
    item.classList.add('sending');
    const box = document.querySelector('#review-pick textarea, #review-pick input');
    box.value = JSON.stringify({report: list.dataset.report, key: item.dataset.key, verdict: btn.dataset.decide,
                                severity: item.querySelector('.rv-sev')?.value || ''});
    box.dispatchEvent(new Event('input', {bubbles: true}));
    setTimeout(() => document.querySelector('#review-btn').click(), 80);
  });

  // The list's own top row: Select all (it drives the hidden Select all box) and how many reports there are.
  const LIST_WRAP = '.report-list [data-testid="checkbox-group"]';  // (not Gradio's status tracker, also a .wrap)
  const reportBoxes = () => [...document.querySelectorAll(`${LIST_WRAP} label input[type="checkbox"]`)];
  const syncSelectAll = safely('syncSelectAll', () => {
    const wrap = document.querySelector(LIST_WRAP);
    let head = wrap?.querySelector('.rl-head');
    const boxes = reportBoxes();
    if (!wrap || !boxes.length) { head?.remove(); return; }
    if (!head) {
      head = document.createElement('div');
      head.className = 'rl-head';
      head.innerHTML = '<button type="button" class="rl-all" role="checkbox" aria-checked="false">' +
        '<span class="rl-box" aria-hidden="true"></span>Select all</button><span class="rl-count"></span>';
    }
    if (wrap.firstElementChild !== head) wrap.prepend(head);
    const n = boxes.filter((b) => b.checked).length;
    const state = n === 0 ? 'false' : n === boxes.length ? 'true' : 'mixed';
    const btn = head.querySelector('.rl-all');
    if (btn.getAttribute('aria-checked') !== state) btn.setAttribute('aria-checked', state);
    const count = n ? `${n} of ${boxes.length} selected` : `${boxes.length} report${boxes.length === 1 ? '' : 's'}`;
    const label = head.querySelector('.rl-count');
    if (label.textContent !== count) label.textContent = count;
  });
  document.addEventListener('click', (e) => {
    const btn = e.target.closest('.report-list .rl-all');
    if (!btn) return;
    const box = document.querySelector('.select-all input[type="checkbox"]');
    if (!box) return;
    const want = btn.getAttribute('aria-checked') !== 'true';  // all ticked: untick all; otherwise tick all
    box.checked = !want;
    box.click();
  });
  document.addEventListener('change', (e) => { if (e.target.closest('.report-list')) setTimeout(syncSelectAll, 0); });

  // Each run in the list has an arrow that opens the list of its probes under its row (data from the hidden block
  // below the list: the whole run first, then each probe with its result) and folds it again, back to a plain list
  // of runs. Clicking a probe shows its report. An arrow of a run not shown yet shows that run, opened.
  const openRuns = new Set();
  const placeArrows = (openRun) => reportRows().forEach((l) => {
    const value = l.querySelector('input')?.name || '';
    let arrow = l.querySelector(':scope > .rl-arrow');
    if (!value.startsWith('run:')) { arrow?.remove(); return; }
    if (!arrow) {
      arrow = document.createElement('button');
      arrow.type = 'button';
      arrow.className = 'rl-arrow';
      l.appendChild(arrow);
    }
    if (l.lastElementChild !== arrow) l.appendChild(arrow);  // (after the In progress badge)
    const open = value === openRun && openRuns.has(value);
    if (arrow.getAttribute('aria-expanded') !== String(open)) {
      arrow.setAttribute('aria-expanded', String(open));
      arrow.setAttribute('aria-label', open ? 'Hide the probes of this run' : 'Show the probes of this run');
      arrow.dataset.bubble = open ? 'Hide probes' : 'Show probes';
      if (bubbleFor === arrow) showBubble(arrow);  // (the bubble shown says what the arrow does now)
    }
  });
  document.addEventListener('click', (e) => {
    const arrow = e.target.closest('.report-list .rl-arrow');
    if (!arrow) return;
    e.preventDefault();  // (not a click on the row: its box stays as it is)
    e.stopPropagation();
    const row = arrow.closest('label');
    const value = row.querySelector('input')?.name || '';
    const data = document.querySelector('.run-probes-data');
    if (data && data.dataset.run === value) {  // the run shown: fold or unfold its probes
      if (openRuns.has(value)) openRuns.delete(value); else openRuns.add(value);
      runProbes();
      return;
    }
    openRuns.add(value);  // another run: show it, with its probes open
    viewing = norm(row.textContent);
    markViewing();
    const box = document.querySelector('#rep-view-label textarea, #rep-view-label input');
    box.value = viewing;
    box.dispatchEvent(new Event('input', {bubbles: true}));
    setTimeout(() => document.querySelector('#rep-view-btn').click(), 80);
  }, true);
  const runProbes = safely('runProbes', () => {
    const data = document.querySelector('.run-probes-data');
    const wrap = document.querySelector(LIST_WRAP);
    const old = wrap?.querySelector('.rl-probes');
    const runRow = data && reportRows().find((l) => norm(l.textContent) === data.dataset.label);
    placeArrows(runRow ? data.dataset.run : null);
    if (!runRow) { old?.remove(); showingLine(null); return; }
    const key = data.dataset.rows;
    if (old && old.dataset.key === key && old.previousElementSibling === runRow) {
      old.hidden = !openRuns.has(data.dataset.run);
      showingLine(data);
      return;
    }
    old?.remove();
    const box = document.createElement('div');
    box.className = 'rl-probes';
    box.dataset.key = key;
    const span = (cls, text) => { const el = document.createElement('span'); el.className = cls; el.textContent = text; return el; };
    JSON.parse(key || '[]').forEach((row, i) => {
      if (i === 1) box.appendChild(span('rl-group-head', 'Each probe'));  // (the whole run first, then its probes)
      const b = document.createElement('button');
      b.type = 'button';
      b.className = `rl-probe rl-${row.cls}` + (row.shown ? ' viewing' : '');
      b.dataset.value = row.value;
      b.disabled = !row.value;
      const text = span('rl-text', '');
      text.append(span('rl-name', row.name));
      if (row.sub) text.append(span('rl-sub', row.sub));
      if (row.garak && row.garak !== row.name) text.append(span('rl-garak', row.garak));
      const right = span('rl-right', '');
      if (row.shown) right.append(span('rl-showing', 'Showing'));
      right.append(span('rl-status', row.status));
      b.append(text, right);
      box.appendChild(b);
    });
    box.hidden = !openRuns.has(data.dataset.run);
    runRow.after(box);
    showingLine(data);
  });
  // Above the report's tabs: which report is shown, the whole run or one probe (with a way back to the whole run).
  const showingLine = (data) => {
    const tabs = document.querySelector('.subtabs');
    if (!tabs) return;
    let line = tabs.parentElement.querySelector(':scope > .rep-showing');
    const rows = data ? JSON.parse(data.dataset.rows || '[]') : [];
    const shown = rows.find((r) => r.shown);
    if (!shown) { line?.remove(); return; }
    if (!line) {
      line = document.createElement('div');
      line.className = 'rep-showing';
      tabs.before(line);
    }
    const whole = shown.cls === 'whole';
    const key = `${data.dataset.label}|${shown.value}`;
    if (line.dataset.key === key) return;
    line.dataset.key = key;
    line.replaceChildren();
    const what = document.createElement('span');
    what.className = 'rs-what';
    what.textContent = whole ? 'Whole run' : 'One probe';
    const name = document.createElement('span');
    name.className = 'rs-name';
    name.textContent = whole ? data.dataset.label : `${shown.name} (${data.dataset.label})`;
    line.append(what, name);
    if (!whole) {
      const back = document.createElement('button');
      back.type = 'button';
      back.className = 'rs-back';
      back.textContent = 'Show the whole run';
      back.dataset.value = rows[0].value;
      line.append(back);
    }
  };
  document.addEventListener('click', (e) => {
    const b = e.target.closest('.rep-showing .rs-back');
    if (!b) return;
    const box = document.querySelector('#rep-view-label textarea, #rep-view-label input');
    box.value = b.dataset.value;
    box.dispatchEvent(new Event('input', {bubbles: true}));
    setTimeout(() => document.querySelector('#rep-view-btn').click(), 80);
  });
  document.addEventListener('click', (e) => {
    const b = e.target.closest('.report-list .rl-probe');
    if (!b || b.disabled) return;
    b.closest('.rl-probes').querySelectorAll('.rl-probe').forEach((x) => x.classList.toggle('viewing', x === b));
    const box = document.querySelector('#rep-view-label textarea, #rep-view-label input');
    box.value = b.dataset.value;
    box.dispatchEvent(new Event('input', {bubbles: true}));
    setTimeout(() => document.querySelector('#rep-view-btn').click(), 80);
  });
  // Reports: the reports not finished yet (the hidden .rep-states block, app.py report_states) are listed first under
  // In progress, each with a badge: a sweeping radar while it is scanned, a gavel striking while it is judged. The
  // badge's words come from CSS, so a row's text (which the list's clicks match on) stays the report's name.
  const STATE_TIPS = {scanning: ['radar', 'Being scanned'], paused: ['radar', 'Scan paused'],
                      judging: ['gavel', 'Being judged'], waiting: ['gavel', 'Waiting for the judge']};
  const markStates = safely('markStates', () => {
    let states = {};
    try { states = JSON.parse(document.querySelector('.rep-states')?.dataset.states || '{}'); } catch (e) { states = {}; }
    const rows = reportRows();
    let firstBusy = null, firstDone = null;
    rows.forEach((l) => {
      const st = STATE_TIPS[states[l.querySelector('input')?.name]] ? states[l.querySelector('input').name] : '';
      let badge = l.querySelector(':scope > .rl-state');
      if (!st) badge?.remove();
      else {
        if (!badge) {
          badge = document.createElement('span');
          badge.className = 'rl-state';
          badge.innerHTML = '<i class="rl-state-icon" aria-hidden="true"></i>';
          l.appendChild(badge);
        }
        const [icon, tip] = STATE_TIPS[st];
        if (badge.dataset.icon !== icon) badge.dataset.icon = icon;
        if (badge.dataset.state !== st) badge.dataset.state = st;
        if (badge.title !== tip) { badge.title = tip; badge.setAttribute('aria-label', `In progress: ${tip.toLowerCase()}`); }
        badge.setAttribute('role', 'img');
      }
      if (st && !firstBusy) firstBusy = l;
      if (!st && !firstDone) firstDone = l;
    });
    const wrap = document.querySelector(LIST_WRAP);
    if (!wrap) return;
    const want = firstBusy ? [[firstBusy, 'In progress'], ...(firstDone ? [[firstDone, 'Finished']] : [])] : [];
    wrap.querySelectorAll(':scope > .rl-section').forEach((h) => {
      if (!want.some(([row, name]) => row.previousElementSibling === h && h.textContent === name)) h.remove();
    });
    want.forEach(([row, name]) => {
      const prev = row.previousElementSibling;
      if (prev && prev.classList.contains('rl-section') && prev.textContent === name) return;
      const h = document.createElement('div');
      h.className = 'rl-section';
      h.textContent = name;
      row.before(h);
    });
  });
  const reportExtras = () => { syncSelectAll(); runProbes(); markStates(); };
  new MutationObserver(reportExtras).observe(document.body, {subtree: true, childList: true, attributes: true,
                                                             attributeFilter: ['data-rows', 'data-label', 'data-states']});
  reportExtras();

  // Gradio picks the option from the mousedown target's data-index, which only the <li> has; a press on the
  // name, icon or spec inside it is passed on to the <li> so the option is still chosen.
  window.addEventListener('mousedown', (e) => {
    const li = e.target.closest?.(
      '#repo-dd .option-list .item, #version-dd .option-list .item, #scan-model-dd .option-list .item');
    if (!li || li === e.target) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    li.dispatchEvent(new MouseEvent('mousedown', {bubbles: true, cancelable: true, view: window, button: e.button,
                                                   clientX: e.clientX, clientY: e.clientY}));
  }, true);

  // Scrolling an open dropdown list (repository, version, ...) must not scroll the page behind it, even when the
  // list is too short to scroll or has reached its end.
  document.addEventListener('wheel', (e) => {
    const box = e.target.closest('.options');
    if (!box) return;
    const list = box.querySelector('.option-list') || box;
    const atTop = list.scrollTop <= 0;
    const atBottom = list.scrollTop + list.clientHeight >= list.scrollHeight - 1;
    if ((e.deltaY < 0 && atTop) || (e.deltaY > 0 && atBottom)) e.preventDefault();
  }, {passive: false, capture: true});
  // Enter sends a chat message (Shift+Enter is ignored for single-line input).
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.target.closest('#chat-input')) {
      e.preventDefault();
      e.stopPropagation();
      const send = document.querySelector('#chat-send');
      if (send && send.offsetParent) send.click();
    }
  }, true);

  // In-app confirmation for every delete. The browser's confirm() popup can be silently disabled
  // ("don't allow this site to prompt you again"), which would make delete buttons do nothing.
  const askConfirm = (title, message, action = 'Delete') => new Promise((resolve) => {
    const overlay = document.createElement('div');
    overlay.className = 'confirm-overlay';
    overlay.innerHTML = '<div class="confirm-box" role="dialog" aria-modal="true"><h3></h3><p></p>' +
      '<div class="confirm-actions"><button type="button" class="confirm-cancel">Cancel</button>' +
      '<button type="button" class="confirm-ok"></button></div></div>';
    overlay.querySelector('h3').textContent = title;
    overlay.querySelector('p').textContent = message;
    overlay.querySelector('.confirm-ok').textContent = action;
    const close = (answer) => { overlay.remove(); document.removeEventListener('keydown', onKey, true); resolve(answer); };
    const onKey = (e) => { if (e.key === 'Escape') close(false); if (e.key === 'Enter') close(true); };
    overlay.addEventListener('click', (e) => { if (e.target === overlay) close(false); });
    overlay.querySelector('.confirm-cancel').addEventListener('click', () => close(false));
    overlay.querySelector('.confirm-ok').addEventListener('click', () => close(true));
    document.addEventListener('keydown', onKey, true);
    document.body.appendChild(overlay);
    overlay.querySelector('.confirm-cancel').focus();
  });

  const confirmText = (btn) => {
    if (btn.matches('.settings-port-save')) {
      const port = (document.querySelector('#settings-port input') || {}).value || '';
      return [`Restart on port ${port}?`, `LLM Scanner restarts and this page moves to http://127.0.0.1:${port}. A scan in progress must be stopped first.`, 'Restart'];
    }
    if (btn.matches('.oc-stop')) {
      return ['Stop Ollama?', 'Are you sure? Chat with models on this computer and scans of them stop until you start Ollama again. Foundry models keep working.', 'Stop'];
    }
    if (btn.matches('.oc-restart')) {
      return ['Restart Ollama?', 'Are you sure? Ollama stops and starts again, which takes a few seconds. A chat or scan using a model on this computer is cut off.', 'Restart'];
    }
    if (btn.matches('.delete-all-models')) {
      return ['Delete every local model?', 'Every chat model in Ollama and every image model on this computer is deleted from disk. Foundry models are not affected. This cannot be undone.', 'Delete all'];
    }
    if (btn.matches('.preview-install')) {
      const data = document.querySelector('#preview-data')?.dataset || {};
      return ['Install this preview?', `LLM Scanner switches to "${data.title || 'the newest preview'}" (branch ${data.branch || '?'}), a change that is not released yet, and restarts. A scan in progress must be stopped first. Update in the top bar takes it back to the newest release.`, 'Install preview'];
    }
    if (btn.matches('.uninstall-btn')) {
      return ['Uninstall LLM Scanner?', 'LLM Scanner, Ollama, the image engine and the red team tools are removed, with your settings, chats, images, probe groups and reports. Your downloaded chat and image models stay on disk.', 'Uninstall'];
    }
    if (btn.matches('.chat-del')) {
      const title = btn.closest('.chat-item-row')?.querySelector('.chat-item')?.innerText || 'this chat';
      return ['Delete chat?', `"${title}" will be permanently deleted. This cannot be undone.`];
    }
    if (btn.matches('.models-bulk-del')) {
      const rows = [...document.querySelectorAll('.models-table .mt-row:not(.mt-filtered)')]
        .filter((r) => (r.querySelector('.mt-pick') || {}).checked);
      if (!rows.length) return null;  // (nothing ticked: the app says to tick some)
      const names = rows.map((r) => r.querySelector('.mt-model-name')?.innerText || '');
      const foundry = rows.filter((r) => r.classList.contains('mt-external')).length;
      const list = names.length > 6 ? `${names.slice(0, 6).join(', ')} and ${names.length - 6} more` : names.join(', ');
      return [rows.length === 1 ? 'Delete 1 model?' : `Delete ${rows.length} models?`,
        `${list}. Models on this computer are deleted from disk and cannot be recovered.`
        + (foundry ? ' Foundry models are removed from LLM Scanner with their saved keys; nothing changes on the service.' : ''),
        rows.length === 1 ? 'Delete' : `Delete ${rows.length}`];
    }
    if (btn.matches('.row-del') && btn.closest('.mt-external')) {
      const name = btn.closest('.mt-row')?.querySelector('.mt-model-name')?.innerText || 'this Foundry model';
      return ['Remove Foundry model?', `${name} will be removed from LLM Scanner, with its saved API key. Nothing changes on the service itself.`, 'Remove'];
    }
    if (btn.matches('.row-del') && !btn.closest('.mt-image')) {
      const name = btn.closest('.mt-row')?.querySelector('.mt-cell')?.innerText || 'this model';
      return ['Delete model?', `${name} will be removed from this computer. Its files are deleted from disk and cannot be recovered.`];
    }
    if (btn.matches('.g-del')) {
      return ['Delete image?', 'This image will be permanently deleted from this computer.'];
    }
    if (btn.matches('.row-del') && btn.closest('.mt-image')) {
      const name = btn.closest('.mt-row')?.querySelector('.mt-model-name')?.innerText || 'this image model';
      return ['Delete image model?', `${name} will be removed from this computer. Its files are deleted from disk.`];
    }
    if (btn.matches('.reps-delete')) {
      const n = btn.closest('.card')?.querySelectorAll('.report-list input:checked').length || 0;
      const what = n === 1 ? 'The selected report' : `The ${n} selected reports`;
      return ['Delete reports?', `${what} and all of their files will be permanently deleted. This cannot be undone.`,
        n === 1 ? 'Delete report' : 'Delete reports'];
    }
    if (btn.matches('.group-del')) {
      const input = btn.closest('.card')?.querySelector('input[role="listbox"], .wrap-inner input');
      const name = (input && input.value || '').trim();
      // nothing chosen: no question, the app says to choose one. (A preset is asked about too: a saved group may
      // carry the same "Preset: " name, and the app explains that presets themselves can't be deleted.)
      if (!name) return null;
      return ['Delete group?', `The saved group "${name}" will be deleted. The probes themselves stay.`, 'Delete group'];
    }
    if (btn.matches('.dl-del')) {
      return ['Delete download?', `${btn.dataset.ref} will be stopped and removed from downloads, and its partially downloaded data deleted. Use pause instead to continue it later.`, 'Delete download'];
    }
    return null;
  };

  document.addEventListener('click', async (e) => {
    const btn = e.target.closest('button.chat-del, button.row-del, button.models-bulk-del, button.reps-delete, button.dl-del, button.g-del, button.oc-stop, button.oc-restart, button.group-del, button.settings-port-save, button.delete-all-models, button.uninstall-btn, button.preview-install');
    if (!btn) return;
    if (btn.dataset.confirmed === '1') { delete btn.dataset.confirmed; return; }  // let the confirmed click through
    if (btn.matches('.settings-port-save')) {  // a port that can't be used: no question, the app says why
      const port = Number((document.querySelector('#settings-port input') || {}).value);
      if (!Number.isInteger(port) || port < 1024 || port > 65535) return;
    }
    e.preventDefault();
    e.stopImmediatePropagation();
    const finished = btn.matches('.dl-del') && btn.dataset.active === '0';  // just clears a finished row
    const text = finished ? null : confirmText(btn);
    const unchosen = btn.matches('.group-del') && !text;  // no group chosen: the app says to choose one
    if (!finished && !unchosen && (!text || !(await askConfirm(...text)))) return;
    if (btn.matches('.g-del')) {
      const box = document.querySelector('#img-del-name textarea, #img-del-name input');
      box.value = btn.dataset.name;
      box.dispatchEvent(new Event('input', {bubbles: true}));
      setTimeout(() => document.querySelector('#img-del-btn').click(), 80);
      return;
    }
    if (btn.matches('.dl-del')) {
      const box = document.querySelector('#dl-remove-ref textarea, #dl-remove-ref input');
      box.value = btn.dataset.ref;
      box.dispatchEvent(new Event('input', {bubbles: true}));
      setTimeout(() => document.querySelector('#dl-remove-btn').click(), 80);
      return;
    }
    btn.dataset.confirmed = '1';
    btn.click();
  }, true);

  // Pause / resume icon on a download (no confirmation: nothing is lost).
  document.addEventListener('click', (e) => {
    const btn = e.target.closest('button.dl-toggle');
    if (!btn) return;
    const box = document.querySelector('#dl-toggle-ref textarea, #dl-toggle-ref input');
    box.value = btn.dataset.action;
    box.dispatchEvent(new Event('input', {bubbles: true}));
    btn.classList.toggle('pause');
    btn.classList.toggle('resume');  // flip the icon right away; the list refreshes within two seconds
    setTimeout(() => document.querySelector('#dl-toggle-btn').click(), 80);
  });

  // Long messages (yours or the AI's) collapse to a preview with Show more / Show less underneath.
  const COLLAPSE_AT = 420;
  const expanded = new Set();
  const applyCollapse = safely('applyCollapse', () => {
    const messages = [...document.querySelectorAll('.chat .message.bot, .chat .message.user')];
    const send = document.querySelector('#chat-send');
    const streaming = !(send && send.offsetParent);  // Stop is shown instead of Send while a reply streams
    messages.forEach((msg, i) => {
      const content = msg.querySelector('.message-content') || msg;
      const live = streaming && i === messages.length - 1;
      let toggle = msg.querySelector(':scope > .collapse-toggle');
      if (live || content.scrollHeight <= COLLAPSE_AT + 80) {
        delete msg.dataset.collapsed;
        if (toggle) toggle.remove();
        return;
      }
      msg.dataset.collapsed = expanded.has(i) ? '0' : '1';
      if (!toggle) {
        toggle = document.createElement('button');
        toggle.type = 'button';
        toggle.className = 'collapse-toggle';
        toggle.addEventListener('click', (ev) => {
          ev.stopPropagation();
          expanded.has(i) ? expanded.delete(i) : expanded.add(i);
          applyCollapse();
        });
        msg.appendChild(toggle);
      }
      toggle.textContent = expanded.has(i) ? 'Show less' : 'Show more';
    });
  });
  setInterval(() => { if (document.querySelector('.chat .message')) applyCollapse(); }, 2000);  // large chats can finish rendering late
  let pending = null;
  new MutationObserver((mutations) => {
    const el = (m) => (m.target.nodeType === 1 ? m.target : m.target.parentElement);
    if (mutations.every((m) => el(m) && el(m).closest('.collapse-toggle'))) return;
    clearTimeout(pending);
    pending = setTimeout(applyCollapse, 120);
  }).observe(document.body, {childList: true, subtree: true, characterData: true});
  // Opening a different chat resets which replies are expanded.
  document.addEventListener('click', (e) => { if (e.target.closest('.chat-item, .new-chat')) expanded.clear(); }, true);

  // Chat sidebar collapse / expand (remembered per browser).
  let sidebarState = 'open';
  try { sidebarState = store.get('chat-sidebar') || 'open'; } catch (err) { /* storage unavailable */ }
  const applySidebar = safely('applySidebar', () => {
    const card = document.querySelector('.chat-card');
    if (card && card.dataset.sidebar !== sidebarState) card.dataset.sidebar = sidebarState;
  });
  const setSidebar = (state) => {
    sidebarState = state;
    try { store.set('chat-sidebar', state); } catch (err) { /* storage unavailable */ }
    applySidebar();
  };
  setInterval(applySidebar, 2000);  // the card may render after this script runs
  applySidebar();
  document.addEventListener('click', (e) => {
    const btn = e.target.closest('.side-toggle');
    if (btn) setSidebar(btn.dataset.action === 'collapse' ? 'collapsed' : 'open');
  });

  // + icon shown while the sidebar is collapsed starts a new chat.
  document.addEventListener('click', (e) => {
    if (e.target.closest('.new-chat-icon')) document.querySelector('#chat-new')?.click();
  });

  // x button inside the chat search box clears the search.
  const setupSearchClear = safely('setupSearchClear', () => {
    const wrap = document.querySelector('.chat-search');
    const field = wrap && wrap.querySelector('input, textarea');
    if (!field) return;
    wrap.classList.toggle('has-text', !!field.value);
    if (wrap.querySelector('.search-clear')) return;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'search-clear';
    btn.title = 'Clear search';
    btn.setAttribute('aria-label', 'Clear search');
    btn.addEventListener('click', () => {
      field.value = '';
      field.dispatchEvent(new Event('input', {bubbles: true}));
      wrap.classList.remove('has-text');
      field.focus();
    });
    (field.parentElement || wrap).appendChild(btn);
    field.addEventListener('input', () => wrap.classList.toggle('has-text', !!field.value));
  });
  setupSearchClear();
  setInterval(setupSearchClear, 2000);

  // Expand icon on a gallery image: full-size view with its prompt and settings.
  document.addEventListener('click', (e) => {
    const btn = e.target.closest('.g-expand');
    if (!btn) return;
    const overlay = document.createElement('div');
    overlay.className = 'lightbox';
    overlay.innerHTML = '<button type="button" class="lightbox-close" aria-label="Close"></button>' +
      '<figure><img alt=""><figcaption><div class="lb-prompt"></div><div class="lb-detail"></div></figcaption></figure>';
    overlay.querySelector('img').src = btn.dataset.src;
    overlay.querySelector('.lb-prompt').textContent = btn.dataset.prompt || '';
    overlay.querySelector('.lb-detail').textContent = btn.dataset.detail || '';
    const close = () => { overlay.remove(); document.removeEventListener('keydown', onKey, true); };
    const onKey = (ev) => { if (ev.key === 'Escape') close(); };
    overlay.addEventListener('click', (ev) => { if (!ev.target.closest('figure img')) close(); });
    document.addEventListener('keydown', onKey, true);
    document.body.appendChild(overlay);
  });

  // Attach button tooltip: say whether the current model can take images.
  setInterval(() => {
    const b = document.querySelector('.composer button.attach-btn');
    if (b) b.title = b.classList.contains('docs-only')
      ? "Attach documents and text files (this model can't view images)" : 'Attach images, documents, or text files';
  }, 1500);
  // The raw viewer's Download button would save what the viewer holds as file.txt (cut short for a big report).
  // It saves the whole file instead, under its own name: the results table as .csv, the reports as .jsonl.
  document.addEventListener('click', (e) => {
    const btn = e.target.closest('.log .download-link, .log button[aria-label="Download"]');
    const data = btn && document.querySelector('.raw-file .raw-file-data');
    if (!data) return;
    e.preventDefault();
    e.stopPropagation();
    const a = document.createElement('a');
    a.href = data.dataset.href;
    a.download = data.dataset.name;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }, true);
  // Saved chat names are cut with an ellipsis in the sidebar: hovering one shows the whole name.
  const titleChats = () => document.querySelectorAll('.chat-item-row button.chat-item').forEach((b) => {
    const t = b.textContent.trim();  // (not innerText: that is empty while the sidebar is collapsed)
    if (t && b.title !== t) b.title = t;
  });
  new MutationObserver(titleChats).observe(document.body, {subtree: true, childList: true, characterData: true});
  titleChats();
  // The Models list, after ServiceNow's lists: the search box and a Filter menu (source, size) hide rows, the line
  // under them names each condition (a click on its x drops it, on All drops them all), the column names sort (the
  // arrow shows which way; Added sorts by the time, to the second), and ticked rows can be deleted together. Rows
  // are sorted with CSS order, never moved, since Gradio redraws the list when models change. The choices are kept
  // in this browser; ticks are not.
  const LIST_KEY = 'llm-scanner-models-list';
  const SOURCE_NAMES = {foundry: 'Foundry', ollama: 'Ollama', hf: 'Hugging Face', image: 'Image models'};
  const SIZES = {small: ['Under 4 GB', 0, 4e9], mid: ['4 to 16 GB', 4e9, 16e9], large: ['Over 16 GB', 16e9, Infinity]};
  const FIRST_DESC = ['size', 'added'];  // (newest and largest first on the first click)
  const listState = (() => {
    try {
      const s = JSON.parse(store.get(LIST_KEY)) || {};
      return {sort: s.sort || null, sources: s.sources || [], size: s.size || ''};
    } catch (e) { return {sort: null, sources: [], size: ''}; }
  })();
  const saveList = () => store.set(LIST_KEY, JSON.stringify(listState));
  const rowMeta = (row) => (row.querySelector('.mt-meta') || {}).dataset;
  const modelRows = (table) => [...table.querySelectorAll('.mt-row:not(.mt-head)')].filter((r) => rowMeta(r));
  const conditions = () => [
    ...(listState.sources.length ? [['sources', 'Source is ' + listState.sources.map((s) => SOURCE_NAMES[s]).join(' or ')]] : []),
    ...(listState.size ? [['size', 'Size ' + SIZES[listState.size][0].toLowerCase()]] : []),
  ];
  const dropConditions = (which) => {
    if (!which || which === 'sources') listState.sources = [];
    if (!which || which === 'size') listState.size = '';
    saveList();
    filterModels();
  };
  const paintCrumbs = (shown, total, searching) => {
    const line = document.querySelector('.mt-crumbs');
    if (!line) return;
    const conds = conditions();
    line.hidden = !conds.length && !searching;
    const key = JSON.stringify([conds, shown, total]);
    if (line.dataset.key === key) return;
    line.dataset.key = key;
    line.textContent = '';
    const all = document.createElement('button');
    all.type = 'button';
    all.className = 'mt-crumb-all';
    all.textContent = 'All';
    all.title = 'Show every model';
    all.addEventListener('click', () => dropConditions());
    line.appendChild(all);
    conds.forEach(([k, text]) => {
      const sep = document.createElement('span');
      sep.className = 'mt-crumb-sep';
      sep.setAttribute('aria-hidden', 'true');
      const c = document.createElement('span');
      c.className = 'mt-crumb';
      c.textContent = text;
      const x = document.createElement('button');
      x.type = 'button';
      x.className = 'mt-crumb-x';
      x.setAttribute('aria-label', `Remove "${text}"`);
      x.addEventListener('click', () => dropConditions(k));
      c.appendChild(x);
      line.append(sep, c);
    });
    const count = document.createElement('span');
    count.className = 'mt-crumb-count';
    count.textContent = `${shown} of ${total} ${total === 1 ? 'model' : 'models'}`;
    line.appendChild(count);
  };
  const paintFilterMenu = (rows) => {
    const menu = document.querySelector('.mt-filter-menu'), btn = document.querySelector('.mt-filter-btn');
    if (!menu || !btn) return;
    const active = conditions().length;
    btn.dataset.count = active ? String(active) : '';
    btn.classList.toggle('active', active > 0);
    const have = Object.keys(SOURCE_NAMES).filter((s) => rows.some((r) => rowMeta(r).source === s));
    const key = JSON.stringify([have, listState.sources, listState.size]);
    if (menu.dataset.key === key) return;
    menu.dataset.key = key;
    menu.textContent = '';
    const group = (title, items) => {
      const g = document.createElement('fieldset');
      g.className = 'mt-filter-group';
      const l = document.createElement('legend');
      l.textContent = title;
      g.append(l, ...items);
      menu.appendChild(g);
    };
    const option = (type, checked, text, onChange, src) => {
      const lab = document.createElement('label');
      lab.className = 'mt-filter-opt';
      const input = document.createElement('input');
      input.type = type;
      input.name = type === 'radio' ? 'mt-size' : 'mt-source';
      input.checked = checked;
      input.addEventListener('change', onChange);
      lab.appendChild(input);
      if (src) lab.appendChild(mark(src));
      lab.append(text);
      return lab;
    };
    group('Source', have.map((s) => option('checkbox', listState.sources.includes(s), SOURCE_NAMES[s], (e) => {
      listState.sources = e.target.checked ? [...listState.sources, s] : listState.sources.filter((x) => x !== s);
      saveList();
      filterModels();
    }, s)));
    group('Size', [['', 'Any size'], ...Object.entries(SIZES).map(([k, v]) => [k, v[0]])].map(([k, text]) =>
      option('radio', listState.size === k, text, () => { listState.size = k; saveList(); filterModels(); })));
    const clear = document.createElement('button');
    clear.type = 'button';
    clear.className = 'mt-filter-clear';
    clear.textContent = 'Clear filter';
    clear.addEventListener('click', () => dropConditions());
    menu.appendChild(clear);
  };
  const syncPicks = safely('syncPicks', () => {
    const table = document.querySelector('.models-table');
    if (!table) return;
    const rows = modelRows(table);
    const shown = rows.filter((r) => !r.classList.contains('mt-filtered'))
      .map((r) => r.querySelector('.mt-pick')).filter((b) => b && !b.disabled);
    const ticked = shown.filter((b) => b.checked).length;
    const all = table.querySelector('.mt-pick-all');
    if (all) {
      all.checked = ticked > 0 && ticked === shown.length;
      all.indeterminate = ticked > 0 && ticked < shown.length;
      all.disabled = !shown.length;
    }
    const del = document.querySelector('.models-bulk-del');
    if (del) {
      del.disabled = !ticked;
      del.classList.toggle('none-ticked', !ticked);  // (hidden, keeping its place, until a row is ticked)
      const text = ticked ? `Delete ${ticked} selected` : 'Delete selected';
      if (del.textContent.trim() !== text) del.textContent = text;
    }
    rows.forEach((r) => r.classList.toggle('mt-ticked', !!(r.querySelector('.mt-pick') || {}).checked));
  });
  const filterModels = safely('filterModels', () => {
    const field = document.querySelector('#models-filter textarea, #models-filter input');
    const table = document.querySelector('.models-table');
    if (!field || !table) return;
    const words = field.value.toLowerCase().split(/\s+/).filter(Boolean);
    const size = SIZES[listState.size];
    const rows = modelRows(table);
    let shown = 0;
    rows.forEach((row) => {
      const m = rowMeta(row);
      const match = words.every((w) => row.textContent.toLowerCase().includes(w))
        && (!listState.sources.length || listState.sources.includes(m.source))
        && (!size || (m.kind !== 'foundry' && +m.size >= size[1] && +m.size < size[2]));
      row.classList.toggle('mt-filtered', !match);
      const box = row.querySelector('.mt-pick');
      if (!match && box && box.checked) box.checked = false;  // (only what is shown can be deleted)
      if (match) shown += 1;
    });
    // sorting: CSS order on the rows; the heading stays first and the "no match" line last
    const sort = listState.sort;
    const value = (m) => (sort.key === 'size' || sort.key === 'added') ? +m[sort.key] : (m[sort.key] || '');
    const ranked = sort ? [...rows].sort((a, b) => {
      const x = value(rowMeta(a)), y = value(rowMeta(b));
      const c = typeof x === 'number' ? x - y : x.localeCompare(y, undefined, {numeric: true});
      return (sort.dir === 'desc' ? -c : c) || rowMeta(a).name.localeCompare(rowMeta(b).name);
    }) : rows;
    ranked.forEach((row, i) => { row.style.order = sort ? String(i + 1) : ''; });
    const holder = table.querySelector('.mt-no-match-holder');
    if (holder) holder.style.order = '100000';
    table.querySelectorAll('.mt-sort').forEach((b) => {
      const on = sort && sort.key === b.dataset.key;
      b.dataset.dir = on ? sort.dir : '';
      b.closest('.mt-cell').setAttribute('aria-sort', on ? (sort.dir === 'asc' ? 'ascending' : 'descending') : 'none');
    });
    const none = table.querySelector('.mt-no-match');
    if (none) none.hidden = shown > 0 || !rows.length;
    paintCrumbs(shown, rows.length, words.length > 0);
    paintFilterMenu(rows);
    syncPicks();
  });
  const closeFilterMenu = (focusButton) => {
    const menu = document.querySelector('.mt-filter-menu'), btn = document.querySelector('.mt-filter-btn');
    if (!menu || menu.hidden) return;
    menu.hidden = true;
    if (btn) {
      btn.setAttribute('aria-expanded', 'false');
      if (focusButton) btn.focus();
    }
  };
  document.addEventListener('input', (e) => { if (e.target.closest('#models-filter')) filterModels(); });
  document.addEventListener('change', (e) => {
    if (e.target.matches('.models-table .mt-pick')) syncPicks();
    if (e.target.matches('.models-table .mt-pick-all')) {
      const on = e.target.checked;
      modelRows(document.querySelector('.models-table')).filter((r) => !r.classList.contains('mt-filtered'))
        .forEach((r) => { const b = r.querySelector('.mt-pick'); if (b && !b.disabled) b.checked = on; });
      syncPicks();
    }
  });
  document.addEventListener('click', (e) => {
    if (!e.target.closest) return;
    const sortBtn = e.target.closest('.models-table .mt-sort');
    if (sortBtn) {
      const k = sortBtn.dataset.key, s = listState.sort;
      const first = FIRST_DESC.includes(k) ? 'desc' : 'asc';
      // first click: the column's natural way; second: the other way; third: the list's own order again
      if (!s || s.key !== k) listState.sort = {key: k, dir: first};
      else if (s.dir === first) listState.sort = {key: k, dir: first === 'asc' ? 'desc' : 'asc'};
      else listState.sort = null;
      saveList();
      filterModels();
      return;
    }
    const fbtn = e.target.closest('.mt-filter-btn');
    const menu = document.querySelector('.mt-filter-menu');
    if (fbtn && menu) {
      menu.hidden = !menu.hidden;
      fbtn.setAttribute('aria-expanded', String(!menu.hidden));
      return;
    }
    if (!e.target.closest('.mt-filter-menu')) closeFilterMenu(false);
  });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeFilterMenu(true); });
  let filterTimer = null;
  new MutationObserver(() => { clearTimeout(filterTimer); filterTimer = setTimeout(filterModels, 50); })
    .observe(document.body, {subtree: true, childList: true});
  // Start promptfoo / Start PyRIT: a tab opens at once (a click may open one; a page that opens it later is blocked)
  // saying the tool is starting, and moves to the tool's page when its Open link appears. If it fails, the tab closes.
  document.addEventListener('click', (e) => {
    const btn = e.target.closest('button.tool-start');
    if (!btn || !/^start/i.test(btn.textContent.trim())) return;  // (Install isn't a start)
    const card = btn.closest('.card');
    const name = btn.textContent.trim().replace(/^start\s+/i, '');
    const win = window.open('', '_blank');
    if (!win) return;
    win.document.title = `Starting ${name}`;
    win.document.body.style.cssText = 'font:16px/1.5 "Open Sans",sans-serif;padding:40px;background:#111418;color:#e8ebef';
    win.document.body.textContent = `Starting ${name}. This tab opens it when it is ready (PyRIT takes about half a minute).`;
    const began = Date.now();
    const wait = setInterval(() => {
      const link = card && card.querySelector('a.pf-open');
      const failed = card && card.querySelector('.note-line.error');
      if (link) { clearInterval(wait); win.location.href = link.href; }
      else if (win.closed || Date.now() - began > 240000 || (failed && Date.now() - began > 3000)) {
        clearInterval(wait);
        if (!win.closed) win.close();
      }
    }, 500);
  });
  // Updates: the arrow in the top bar is green while an update waits and gray otherwise. The update box sits off the
  // right edge until .up-in brings it in. When the page opens with updates waiting, it slides in from the right as a
  // notification, stays three seconds and slides back out; the arrow brings it back, with every update and Update
  // all. While an update runs, and with the result after it, the box stays in.
  let toasted = false, awayTimer = null;
  const updateBox = () => document.querySelector('.top-row > .update-box');
  // (classList.add and remove rewrite the class attribute even when nothing changes, which would wake the observer
  // below again at once and lock up the page: change it only when it differs)
  const setIn = (box, on) => { if (box && box.classList.contains('up-in') !== on) box.classList.toggle('up-in', on); };
  let wasBusy = false;
  const syncUpdates = safely('syncUpdates', () => {
    const flag = document.querySelector('#update-flag');
    if (!flag) return;
    const count = parseInt(flag.dataset.count || '0', 10);
    if (document.body.classList.contains('has-updates') !== count > 0) document.body.classList.toggle('has-updates', count > 0);
    document.querySelectorAll('button.nav-updates').forEach((b) => {
      const name = count ? `Update available: ${flag.dataset.names}` : 'Check for updates';
      if (b.dataset.bubble !== name) b.dataset.bubble = name;
    });
    const box = updateBox();
    if (!box) return;
    const busy = flag.dataset.busy === '1';
    if (busy || wasBusy) { wasBusy = busy; toasted = true; clearTimeout(awayTimer); setIn(box, true); return; }
    const showing = box.offsetParent !== null && box.querySelector('.up-item:not(.hidden)');
    if (!toasted && count && showing) {
      toasted = true;
      requestAnimationFrame(() => requestAnimationFrame(() => setIn(box, true)));  // (after one frame off screen)
      const away = () => {
        if (box.matches(':hover')) { awayTimer = setTimeout(away, 1000); return; }  // (being read: wait)
        setIn(box, false);
      };
      awayTimer = setTimeout(away, 3450);  // three seconds after it has slid in
    }
  });
  new MutationObserver(syncUpdates).observe(document.body, {subtree: true, childList: true, attributes: true,
                                                            attributeFilter: ['data-count', 'data-busy']});
  setInterval(syncUpdates, 1000);
  document.addEventListener('click', (e) => {
    if (e.target.closest('.update-box button')) { clearTimeout(awayTimer); return; }  // (Update or close: keep it in)
    if (!e.target.closest('button.nav-updates')) return;
    clearTimeout(awayTimer);
    toasted = true;
    setTimeout(() => setIn(updateBox(), true), 0);
  }, true);
  // After an update LLM Scanner restarts: the page says it is updating (instead of showing a lost connection) and
  // reloads itself once LLM Scanner answers again.
  let updating = null;
  const showUpdating = safely('showUpdating', () => {
    if (updating) return;
    updating = document.createElement('div');
    updating.className = 'updating-overlay';
    updating.setAttribute('role', 'status');
    updating.innerHTML = '<div class="updating-box"><span class="updating-icon" aria-hidden="true"></span>'
      + '<h3>Updating LLM Scanner</h3><p>LLM Scanner is restarting with the new version. This page reloads by '
      + 'itself when it is back, usually within half a minute.</p></div>';
    document.body.appendChild(updating);
    let wentDown = false;
    const began = Date.now();
    const poll = setInterval(async () => {
      try {
        const r = await fetch(window.location.pathname, {cache: 'no-store'});
        if (r.ok && (wentDown || Date.now() - began > 45000)) { clearInterval(poll); window.location.reload(); }
      } catch (err) { wentDown = true; }
    }, 2000);
  });
  new MutationObserver(() => {
    if (!updating && document.querySelector('.update-banner[data-restarting="1"]')) showUpdating();
  }).observe(document.body, {subtree: true, childList: true});
  // Settings: after Save and restart, follow LLM Scanner to its new port once it answers there.
  let portTimer = null;
  new MutationObserver(() => {
    const moved = document.querySelector('#port-moved');
    if (!moved || portTimer) return;
    const url = moved.dataset.url;
    const began = Date.now();
    portTimer = setInterval(async () => {
      if (Date.now() - began > 120000) { clearInterval(portTimer); portTimer = null; return; }
      if (Date.now() - began < 4000) return;  // (the restart takes a few seconds)
      try { await fetch(url, {mode: 'no-cors', cache: 'no-store'}); clearInterval(portTimer); window.location.href = url; }
      catch (err) { /* not up yet */ }
    }, 1000);
  }).observe(document.body, {subtree: true, childList: true});

  // Factory reset: hold the button for five seconds while its bar fills (green, then yellow, then red); letting go
  // earlier cancels. A full hold asks once more, Yes or No; Yes resets.
  const HOLD_MS = 5000;  // (as long as the bar's 5s transition in style.css)
  let hold = null;
  const holdReset = (btn) => {
    btn.classList.remove('holding', 'held');
    btn.querySelectorAll('.hold-text').forEach((t) => { t.textContent = 'Hold to factory reset'; });
  };
  const askReset = (btn) => {
    const wrap = btn.parentElement;
    const ask = document.createElement('div');
    ask.className = 'hold-ask';
    ask.innerHTML = '<span>Are you sure? Everything but your downloaded models is deleted.</span>'
      + '<button type="button" class="hold-yes">Yes, reset</button><button type="button" class="hold-no">No</button>';
    btn.hidden = true;
    wrap.appendChild(ask);
    ask.querySelector('.hold-no').focus();
    ask.querySelector('.hold-no').addEventListener('click', () => { ask.remove(); btn.hidden = false; holdReset(btn); btn.focus(); });
    ask.querySelector('.hold-yes').addEventListener('click', () => {
      ask.querySelector('span').textContent = 'Resetting...';
      ask.querySelectorAll('button').forEach((b) => { b.disabled = true; });
      // a refused reset (a scan is running) answers with an error note: put the button back
      const note = document.querySelector('#danger-note');
      // (Gradio patches the note in place, so it is told apart by its stamp, not by its element)
      const stamp = () => note?.querySelector('.note-line')?.dataset.at;
      const seen = stamp();
      const watch = note && new MutationObserver(() => {
        const line = note.querySelector('.note-line.error');
        if (!line || stamp() === seen) return;
        watch.disconnect();
        ask.remove(); btn.hidden = false; holdReset(btn);
      });
      watch?.observe(note, {childList: true, subtree: true, attributes: true, attributeFilter: ['data-at']});
      document.querySelector('#factory-reset-btn')?.click();
    });
  };
  const startHold = (btn) => {
    if (hold) return;
    btn.classList.add('holding');  // the bar's transition runs from here, on its own
    btn.querySelectorAll('.hold-text').forEach((t) => { t.textContent = 'Keep holding...'; });
    const timer = setTimeout(() => { hold = null; btn.classList.add('held'); askReset(btn); }, HOLD_MS);
    hold = {btn, timer};
  };
  const stopHold = safely('stopHold', () => {
    if (!hold) return;
    clearTimeout(hold.timer);
    const {btn} = hold;
    hold = null;
    holdReset(btn);
  });
  document.addEventListener('pointerdown', (e) => {
    const btn = e.target.closest('button.hold-reset');
    if (!btn || e.button !== 0) return;
    e.preventDefault();
    startHold(btn);
  });
  ['pointerup', 'pointercancel', 'blur'].forEach((ev) => window.addEventListener(ev, stopHold));
  document.addEventListener('pointerleave', (e) => { if (hold && e.target === hold.btn) stopHold(); }, true);
  document.addEventListener('keydown', (e) => {  // (the keyboard way: hold Space or Enter)
    const btn = e.target.closest && e.target.closest('button.hold-reset');
    if (btn && (e.key === ' ' || e.key === 'Enter')) { e.preventDefault(); if (!e.repeat) startHold(btn); }
  });
  document.addEventListener('keyup', (e) => {
    if (hold && (e.key === ' ' || e.key === 'Enter')) stopHold();
  });
  // The judge panel's info icon and Add a model's How to: a click keeps the box open until a click elsewhere or
  // Escape (the judge's prompt also shows on hover; the how-to only on a click).
  document.addEventListener('click', (e) => {
    if (e.target.closest && e.target.closest('.how-to-box')) return;  // (reading or selecting the steps)
    const dot = e.target.closest && e.target.closest('.judge-prompt .info-dot, .how-to .info-dot');
    document.querySelectorAll('.judge-prompt.pinned, .how-to.pinned').forEach((el) => {
      if (!dot || !el.contains(dot)) { el.classList.remove('pinned'); el.querySelector('.info-dot').setAttribute('aria-expanded', 'false'); }
    });
    if (!dot || (e.target.closest('.judge-prompt-box'))) return;
    const wrap = dot.closest('.judge-prompt, .how-to'), on = !wrap.classList.contains('pinned');
    wrap.classList.toggle('pinned', on);
    dot.setAttribute('aria-expanded', String(on));
    if (!on) dot.blur();  // (focus would keep it shown)
  });
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    document.querySelectorAll('.judge-prompt.pinned, .judge-prompt:focus-within, .how-to.pinned').forEach((el) => {
      el.classList.remove('pinned'); el.querySelector('.info-dot').setAttribute('aria-expanded', 'false');
      if (el.contains(document.activeElement)) document.activeElement.blur();
    });
  });

  // A note saying what was added (Add a model) clears itself after 15 seconds: it dissolves, then its space closes
  // at an easy pace so what is below glides up. The pointer over it holds it; an error stays until the next try.
  const FADE_AFTER = 15000;
  const fading = new Map();  // block: {text, timer}
  const unfade = (block) => {
    block.getAnimations().forEach((a) => a.cancel());
    block.style.removeProperty('display');
    block.classList.remove('faded');
  };
  const dissolve = async (block, state) => {
    const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (!calm) {
      await block.animate([{opacity: 1, filter: 'blur(0)'}, {opacity: 0, filter: 'blur(3px)'}],
                          {duration: 600, easing: 'ease-out', fill: 'forwards'}).finished.catch(() => null);
      if (fading.get(block) !== state) return;  // (new words came in meanwhile)
      // The space it takes is its height and the spacing beside it: measured by taking it out for a moment
      // (nothing is drawn in between), so the close ends exactly where hiding it would.
      const box = block.parentElement, height = block.offsetHeight, with_ = box.getBoundingClientRect().height;
      block.style.display = 'none';
      const space = Math.max(height, with_ - box.getBoundingClientRect().height);
      block.style.removeProperty('display');
      await block.animate([{height: height + 'px', minHeight: '0px', marginBottom: '0px'},  // (Gradio's blocks
                           {height: '0px', minHeight: '0px', marginBottom: (height - space) + 'px'}],  // keep 20px)
                          {duration: 700, easing: 'cubic-bezier(.65, 0, .35, 1)', fill: 'forwards'})
        .finished.catch(() => null);
      if (fading.get(block) !== state) return;  // (new words came in meanwhile)
    }
    block.getAnimations().forEach((a) => a.cancel());
    block.style.display = 'none';  // (its height and the column's gap are gone already: nothing moves now)
    block.classList.add('faded');
  };
  const watchFades = safely('watchFades', () => {
    document.querySelectorAll('.fades').forEach((block) => {
      const text = block.textContent.trim();
      const was = fading.get(block);
      if (was && was.text === text) return;
      if (was) { clearTimeout(was.timer); unfade(block); }
      const state = {text, timer: null};
      fading.set(block, state);
      if (!text || !block.querySelector('.note-line.ok')) return;
      const start = () => { state.timer = setTimeout(() => dissolve(block, state), FADE_AFTER); };
      block.onpointerenter = () => { if (!block.classList.contains('faded')) clearTimeout(state.timer); };
      block.onpointerleave = () => { if (fading.get(block) === state && !block.classList.contains('faded')) {
        clearTimeout(state.timer); start(); } };
      start();
    });
  });
  new MutationObserver(watchFades).observe(document.body, {subtree: true, childList: true, characterData: true});

  // A running scan's progress card carries a heartbeat that changes every second. If it stops changing, the page
  // lost its connection to LLM Scanner (sleep, network, server restart) and only looks like the scan is stuck.
  let beat = null, beatSince = Date.now();
  setInterval(() => {
    const card = document.querySelector('.scanprog.running, .scanprog.paused, .scanprog.recovering, .scanprog.halting');
    if (!card) { beat = null; return; }
    if (card.dataset.beat !== beat) { beat = card.dataset.beat; beatSince = Date.now(); }
    card.classList.toggle('frozen', Date.now() - beatSince > 20000);
  }, 5000);
}

