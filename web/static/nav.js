// Shared hamburger navigation, injected into every page with
// <script src="/static/nav.js"></script>. Self-contained: injects its own
// CSS and DOM, no markup required in the host template.
(function () {
  'use strict';

  // The page list comes from the SERVER, not from a copy kept here.
  //
  // This used to be a 30-entry literal with the comment "Keep this list in sync
  // with REPORTS in app.py" above it -- i.e. a second source of truth that
  // nothing enforced. `_base.html` now emits `window.__NAV_PAGES__` from the
  // same REPORTS/ANALYSIS/TOOLS lists the index renders from, so adding a
  // report updates the menu with no edit here.
  //
  // The fallback keeps the menu alive on a page that does not extend the base
  // (the two tap tools), where it degrades to just the index link rather than
  // vanishing.
  const PAGES = (window.__NAV_PAGES__ && window.__NAV_PAGES__.length)
    ? window.__NAV_PAGES__
    : [{ href: '/', label: 'All reports', group: 'Index' }];

  const css = `
    #gnav-btn{position:fixed;top:8px;left:8px;z-index:10000;width:30px;height:30px;
      background:#21262d;border:1px solid #30363d;border-radius:5px;cursor:pointer;
      display:flex;flex-direction:column;align-items:center;justify-content:center;gap:3px}
    #gnav-btn span{display:block;width:16px;height:2px;background:#e6edf3;border-radius:1px}
    #gnav-btn:hover{background:#1f6feb;border-color:#388bfd}
    #gnav-overlay{position:fixed;inset:0;background:rgba(0,0,0,.45);z-index:9998;display:none}
    #gnav-overlay.open{display:block}
    #gnav-drawer{position:fixed;top:0;left:0;bottom:0;width:230px;background:#161b22;
      border-right:1px solid #30363d;z-index:9999;transform:translateX(-100%);
      transition:transform .15s ease;overflow-y:auto;font-family:Menlo,Consolas,monospace}
    #gnav-drawer.open{transform:translateX(0)}
    #gnav-drawer h5{font-size:10px;color:#8b949e;text-transform:uppercase;letter-spacing:.08em;
      padding:14px 12px 4px}
    #gnav-drawer a{display:block;padding:7px 12px;font-size:12px;color:#c9d1d9;
      text-decoration:none;border-left:3px solid transparent}
    #gnav-drawer a:hover{background:#1c2128}
    #gnav-drawer a.active{border-left-color:#58a6ff;color:#58a6ff;background:#1c2128}
    #gnav-drawer .gnav-hdr{padding:12px;font-size:12px;font-weight:600;color:#e6edf3;
      border-bottom:1px solid #30363d}
  `;
  const styleEl = document.createElement('style');
  styleEl.textContent = css;
  document.head.appendChild(styleEl);

  const btn = document.createElement('button');
  btn.id = 'gnav-btn';
  btn.title = 'Menu';
  btn.innerHTML = '<span></span><span></span><span></span>';

  const overlay = document.createElement('div');
  overlay.id = 'gnav-overlay';

  const drawer = document.createElement('div');
  drawer.id = 'gnav-drawer';
  const groups = {};
  PAGES.forEach(p => { (groups[p.group] = groups[p.group] || []).push(p); });
  let html = '<div class="gnav-hdr">Eating Detection</div>';
  for (const [group, pages] of Object.entries(groups)) {
    html += `<h5>${group}</h5>`;
    for (const p of pages) {
      // Exact match only: '/confound-audit' and '/food-classification' are
      // separate reports that once shared the /26-07 prefix, and
      // '/training-reports' is a hub above '/training-reports/eating' -- a
      // prefix match would highlight two entries at once.
      const isActive = location.pathname.replace(/\/$/, '') === p.href.replace(/\/$/, '');
      const active = isActive ? ' active' : '';
      html += `<a href="${p.href}" class="${active.trim()}">${p.label}</a>`;
    }
  }
  drawer.innerHTML = html;

  function toggle(open) {
    const willOpen = open != null ? open : !drawer.classList.contains('open');
    drawer.classList.toggle('open', willOpen);
    overlay.classList.toggle('open', willOpen);
  }
  btn.addEventListener('click', () => toggle());
  overlay.addEventListener('click', () => toggle(false));
  document.addEventListener('keydown', e => { if (e.key === 'Escape') toggle(false); });

  document.body.appendChild(overlay);
  document.body.appendChild(drawer);
  document.body.appendChild(btn);
})();
