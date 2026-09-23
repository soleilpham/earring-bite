// Serves the recorded API snapshot to frozen report pages.
//
// Past reports are static: their numbers will never change again, so the Flask
// app no longer computes them and the /api/* routes and *_data.py readers that
// used to back them are gone. Those pages still contain their original
// fetch()-driven rendering code, which is worth keeping -- it is what draws the
// tables and charts. This shim intercepts fetch() for /api/* and answers from
// static/report_data/frozen_apis.json instead, so the pages render exactly as
// they did live, with no server-side dependency.
//
// Must be loaded in <head>, before any page script that fetches.
(function () {
  'use strict';
  var cache = null;

  function db() {
    if (!cache) {
      cache = fetch('/static/report_data/frozen_apis.json').then(function (r) {
        if (!r.ok) throw new Error('frozen snapshot missing');
        return r.json();
      });
    }
    return cache;
  }

  function json(body, status) {
    return new Response(JSON.stringify(body), {
      status: status || 200,
      headers: { 'Content-Type': 'application/json' }
    });
  }

  var orig = window.fetch.bind(window);

  window.fetch = function (input, init) {
    var url = typeof input === 'string' ? input : (input && input.url) || '';
    var path = url.replace(/^https?:\/\/[^/]+/, '').split('?')[0];

    if (path.indexOf('/api/') !== 0) return orig(input, init);

    return db().then(function (data) {
      if (Object.prototype.hasOwnProperty.call(data, path)) return json(data[path]);
      // Explicit 404 rather than a hang, so a page referencing an endpoint that
      // was never captured fails visibly instead of spinning forever.
      return json({ error: 'not in frozen snapshot', path: path }, 404);
    }).catch(function (e) {
      return json({ error: String(e) }, 500);
    });
  };

  // Frozen pages must not poll: their data cannot change, and a page left open
  // would otherwise re-request the snapshot forever.
  var setInt = window.setInterval;
  window.setInterval = function (fn, ms) {
    if (ms && ms >= 1000) return 0;   // drop refresh timers, keep fast UI timers
    return setInt.apply(window, arguments);
  };
})();
