"""The index page, and the nav list every page's header is built from."""
from __future__ import annotations

from flask import Blueprint, render_template, url_for

from catalog import ANALYSIS, HIDDEN_ENDPOINTS, REPORTS, TOOLS

bp = Blueprint("main", __name__)


def _resolved(rows):
    """Catalogue rows with `route` filled in from `endpoint` via url_for.

    The templates still read `r.route`, so nothing in them changed when the URLs
    did -- the catalogue names endpoints and the URL is resolved here, once.
    """
    out = []
    for r in rows:
        if r["endpoint"] in HIDDEN_ENDPOINTS:
            continue
        row = dict(r)
        row["route"] = url_for(r["endpoint"], **r.get("args", {}))
        out.append(row)
    return out


@bp.route("/")
def reports_index():
    """Landing page: the list of reports.

    The data viewers this app started as (session viewer, window viewer, graph
    /network, PPG filter viewer, feature explorer, see-change) have been
    removed; only the tap-alignment tools and the live analysis pages remain,
    since those are working tools rather than reports. Everything else here is
    a dated report."""
    return render_template("index.html", reports=_resolved(REPORTS),
                           analysis=_resolved(ANALYSIS), tools=_resolved(TOOLS))


def nav_pages():
    """The hamburger menu's page list, for `_base.html`.

    nav.js used to carry its own 30-entry copy under the comment "Keep this list
    in sync with REPORTS in app.py" -- a second source of truth with nothing
    enforcing it, which had already drifted. Built from the same catalogue the
    index renders from, so adding a report updates the menu for free.

    HIDDEN_ENDPOINTS (currently just the Shirley log) are filtered out by
    _resolved: those routes resolve for anyone with the URL but are not
    advertised.
    """
    pages = [{"href": url_for("main.reports_index"), "label": "All reports", "group": "Index"}]
    pages += [{"href": r["route"], "label": r["title"], "group": "Reports"}
              for r in _resolved(REPORTS)]
    pages += [{"href": r["route"], "label": r["title"], "group": "Tools"}
              for r in _resolved(ANALYSIS) + _resolved(TOOLS)]
    return {"nav_pages": pages}
