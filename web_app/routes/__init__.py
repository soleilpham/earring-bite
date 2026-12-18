"""Blueprint registration.

One place that knows the full route surface. Order does not matter to Flask,
but legacy comes last so a redirect can never shadow a live route with the same
path -- if a rename is ever reverted, the live route wins and the stale
redirect is simply never reached.
"""
from __future__ import annotations

from . import (analysis, api_analysis, api_imagelab, api_taps, legacy, main,
               outside, reports, tools, viewer)

BLUEPRINTS = (main.bp, reports.bp, analysis.bp, viewer.bp, tools.bp, outside.bp,
              api_analysis.bp, api_imagelab.bp, api_taps.bp, legacy.bp)


def register(app) -> None:
    for bp in BLUEPRINTS:
        app.register_blueprint(bp)
    app.context_processor(main.nav_pages)
