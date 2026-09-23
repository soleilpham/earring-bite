"""301s from every URL this site has ever served to its current address.

Registered from catalog.LEGACY_URLS, so adding a rename means adding one row
there rather than writing a redirect by hand. Permanent (301) on purpose: these
addresses are in other people's notes, and a 301 lets their browser stop asking.
"""
from __future__ import annotations

from flask import Blueprint, redirect, url_for

from catalog import LEGACY_TRAINING_SLUGS, LEGACY_URLS

bp = Blueprint("legacy", __name__)


def _register_redirects():
    for old_path, endpoint in LEGACY_URLS.items():
        # default-arg binding: without it every closure would capture the last
        # endpoint of the loop and all 19 redirects would land on one page.
        def view(_endpoint=endpoint):
            return redirect(url_for(_endpoint), code=301)
        bp.add_url_rule(old_path, endpoint=f"redirect_{old_path.strip('/').replace('/', '_').replace('-', '_')}",
                        view_func=view)


_register_redirects()


@bp.route("/23-07/<slug>")
def legacy_training_report(slug):
    """The three per-target reports moved prefix AND slug.

    /23-07/iseating -> /training-reports/eating, and so on. An unknown slug
    redirects to the hub rather than 404ing: the old URL space is a courtesy,
    and landing on the index beats a dead end.
    """
    new_slug = LEGACY_TRAINING_SLUGS.get(slug)
    if new_slug is None:
        return redirect(url_for("reports.training_reports"), code=301)
    return redirect(url_for("reports.training_report", slug=new_slug), code=301)
