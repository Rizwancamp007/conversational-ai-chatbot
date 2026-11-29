"""Admin endpoints: usage stats and the unknown-message review list.

Guarded by ADMIN_TOKEN from the environment — send it as
`Authorization: Bearer <token>`. The token is never stored in the repo
(see .env.example). When no token is set, these endpoints are off.
"""

import hmac

from flask import Blueprint, current_app, jsonify, request

admin_bp = Blueprint("admin", __name__, url_prefix="/api/admin")


def _authorised():
    """None when admin endpoints are disabled, else True/False."""
    token = current_app.config.get("ADMIN_TOKEN") or ""
    if not token:
        return None
    presented = request.headers.get("Authorization", "")
    if presented.startswith("Bearer "):
        presented = presented[len("Bearer "):]
    return hmac.compare_digest(presented, token)


@admin_bp.before_request
def _guard():
    auth = _authorised()
    if auth is None:
        return jsonify(error="admin endpoints are disabled"), 503
    if not auth:
        return jsonify(error="unauthorized"), 401
    return None


@admin_bp.get("/stats")
def stats():
    """Intent mix, fallback rate, handoffs and top unknown messages."""
    log = current_app.extensions["conversation_log"]
    return jsonify(log.stats())


@admin_bp.get("/unknown")
def unknown():
    """Messages the bot could not answer, most common first.

    `?limit=N` caps the list (default 20, max 100). Each entry is the
    message as asked, how many times, and when it was last seen — the
    review list for new training patterns.
    """
    log = current_app.extensions["conversation_log"]
    try:
        limit = int(request.args.get("limit", "20"))
    except ValueError:
        limit = 20
    limit = max(1, min(limit, 100))
    return jsonify(unknown_messages=log.unknown_messages(limit=limit))
