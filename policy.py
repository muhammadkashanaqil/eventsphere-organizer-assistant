"""
THE SECURITY WALL. Everything the assistant may ever touch is listed here.
If a path is not in these lists it cannot be read, and it cannot even be proposed.
Nothing under /api/admin, /api/users, /api/auth, /api/public or /api/attendee is listed.
"""
import re

UUID = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"

# GET endpoints the assistant may call (always with the organizer's own token).
READ_PATHS = [
    r"^/api/organization/my-org$",
    rf"^/api/organization/wallet/{UUID}$",
    rf"^/api/predictions/organization/{UUID}$",
    rf"^/api/event/get-org-events/{UUID}$",
    rf"^/api/event/get-org-event-by-id/{UUID}$",
    rf"^/api/event/get-all-ticket-tiers/{UUID}$",
    rf"^/api/event/get-discounts/{UUID}$",
    rf"^/api/event/get-all-sponsors/{UUID}$",
    rf"^/api/event/get-sub-events/{UUID}$",
    rf"^/api/event/orders/{UUID}$",
    rf"^/api/event/get-all-tickets/{UUID}$",
    rf"^/api/event/get-all-broadcasts/{UUID}$",
    rf"^/api/event/get-landing-page-settings/{UUID}$",
    rf"^/api/analytics/event/{UUID}$",
    rf"^/api/analytics/events/{UUID}/demand-forecast$",
    r"^/api/categories/get-active-categories$",
]

# Changes the assistant may PROPOSE. The assistant never runs them; the dashboard
# runs them after the organizer clicks Confirm. (Same list is copied in Java + JS.)
ALLOWED_ACTIONS = [
    ("POST",  rf"^/api/event/add-discount/{UUID}$"),
    ("PATCH", rf"^/api/event/toggle-discount-status/{UUID}/{UUID}$"),
    ("POST",  rf"^/api/event/add-ticket-tier/{UUID}$"),
    ("PATCH", rf"^/api/event/update-ticket-tier/{UUID}/{UUID}$"),
    ("POST",  rf"^/api/event/create-draft/{UUID}$"),
    ("PATCH", rf"^/api/event/update-event/{UUID}$"),
    ("POST",  rf"^/api/event/send-broadcast-email/{UUID}$"),
    ("POST",  rf"^/api/event/publish/{UUID}$"),
    ("POST",  rf"^/api/event/unpublish/{UUID}$"),
]

_READ = [re.compile(p) for p in READ_PATHS]
_ACTIONS = [(m, re.compile(p)) for m, p in ALLOWED_ACTIONS]

# Keys removed from every backend answer before the AI model sees it.
PII_KEY = re.compile(r"(cnic|phone|email|password|token|secret|qrcode)", re.I)


def is_allowed_read(path: str) -> bool:
    return any(p.match(path) for p in _READ)


def is_allowed_action(method: str, path: str) -> bool:
    return any(m == method and p.match(path) for m, p in _ACTIONS)
