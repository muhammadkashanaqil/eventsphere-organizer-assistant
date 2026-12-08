"""
The assistant's whole toolbox.
  read tools    -> call ONE fixed backend GET endpoint (policy.READ_PATHS) and return cleaned data
  prepare_*     -> only BUILD a proposal (method, path, body). They never call the backend.
The model picks a tool name and values only. It never picks a URL.
"""
import re
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone

import config
import guide
from javaclient import JavaClient
from policy import is_allowed_action


class ToolError(Exception):
    """Safe message shown to the AI model."""


class Tool:
    def __init__(self, name, description, props, required, kind, fn):
        self.name, self.description, self.props = name, description, props
        self.required, self.kind, self.fn = required, kind, fn


TOOLS: dict = {}


def tool(name, description, props=None, required=None, kind="read"):
    def deco(fn):
        TOOLS[name] = Tool(name, description, props or {}, required or [], kind, fn)
        return fn
    return deco


def S(desc, **extra):
    return {"type": "string", "description": desc, **extra}


def N(desc, **extra):
    return {"type": "number", "description": desc, **extra}


EVENT = {"event_id": S("Event UUID. Get it from list_my_events.")}


# ---------------------------------------------------------------- helpers
def uuid_str(value, label="id") -> str:
    try:
        return str(uuid.UUID(str(value)))
    except Exception:
        raise ToolError(f"{label} must be a valid UUID.")


def _num(value, label, lo=None, hi=None, integer=False):
    try:
        n = float(value)
    except (TypeError, ValueError):
        raise ToolError(f"{label} must be a number.")
    if integer:
        if n != int(n):
            raise ToolError(f"{label} must be a whole number.")
        n = int(n)
    if lo is not None and n < lo:
        raise ToolError(f"{label} must be at least {lo}.")
    if hi is not None and n > hi:
        raise ToolError(f"{label} must be at most {hi}.")
    return n


def _text(value, label, max_len, min_len=1):
    s = str(value or "").strip()
    if len(s) < min_len:
        raise ToolError(f"{label} is required.")
    if len(s) > max_len:
        raise ToolError(f"{label} is too long (max {max_len} characters).")
    return s


def now_local() -> datetime:
    return (datetime.now(timezone.utc) + timedelta(hours=config.tz_offset_hours())).replace(tzinfo=None, microsecond=0)


def parse_local(value, label, default_hm=(23, 59)) -> datetime:
    """Organizer's local time. Accepts 2026-12-30 or 2026-12-30T18:00[:00]."""
    s = str(value).strip().replace("Z", "")
    try:
        if len(s) == 10:
            d = datetime.strptime(s, "%Y-%m-%d")
            return d.replace(hour=default_hm[0], minute=default_hm[1])
        return datetime.fromisoformat(s).replace(tzinfo=None, microsecond=0)
    except ValueError:
        raise ToolError(f"{label} must look like 2026-12-30 or 2026-12-30T18:00:00.")


def fmt_dt(dt: datetime) -> str:
    style, off = config.datetime_style(), config.tz_offset_hours()
    if style == "utc":
        return (dt - timedelta(hours=off)).strftime("%Y-%m-%dT%H:%M:%SZ")
    if style == "offset":
        sign = "+" if off >= 0 else "-"
        return dt.strftime("%Y-%m-%dT%H:%M:%S") + f"{sign}{abs(off):02d}:00"
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


def pretty(dt: datetime) -> str:
    return dt.strftime("%d %b %Y, %H:%M")


class Ctx:
    """Per-request context. Organization and event ids come from the BACKEND, never from the model."""

    def __init__(self, java: JavaClient):
        self.java = java
        self._org = None
        self._events = None

    def org_id(self) -> str:
        if self._org is None:
            org = self.java.get("/api/organization/my-org") or {}
            if not org.get("id"):
                raise ToolError("No organization was found for this account.")
            self._org = uuid_str(org["id"])
        return self._org

    def events(self) -> list:
        if self._events is None:
            self._events = self.java.get(f"/api/event/get-org-events/{self.org_id()}") or []
        return self._events

    def own_event(self, event_id) -> str:
        eid = uuid_str(event_id, "event_id")
        if eid not in {str(e.get("id", "")).lower() for e in self.events()}:
            raise ToolError("That event is not in your organization.")
        return eid

    def event_row(self, eid: str) -> dict:
        return next((e for e in self.events() if str(e.get("id", "")).lower() == eid), {})


def proposal(tool_name, title, summary, method, path, body=None, body_type="json", danger="normal"):
    if not is_allowed_action(method, path):          # last safety wall
        raise ToolError("This kind of action is not allowed for the assistant.")
    return {"id": str(uuid.uuid4()), "tool": tool_name, "title": title, "summary": summary,
            "method": method, "path": path, "bodyType": body_type, "body": body, "danger": danger}


# ---------------------------------------------------------------- READ tools
@tool("get_dashboard_help", "How-to help for the dashboard (adding sponsors, agenda, tickets, discounts, publishing...).",
      {"topic": S("Help topic", enum=sorted(guide.TOPICS))}, ["topic"])
def get_dashboard_help(ctx, topic):
    if topic not in guide.TOPICS:
        raise ToolError("Unknown help topic.")
    return {"topic": topic, "steps": guide.TOPICS[topic]}


@tool("get_my_organization", "The organizer's organization: name, status, plan, pending balance.")
def get_my_organization(ctx):
    return ctx.java.get("/api/organization/my-org")


@tool("list_my_events", "All events of this organizer (id, title, status, city, dates). Use this to find event ids.")
def list_my_events(ctx):
    keep = ("id", "title", "status", "city", "startDateTime", "endDateTime")
    return [{k: e.get(k) for k in keep} for e in ctx.events()]


@tool("get_event_details", "Full details of one event.", EVENT, ["event_id"])
def get_event_details(ctx, event_id):
    return ctx.java.get(f"/api/event/get-org-event-by-id/{ctx.own_event(event_id)}")


@tool("get_event_analytics", "Revenue, tickets sold, capacity and check-ins for one event.", EVENT, ["event_id"])
def get_event_analytics(ctx, event_id):
    return ctx.java.get(f"/api/analytics/event/{ctx.own_event(event_id)}")


@tool("compare_events_sales", "Revenue, tickets sold and check-ins for ALL events side by side (up to 15). Use for 'which event earns most'.")
def compare_events_sales(ctx):
    out = []
    for e in ctx.events()[:15]:
        try:
            a = ctx.java.get(f"/api/analytics/event/{ctx.own_event(e['id'])}") or {}
        except Exception:
            a = {}
        out.append({"event_id": e.get("id"), "title": e.get("title"), "status": e.get("status"),
                    "revenue": a.get("totalRevenue"), "tickets_sold": a.get("totalTicketsSold"),
                    "capacity": a.get("totalCapacity"), "checked_in": a.get("totalCheckedIn")})
    return sorted(out, key=lambda r: r["revenue"] or 0, reverse=True)


@tool("get_ticket_tiers", "Ticket tiers of an event: name, price, capacity, sold.", EVENT, ["event_id"])
def get_ticket_tiers(ctx, event_id):
    return ctx.java.get(f"/api/event/get-all-ticket-tiers/{ctx.own_event(event_id)}")


@tool("get_discount_codes", "Discount codes of an event: code, percent, uses, status, expiry.", EVENT, ["event_id"])
def get_discount_codes(ctx, event_id):
    return ctx.java.get(f"/api/event/get-discounts/{ctx.own_event(event_id)}")


@tool("get_sponsors", "Sponsors of an event.", EVENT, ["event_id"])
def get_sponsors(ctx, event_id):
    return ctx.java.get(f"/api/event/get-all-sponsors/{ctx.own_event(event_id)}")


@tool("get_agenda", "Agenda (sub-events) of an event.", EVENT, ["event_id"])
def get_agenda(ctx, event_id):
    return ctx.java.get(f"/api/event/get-sub-events/{ctx.own_event(event_id)}")


@tool("get_event_orders", "Order summary of an event: counts by payment status, revenue, latest 10 orders. No private buyer data.", EVENT, ["event_id"])
def get_event_orders(ctx, event_id):
    rows = ctx.java.get(f"/api/event/orders/{ctx.own_event(event_id)}") or []
    paid = [r for r in rows if str(r.get("paymentStatus")).upper() == "SUCCESS"]
    latest = sorted(rows, key=lambda r: str(r.get("createdAt")), reverse=True)[:10]
    return {"total_orders": len(rows),
            "by_payment_status": dict(Counter(str(r.get("paymentStatus")) for r in rows)),
            "revenue_from_successful_orders": sum(float(r.get("totalAmount") or 0) for r in paid),
            "latest_orders": [{k: r.get(k) for k in ("orderReference", "buyerName", "totalAmount", "paymentStatus", "createdAt")} for r in latest]}


@tool("get_event_tickets", "Issued tickets of an event as counts: total, checked in, per tier. No private attendee data.", EVENT, ["event_id"])
def get_event_tickets(ctx, event_id):
    rows = ctx.java.get(f"/api/event/get-all-tickets/{ctx.own_event(event_id)}") or []
    return {"total_tickets": len(rows), "checked_in": sum(1 for r in rows if r.get("checkedIn")),
            "by_tier": dict(Counter(str(r.get("tierName")) for r in rows))}


@tool("get_broadcast_history", "Past broadcast emails of an event.", EVENT, ["event_id"])
def get_broadcast_history(ctx, event_id):
    rows = ctx.java.get(f"/api/event/get-all-broadcasts/{ctx.own_event(event_id)}") or []
    return [{**r, "messageBody": str(r.get("messageBody", ""))[:200]} for r in rows]


@tool("get_landing_page_settings", "Landing page address and theme of an event.", EVENT, ["event_id"])
def get_landing_page_settings(ctx, event_id):
    return ctx.java.get(f"/api/event/get-landing-page-settings/{ctx.own_event(event_id)}")


@tool("get_demand_forecast", "Predicted sales per ticket tier of an event, sell-out chance and recommendations.", EVENT, ["event_id"])
def get_demand_forecast(ctx, event_id):
    f = ctx.java.get(f"/api/analytics/events/{ctx.own_event(event_id)}/demand-forecast") or {}
    keep = ("tierName", "capacity", "sold", "price", "projectedSold", "projectedSellThrough",
            "sellOutProbability", "estSellOutDate", "status", "recommendation")
    return {"method": f.get("method"), "dataWarning": f.get("dataWarning"),
            "tiers": [{k: t.get(k) for k in keep} for t in (f.get("predictions") or [])]}


@tool("get_organization_forecast", "Forecast overview for all events of the organization.")
def get_organization_forecast(ctx):
    d = ctx.java.get(f"/api/predictions/organization/{ctx.org_id()}") or {}
    keep = ("eventId", "title", "capacity", "currentSold", "predictedTickets", "predictedGrossRevenue", "demandLevel", "explanation")
    return {"message": d.get("message"), "predictions": [{k: p.get(k) for k in keep} for p in (d.get("predictions") or [])]}


@tool("get_wallet", "Available balance and recent wallet transactions (read only).")
def get_wallet(ctx):
    return ctx.java.get(f"/api/organization/wallet/{ctx.org_id()}")


@tool("get_active_categories", "Active event categories (names).")
def get_active_categories(ctx):
    return [{"name": c.get("name")} for c in (ctx.java.get("/api/categories/get-active-categories") or [])]


# ---------------------------------------------------------------- PREPARE tools (never execute)
@tool("prepare_create_discount_code", "Prepare a new discount code. The organizer must confirm.",
      {**EVENT, "code": S("Code, 3-30 letters/numbers/-/_"), "discount_percent": N("Percent off, 1-100"),
       "max_uses": N("Maximum number of uses, whole number >= 1"),
       "valid_until": S("Expiry, organizer local time: 2026-12-30 or 2026-12-30T18:00:00")},
      ["event_id", "code", "discount_percent", "max_uses", "valid_until"], kind="write")
def prepare_create_discount_code(ctx, event_id, code, discount_percent, max_uses, valid_until):
    eid = ctx.own_event(event_id)
    code = _text(code, "code", 30, 3).upper()
    if not re.fullmatch(r"[A-Z0-9_-]+", code):
        raise ToolError("code may only contain letters, numbers, - and _.")
    pct = _num(discount_percent, "discount_percent", 1, 100)
    uses = _num(max_uses, "max_uses", 1, 1_000_000, integer=True)
    until = parse_local(valid_until, "valid_until")
    if until <= now_local():
        raise ToolError("valid_until must be in the future.")
    title = ctx.event_row(eid).get("title", "this event")
    return proposal("prepare_create_discount_code", "Create discount code",
                    f"Code {code}: {pct:g}% off for \"{title}\", up to {uses} uses, valid until {pretty(until)}.",
                    "POST", f"/api/event/add-discount/{eid}",
                    {"code": code, "discountValue": pct, "maxUses": uses, "validUntil": fmt_dt(until)})


@tool("prepare_toggle_discount_status", "Prepare switching a discount code ON or OFF (flips its current status).",
      {**EVENT, "code_id": S("Discount code UUID from get_discount_codes")}, ["event_id", "code_id"], kind="write")
def prepare_toggle_discount_status(ctx, event_id, code_id):
    eid, cid = ctx.own_event(event_id), uuid_str(code_id, "code_id")
    rows = ctx.java.get(f"/api/event/get-discounts/{eid}") or []
    row = next((r for r in rows if str(r.get("id", "")).lower() == cid), None)
    if not row:
        raise ToolError("That discount code is not in this event.")
    new = "INACTIVE" if str(row.get("status")).upper() == "ACTIVE" else "ACTIVE"
    return proposal("prepare_toggle_discount_status", "Change discount code status",
                    f"Switch code {row.get('code')} from {row.get('status')} to {new}.",
                    "PATCH", f"/api/event/toggle-discount-status/{eid}/{cid}", None)


@tool("prepare_add_ticket_tier", "Prepare a new ticket tier.",
      {**EVENT, "tier_name": S("Tier name"), "price": N("Price, 0 or more"), "total_capacity": N("Capacity, whole number >= 1")},
      ["event_id", "tier_name", "price", "total_capacity"], kind="write")
def prepare_add_ticket_tier(ctx, event_id, tier_name, price, total_capacity):
    eid = ctx.own_event(event_id)
    name = _text(tier_name, "tier_name", 60)
    p = _num(price, "price", 0, 10_000_000)
    cap = _num(total_capacity, "total_capacity", 1, 1_000_000, integer=True)
    return proposal("prepare_add_ticket_tier", "Add ticket tier",
                    f"Add tier \"{name}\" at {p:g} with capacity {cap}.",
                    "POST", f"/api/event/add-ticket-tier/{eid}",
                    {"tierName": name, "price": p, "totalCapacity": cap})


@tool("prepare_update_ticket_tier", "Prepare changing a ticket tier's name, price or capacity. Give only what changes.",
      {**EVENT, "tier_id": S("Tier UUID from get_ticket_tiers"), "tier_name": S("New name"),
       "price": N("New price"), "total_capacity": N("New capacity")},
      ["event_id", "tier_id"], kind="write")
def prepare_update_ticket_tier(ctx, event_id, tier_id, tier_name=None, price=None, total_capacity=None):
    eid, tid = ctx.own_event(event_id), uuid_str(tier_id, "tier_id")
    tiers = ctx.java.get(f"/api/event/get-all-ticket-tiers/{eid}") or []
    cur = next((t for t in tiers if str(t.get("id", "")).lower() == tid), None)
    if not cur:
        raise ToolError("That ticket tier is not in this event.")
    body, lines = {}, []
    if tier_name not in (None, ""):
        body["tierName"] = _text(tier_name, "tier_name", 60)
        lines.append(f"name -> {body['tierName']}")
    if price is not None:
        body["price"] = _num(price, "price", 0, 10_000_000)
        lines.append(f"price {cur.get('price')} -> {body['price']:g}")
    if total_capacity is not None:
        cap = _num(total_capacity, "total_capacity", 1, 1_000_000, integer=True)
        if cap < int(cur.get("quantitySold") or 0):
            raise ToolError(f"Capacity cannot be below the {cur.get('quantitySold')} tickets already sold.")
        body["totalCapacity"] = cap
        lines.append(f"capacity {cur.get('totalCapacity')} -> {cap}")
    if not body:
        raise ToolError("Tell me what to change: name, price or capacity.")
    return proposal("prepare_update_ticket_tier", "Update ticket tier",
                    f"Tier \"{cur.get('tierName')}\": " + ", ".join(lines) + ".",
                    "PATCH", f"/api/event/update-ticket-tier/{eid}/{tid}", body)


@tool("prepare_create_draft_event", "Prepare a new DRAFT event (not public).",
      {"title": S("Event title"), "category_name": S("Category name from get_active_categories"),
       "start": S("Start, local time: 2026-12-30T18:00:00 (date only = 09:00)"),
       "end": S("End, local time (date only = 18:00)")},
      ["title", "category_name", "start", "end"], kind="write")
def prepare_create_draft_event(ctx, title, category_name, start, end):
    title = _text(title, "title", 120)
    cats = ctx.java.get("/api/categories/get-active-categories") or []
    hit = next((c for c in cats if str(c.get("name", "")).strip().lower() == str(category_name).strip().lower()), None)
    if not hit:
        raise ToolError("Category not found. Active categories: " + ", ".join(str(c.get("name")) for c in cats))
    s, e = parse_local(start, "start", (9, 0)), parse_local(end, "end", (18, 0))
    if e <= s:
        raise ToolError("end must be after start.")
    return proposal("prepare_create_draft_event", "Create draft event",
                    f"New draft \"{title}\" in {hit.get('name')}, {pretty(s)} to {pretty(e)}. It stays hidden until you publish.",
                    "POST", f"/api/event/create-draft/{ctx.org_id()}",
                    {"title": title, "categoryId": hit.get("id"), "startDatetime": fmt_dt(s), "endDatetime": fmt_dt(e)})


@tool("prepare_update_event_description", "Prepare replacing the description of an event.",
      {**EVENT, "description": S("The full new description text")}, ["event_id", "description"], kind="write")
def prepare_update_event_description(ctx, event_id, description):
    eid = ctx.own_event(event_id)
    text = _text(description, "description", 5000)
    title = ctx.event_row(eid).get("title", "this event")
    return proposal("prepare_update_event_description", "Update event description",
                    f"Replace the description of \"{title}\" with:\n{text[:600]}",
                    "PATCH", f"/api/event/update-event/{eid}", {"description": text}, body_type="form")


@tool("prepare_send_broadcast_email", "Prepare an email to ALL ticket buyers of an event. The organizer previews and confirms.",
      {**EVENT, "subject": S("Email subject"), "message_body": S("Email text")},
      ["event_id", "subject", "message_body"], kind="write")
def prepare_send_broadcast_email(ctx, event_id, subject, message_body):
    eid = ctx.own_event(event_id)
    subj, body = _text(subject, "subject", 150), _text(message_body, "message_body", 5000)
    title = ctx.event_row(eid).get("title", "this event")
    return proposal("prepare_send_broadcast_email", "Send email to all attendees",
                    f"Send to everyone who bought a ticket for \"{title}\".\nSubject: {subj}\n\n{body[:800]}",
                    "POST", f"/api/event/send-broadcast-email/{eid}",
                    {"subject": subj, "messageBody": body}, danger="high")


@tool("prepare_publish_event", "Prepare publishing an event (makes its page public).", EVENT, ["event_id"], kind="write")
def prepare_publish_event(ctx, event_id):
    eid = ctx.own_event(event_id)
    row = ctx.event_row(eid)
    if str(row.get("status")).upper() == "PUBLISHED":
        raise ToolError("This event is already published.")
    return proposal("prepare_publish_event", "Publish event",
                    f"Publish \"{row.get('title')}\". Its landing page becomes public.",
                    "POST", f"/api/event/publish/{eid}", None, danger="high")


@tool("prepare_unpublish_event", "Prepare unpublishing an event (hides its public page).", EVENT, ["event_id"], kind="write")
def prepare_unpublish_event(ctx, event_id):
    eid = ctx.own_event(event_id)
    row = ctx.event_row(eid)
    return proposal("prepare_unpublish_event", "Unpublish event",
                    f"Unpublish \"{row.get('title')}\". Its landing page is hidden from visitors.",
                    "POST", f"/api/event/unpublish/{eid}", None, danger="high")
