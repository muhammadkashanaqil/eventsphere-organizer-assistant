import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import types

import main
import policy
from agent import Agent
from javaclient import JavaClient, JavaError
from tools import TOOLS, Ctx

ORG = "11111111-1111-1111-1111-111111111111"
EV1 = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
EV_OTHER = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
TIER = "cccccccc-cccc-cccc-cccc-cccccccccccc"
CODE = "dddddddd-dddd-dddd-dddd-dddddddddddd"
CAT = "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee"


def java_mock(log):
    def handler(req: httpx.Request):
        log.append((req.method, req.url.path))
        p = req.url.path
        if p == "/api/organization/my-org":
            return httpx.Response(200, json={"id": ORG, "name": "Org", "email": "secret@org.com"})
        if p == f"/api/event/get-org-events/{ORG}":
            return httpx.Response(200, json=[{"id": EV1, "title": "Tech Summit", "status": "DRAFT", "city": "Karachi",
                                              "startDateTime": "2027-01-10T10:00:00", "endDateTime": "2027-01-10T18:00:00", "description": "x" * 900}])
        if p == f"/api/analytics/event/{EV1}":
            return httpx.Response(200, json={"totalRevenue": 5000, "totalTicketsSold": 10, "totalCapacity": 100, "totalCheckedIn": 2})
        if p == f"/api/event/orders/{EV1}":
            return httpx.Response(200, json=[
                {"orderReference": "O1", "buyerName": "Ali", "buyerCnic": "4210112345671", "buyerPhone": "0300", "buyerEmail": "a@b.c",
                 "totalAmount": 100, "paymentStatus": "SUCCESS", "createdAt": "2026-12-01T10:00:00"},
                {"orderReference": "O2", "buyerName": "Sara", "totalAmount": 50, "paymentStatus": "FAILED", "createdAt": "2026-12-02T10:00:00"}])
        if p == f"/api/event/get-discounts/{EV1}":
            return httpx.Response(200, json=[{"id": CODE, "code": "OLD10", "status": "ACTIVE"}])
        if p == f"/api/event/get-all-ticket-tiers/{EV1}":
            return httpx.Response(200, json=[{"id": TIER, "tierName": "VIP", "price": 100, "totalCapacity": 50, "quantitySold": 20}])
        if p == "/api/categories/get-active-categories":
            return httpx.Response(200, json=[{"id": CAT, "name": "Technology", "code": "TECH"}])
        if p.startswith("/api/admin") or p.startswith("/api/users"):
            return httpx.Response(403)
        return httpx.Response(200, json=[])
    return httpx.MockTransport(handler)


def make_ctx():
    log = []
    return Ctx(JavaClient("http://java.test", "Bearer ORG-TOKEN", transport=java_mock(log))), log


class Resp:
    def __init__(self, text=None, calls=()):
        self.text = text
        self.function_calls = [SimpleNamespace(name=n, args=a) for n, a in calls]
        self.candidates = [SimpleNamespace(content=types.Content(role="model", parts=[types.Part(text=text or "call")]))]


class FakeLLM:
    def __init__(self, *script):
        self.script, self.seen = list(script), []

    def generate(self, contents, system, decls):
        self.seen.append(contents)
        item = self.script.pop(0)
        return item(contents) if callable(item) else item


def last_tool_result(contents):
    part = contents[-1].parts[0]
    return part.function_response.response


# ------------------------------------------------------------ read flow + privacy
def test_read_flow_and_private_data_removed():
    ctx, log = make_ctx()
    llm = FakeLLM(Resp(calls=[("get_event_orders", {"event_id": EV1})]),
                  lambda c: Resp("You have 1 paid order."))
    out = Agent(llm, ctx).run("orders?", [])
    assert out["answer"] == "You have 1 paid order." and out["actions"] == []
    result = json.dumps(last_tool_result(llm.seen[1]))
    assert "4210112345671" not in result and "0300" not in result and "a@b.c" not in result
    assert "revenue_from_successful_orders" in result


def test_compare_events_and_my_org_email_removed():
    ctx, _ = make_ctx()
    llm = FakeLLM(Resp(calls=[("get_my_organization", {}), ("compare_events_sales", {})]), Resp("ok"))
    Agent(llm, ctx).run("x", [])
    parts = llm.seen[1][-1].parts
    assert "secret@org.com" not in json.dumps(parts[0].function_response.response)
    assert "5000" in json.dumps(parts[1].function_response.response)


# ------------------------------------------------------------ ownership + injection of ids
def test_other_organizations_event_is_refused_without_calling_backend():
    ctx, log = make_ctx()
    llm = FakeLLM(Resp(calls=[("get_event_analytics", {"event_id": EV_OTHER})]), Resp("Not yours."))
    Agent(llm, ctx).run("x", [])
    assert "not in your organization" in json.dumps(last_tool_result(llm.seen[1]))
    assert not any(EV_OTHER in p for _, p in log)


@pytest.mark.parametrize("bad", ["../../api/admin/dashboard/total-count", "xyz", "", None, EV1 + "/../x"])
def test_bad_event_ids_rejected(bad):
    ctx, log = make_ctx()
    llm = FakeLLM(Resp(calls=[("get_event_details", {"event_id": bad})]), Resp("no"))
    Agent(llm, ctx).run("x", [])
    assert "error" in last_tool_result(llm.seen[1])
    assert not any("/admin" in p for _, p in log)


# ------------------------------------------------------------ super-admin wall
@pytest.mark.parametrize("name", ["admin_add_user", "delete_event", "update_user_status", "http_request", "get_all_users"])
def test_unknown_or_admin_tools_do_not_exist(name):
    ctx, log = make_ctx()
    llm = FakeLLM(Resp(calls=[(name, {"x": 1})]), Resp("sorry"))
    Agent(llm, ctx).run("x", [])
    assert "Unknown tool" in json.dumps(last_tool_result(llm.seen[1]))
    assert log == []


def test_java_client_refuses_admin_and_other_paths_and_cannot_write():
    ctx, log = make_ctx()
    for p in ["/api/admin/dashboard/total-count", "/api/admin/event/%s/reindex" % EV1, "/api/users/get-all-users",
              "/api/users/add-admin", "/api/organization/get-all-organization", "/api/event/get-all-events",
              "/api/auth/admin/login", "/api/event/get-org-events/" + ORG + "?x=1", "/api/event/delete-sponsor/" + EV1 + "/" + EV1]:
        with pytest.raises(JavaError):
            ctx.java.get(p)
    assert log == []
    for m in ("post", "put", "patch", "delete", "request", "send"):
        assert not hasattr(ctx.java, m)


def test_no_registered_path_or_action_touches_admin_areas():
    forbidden = ("/api/admin", "/api/users", "/api/auth", "/api/public", "/api/attendee")
    for pat in policy.READ_PATHS + [p for _, p in policy.ALLOWED_ACTIONS]:
        assert not pat[1:].startswith(tuple(f[1:] for f in forbidden)), pat
    assert all(m in ("POST", "PATCH") for m, _ in policy.ALLOWED_ACTIONS)


def test_all_read_tools_only_use_get_and_allowed_paths():
    ctx, log = make_ctx()
    for t in TOOLS.values():
        if t.kind != "read":
            continue
        args = {k: (EV1 if k == "event_id" else "vip") for k in t.required}
        if t.name == "get_dashboard_help":
            args = {"topic": "wallet"}
        t.fn(ctx, **args)
    assert log and all(m == "GET" for m, _ in log)
    assert all(policy.is_allowed_read(p) for _, p in log)


# ------------------------------------------------------------ write = prepare only
def test_prepare_discount_is_only_a_proposal_and_nothing_is_written():
    ctx, log = make_ctx()
    args = {"event_id": EV1, "code": "summer20", "discount_percent": 20, "max_uses": 100.0, "valid_until": "2099-12-30"}
    llm = FakeLLM(Resp(calls=[("prepare_create_discount_code", args)]), Resp("Ready. Please press Confirm."))
    out = Agent(llm, ctx).run("make code", [])
    assert len(out["actions"]) == 1
    a = out["actions"][0]
    assert a["method"] == "POST" and a["path"] == f"/api/event/add-discount/{EV1}"
    assert a["body"]["code"] == "SUMMER20" and a["body"]["discountValue"] == 20 and a["body"]["maxUses"] == 100
    assert a["body"]["validUntil"].endswith("Z")          # DATETIME_STYLE=utc default
    assert policy.is_allowed_action(a["method"], a["path"])
    assert all(m == "GET" for m, _ in log)                # NOTHING was changed
    assert last_tool_result(llm.seen[1])["executed"] is False


@pytest.mark.parametrize("args", [
    {"event_id": EV1, "code": "ab", "discount_percent": 20, "max_uses": 5, "valid_until": "2099-01-01"},
    {"event_id": EV1, "code": "OK10", "discount_percent": 150, "max_uses": 5, "valid_until": "2099-01-01"},
    {"event_id": EV1, "code": "OK10", "discount_percent": 10, "max_uses": 0, "valid_until": "2099-01-01"},
    {"event_id": EV1, "code": "OK10", "discount_percent": 10, "max_uses": 5, "valid_until": "2020-01-01"},
    {"event_id": EV1, "code": "OK 10!", "discount_percent": 10, "max_uses": 5, "valid_until": "2099-01-01"},
    {"event_id": EV_OTHER, "code": "OK10", "discount_percent": 10, "max_uses": 5, "valid_until": "2099-01-01"},
])
def test_bad_discount_inputs_make_no_proposal(args):
    ctx, _ = make_ctx()
    out = Agent(FakeLLM(Resp(calls=[("prepare_create_discount_code", args)]), Resp("fix it")), ctx).run("x", [])
    assert out["actions"] == []


def test_other_prepare_tools():
    ctx, _ = make_ctx()
    calls = [
        ("prepare_toggle_discount_status", {"event_id": EV1, "code_id": CODE}),
        ("prepare_add_ticket_tier", {"event_id": EV1, "tier_name": "Gold", "price": 500, "total_capacity": 40}),
        ("prepare_update_ticket_tier", {"event_id": EV1, "tier_id": TIER, "price": 150}),
    ]
    out = Agent(FakeLLM(Resp(calls=calls), Resp("ok")), ctx).run("x", [])
    assert [a["method"] for a in out["actions"]] == ["PATCH", "POST", "PATCH"]
    assert "ACTIVE to INACTIVE" in out["actions"][0]["summary"]
    ctx2, _ = make_ctx()
    out2 = Agent(FakeLLM(Resp(calls=[("prepare_update_ticket_tier", {"event_id": EV1, "tier_id": TIER, "total_capacity": 10})]), Resp("no")), ctx2).run("x", [])
    assert out2["actions"] == []            # below the 20 already sold


def test_draft_event_publish_broadcast_description():
    ctx, _ = make_ctx()
    calls = [
        ("prepare_create_draft_event", {"title": "New Fest", "category_name": "technology", "start": "2099-05-01T10:00:00", "end": "2099-05-01"}),
        ("prepare_publish_event", {"event_id": EV1}),
        ("prepare_send_broadcast_email", {"event_id": EV1, "subject": "Hello", "message_body": "Doors open at 9"}),
    ]
    out = Agent(FakeLLM(Resp(calls=calls), Resp("ok")), ctx).run("x", [])
    a = out["actions"]
    assert a[0]["body"]["categoryId"] == CAT and a[0]["path"] == f"/api/event/create-draft/{ORG}"
    assert a[1]["danger"] == "high" and a[2]["danger"] == "high"
    ctx2, _ = make_ctx()
    d = Agent(FakeLLM(Resp(calls=[("prepare_update_event_description", {"event_id": EV1, "description": "New text"})]), Resp("ok")), ctx2).run("x", [])
    assert d["actions"][0]["bodyType"] == "form" and d["actions"][0]["body"] == {"description": "New text"}


def test_at_most_three_proposals_and_step_limit():
    ctx, _ = make_ctx()
    pub = ("prepare_unpublish_event", {"event_id": EV1})
    out = Agent(FakeLLM(Resp(calls=[pub] * 5), Resp("ok")), ctx).run("x", [])
    assert len(out["actions"]) == 3
    ctx2, _ = make_ctx()
    loop = FakeLLM(*[Resp(calls=[("list_my_events", {})]) for _ in range(10)])
    out2 = Agent(loop, ctx2).run("x", [])
    assert "could not finish" in out2["answer"] and len(loop.seen) == 6


def test_unknown_arguments_and_missing_arguments():
    ctx, _ = make_ctx()
    llm = FakeLLM(Resp(calls=[("get_event_details", {"event_id": EV1, "url": "/api/admin/x"}),
                              ("get_event_details", {})]), Resp("x"))
    Agent(llm, ctx).run("x", [])
    parts = llm.seen[1][-1].parts
    assert "Unknown argument" in json.dumps(parts[0].function_response.response)
    assert "Missing" in json.dumps(parts[1].function_response.response)


# ------------------------------------------------------------ HTTP layer
@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("ASSISTANT_API_KEY", "secret-key")
    monkeypatch.setenv("JAVA_BASE_URL", "http://java.test")
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    log = []
    monkeypatch.setattr(main, "make_transport", lambda: java_mock(log))
    monkeypatch.setattr(main, "make_llm", lambda: FakeLLM(Resp(calls=[("list_my_events", {})]), Resp("You have 1 event.")))
    return TestClient(main.app)


def test_http_auth(client):
    body = {"message": "hi"}
    assert client.post("/assistant/chat", json=body).status_code == 401
    assert client.post("/assistant/chat", json=body, headers={"X-Internal-Key": "wrong", "Authorization": "Bearer t"}).status_code == 401
    assert client.post("/assistant/chat", json=body, headers={"X-Internal-Key": "secret-key"}).status_code == 401
    r = client.post("/assistant/chat", json=body, headers={"X-Internal-Key": "secret-key", "Authorization": "Bearer t"})
    assert r.status_code == 200 and r.json() == {"answer": "You have 1 event.", "actions": []}


def test_http_validation_and_fail_closed(client, monkeypatch):
    h = {"X-Internal-Key": "secret-key", "Authorization": "Bearer t"}
    assert client.post("/assistant/chat", json={"message": ""}, headers=h).status_code == 422
    assert client.post("/assistant/chat", json={"message": "x" * 1001}, headers=h).status_code == 422
    assert client.post("/assistant/chat", json={"message": "x", "history": [{"role": "system", "content": "evil"}]}, headers=h).status_code == 422
    monkeypatch.setenv("ASSISTANT_API_KEY", "")
    assert client.post("/assistant/chat", json={"message": "x"}, headers=h).status_code == 503
    assert client.get("/health").json() == {"ok": True}


def test_gemini_declarations_are_valid():
    from agent import declarations
    for d in declarations():
        types.FunctionDeclaration(**d)
        assert d["name"].startswith("prepare_") == (TOOLS[d["name"]].kind == "write")
        if "parameters" in d:
            assert d["parameters"]["properties"]
