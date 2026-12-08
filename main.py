import hmac
import json
import logging
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse

import config
from agent import Agent, GeminiLLM
from javaclient import JavaClient
from models import ChatIn
from tools import Ctx

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("assistant")
app = FastAPI(title="EventSphere Organizer Assistant")


def make_llm():                 # tests replace these two functions
    return GeminiLLM(config.gemini_key(), config.gemini_model())


def make_transport():
    return None


def _authorize(x_internal_key: Optional[str], authorization: Optional[str]) -> Ctx:
    missing = config.missing_settings()
    if missing:
        log.error("Assistant is not configured. Missing: %s", ", ".join(missing))
        raise HTTPException(503, "Assistant is not configured. Missing: " + ", ".join(missing))
    key, base = config.api_key(), config.java_base_url()
    if not x_internal_key or not hmac.compare_digest(x_internal_key.encode(), key.encode()):
        raise HTTPException(401, "Unauthorized")
    if not authorization or not authorization.startswith("Bearer ") or len(authorization) > 4096:
        raise HTTPException(401, "Authorization header must be: Bearer <organizer access token>")
    return Ctx(JavaClient(base, authorization, transport=make_transport()))


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/assistant/chat")
def chat(body: ChatIn,
         x_internal_key: Optional[str] = Header(default=None),
         authorization: Optional[str] = Header(default=None)):
    ctx = _authorize(x_internal_key, authorization)
    try:
        return Agent(make_llm(), ctx).run(body.message, [h.model_dump() for h in body.history])
    except Exception:
        log.exception("assistant failed")       # never log the Authorization header
        raise HTTPException(502, "The assistant is unavailable right now.")


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/assistant/chat/stream")
def chat_stream(body: ChatIn,
                x_internal_key: Optional[str] = Header(default=None),
                authorization: Optional[str] = Header(default=None)):
    """Same job as /assistant/chat, but the answer is sent as Server-Sent Events while it is written."""
    ctx = _authorize(x_internal_key, authorization)     # auth errors are normal JSON errors, before streaming starts
    history = [h.model_dump() for h in body.history]

    def gen():
        try:
            for event, data in Agent(make_llm(), ctx).run_stream(body.message, history):
                yield _sse(event, data)
        except Exception:
            log.exception("assistant stream failed")
            yield _sse("error", {"message": "The assistant is unavailable right now."})

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})
