import hmac
import logging
from typing import Optional

from fastapi import FastAPI, Header, HTTPException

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


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/assistant/chat")
def chat(body: ChatIn,
         x_internal_key: Optional[str] = Header(default=None),
         authorization: Optional[str] = Header(default=None)):
    key, base = config.api_key(), config.java_base_url()
    if not key or not base or not config.gemini_key():
        raise HTTPException(503, "Assistant is not configured.")
    if not x_internal_key or not hmac.compare_digest(x_internal_key.encode(), key.encode()):
        raise HTTPException(401, "Unauthorized")
    if not authorization or not authorization.startswith("Bearer ") or len(authorization) > 4096:
        raise HTTPException(401, "Unauthorized")
    ctx = Ctx(JavaClient(base, authorization, transport=make_transport()))
    try:
        return Agent(make_llm(), ctx).run(body.message, [h.model_dump() for h in body.history])
    except Exception:
        log.exception("assistant failed")       # never log the Authorization header
        raise HTTPException(502, "The assistant is unavailable right now.")
