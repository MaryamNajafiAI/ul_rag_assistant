"""FastAPI front-end for the UL RAG assistant.

Each client gets its own conversation: pass back the ``session_id`` from a response to keep
the conversational memory, or omit it to start a new conversation.
"""
from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

from ul_rag_assistant.ul_rag.interfaces.chat_session import RAGChatSession

app = FastAPI(title="UL RAG Assistant API")

MAX_SESSIONS = 1000  # least recently used conversations are dropped beyond this
_sessions: "OrderedDict[str, RAGChatSession]" = OrderedDict()
_lock = threading.Lock()


class Query(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    mode: Literal["student", "staff"] = "student"
    locale: str = "IE"
    session_id: Optional[str] = None


class Answer(BaseModel):
    session_id: str
    answer: str
    citations: List[Dict[str, Any]]
    meta: Dict[str, Any]


def _session_for(q: Query) -> RAGChatSession:
    sid = q.session_id or str(uuid.uuid4())
    with _lock:
        session = _sessions.get(sid)
        if session is None or session.mode != q.mode or session.locale != q.locale:
            session = RAGChatSession(mode=q.mode, locale=q.locale, session_id=sid)
        _sessions[sid] = session
        _sessions.move_to_end(sid)
        while len(_sessions) > MAX_SESSIONS:
            _sessions.popitem(last=False)
    return session


@app.post("/chat", response_model=Answer)
def chat(q: Query) -> Answer:
    session = _session_for(q)
    turn = session.ask(q.question)
    return Answer(
        session_id=session.session_id,
        answer=turn.content or "",
        citations=turn.citations,
        meta=turn.meta,
    )


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}
