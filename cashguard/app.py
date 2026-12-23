"""The web app: a replay you can play, the model's results, and the investigator."""

import json
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .cases import CaseBook
from .investigator import InvestigatorError, investigate, written_by_rules
from .train import REPORT

WEB = Path(__file__).resolve().parent.parent / "web"
state = {}


@asynccontextmanager
async def lifespan(_):
    state["book"] = CaseBook()
    yield


app = FastAPI(title="CASHGUARD", lifespan=lifespan)
recent_ai_calls = deque()
AI_CALLS_PER_HOUR = 20


@app.get("/api/cases")
def cases():
    return sorted(state["book"].rings)


@app.get("/api/cases/{ring_id}")
def case(ring_id: int):
    if ring_id not in state["book"].rings:
        raise HTTPException(404, "No such case")
    return state["book"].case(ring_id)


@app.get("/api/results")
def results():
    return json.loads(REPORT.read_text())


@app.post("/api/cases/{ring_id}/investigate/{account_id}")
def report(ring_id: int, account_id: str):
    book = state["book"]
    if ring_id not in book.rings or account_id not in book.accounts:
        raise HTTPException(404, "No such case")
    facts = book.facts(ring_id, account_id)
    if facts is None:
        raise HTTPException(404, "This account was never flagged")
    if os.environ.get("MODEL_API_KEY"):
        now = time.time()
        while recent_ai_calls and now - recent_ai_calls[0] > 3600:
            recent_ai_calls.popleft()
        if len(recent_ai_calls) >= AI_CALLS_PER_HOUR:
            raise HTTPException(429, "The AI has done enough work this hour. Try later.")
        recent_ai_calls.append(now)
        try:
            result = investigate(book, facts)
        except InvestigatorError as error:
            raise HTTPException(502, str(error))
    else:
        result = written_by_rules(book, facts)
    return {**result, "place": facts["place"], "minutes_left": facts["minutes_left"]}


@app.get("/")
def home():
    return FileResponse(WEB / "index.html")


app.mount("/", StaticFiles(directory=WEB), name="web")
