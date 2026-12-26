# """
# api/main.py
# ============
# FastAPI backend for the Agentic Doctor System web chat.

# Endpoints:
#   GET  /            -> serves the chat UI (static/index.html)
#   POST /session     -> creates a new chat session, returns session_id
#   POST /chat        -> sends one message within a session, returns the reply

# Run from your project root:
#     uvicorn api.main:app --reload --port 8000
# Then open http://localhost:8000
# """

# import re
# import sys
# from pathlib import Path
# from typing import List, Optional

# from fastapi import FastAPI, HTTPException
# from fastapi.staticfiles import StaticFiles
# from fastapi.responses import FileResponse
# from pydantic import BaseModel

# sys.path.insert(0, str(Path(__file__).parent.parent))

# from src.graph.graphs import build_graph
# from api.session_manager import append_history, create_session, get_session, update_session
# from src.logger import get_logger

# logger = get_logger(__name__)

# app = FastAPI(title="Agentic Doctor System")

# # Graph is built once at startup and reused for every request — it's just
# # a compiled node/edge definition, no per-conversation state lives on it.
# graph = build_graph()

# STATIC_DIR = Path(__file__).parent.parent / "static"
# STATIC_DIR.mkdir(exist_ok=True)
# app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# AGE_PATTERN = re.compile(r"\b(\d{1,3})\s*(?:years?|yrs?|y/?o)\b", re.IGNORECASE)
# LOCATION_SPLIT = re.compile(r"\s*,\s*")


# class ChatRequest(BaseModel):
#     session_id: str
#     message: str
#     tool: Optional[str] = None  # "medicine" | "lab" | "doctor" | "first_aid" | None (= Auto)


# class ChatResponse(BaseModel):
#     session_id: str
#     reply: str
#     criticality: Optional[str] = None
#     plan: Optional[List[str]] = None
#     awaiting: Optional[str] = None  # "location" | "follow_up" | None


# def _extract_age(text: str) -> str:
#     """Best-effort — picks up '25 years old', '8 yrs', etc. from free text.
#     If nothing matches, medicine_finder defaults to adult dosage (age=-1)."""
#     match = AGE_PATTERN.search(text)
#     return match.group(1) if match else ""


# @app.get("/")
# def serve_index():
#     return FileResponse(str(STATIC_DIR / "index.html"))


# @app.post("/session")
# def new_session():
#     session_id = create_session()
#     logger.info("New session created: %s", session_id)
#     return {"session_id": session_id}


# @app.post("/chat", response_model=ChatResponse)
# def chat(req: ChatRequest):
#     session = get_session(req.session_id)
#     if session is None:
#         raise HTTPException(status_code=404, detail="Unknown session_id — call POST /session first.")

#     append_history(req.session_id, "user", req.message)
#     waiting_for = session.get("waiting_for")
#     prev_state = session.get("graph_state", {})

#     # ── Resuming: doctor tool paused for location ───────────────────
#     if waiting_for == "location":
#         parts = LOCATION_SPLIT.split(req.message.strip())
#         if len(parts) >= 2:
#             user_city, user_state = parts[0], parts[1]
#         else:
#             user_city, user_state = "", parts[0]

#         result = graph.invoke({
#             **prev_state,
#             "user_state": user_state.title(),
#             "user_city": user_city.title(),
#         })

#     # ── Resuming: answer to "want lab/doctor too?" ──────────────────
#     elif waiting_for == "follow_up":
#         offered = prev_state.get("follow_up_offered", [])
#         answer = req.message.strip().lower()

#         if "both" in answer or "yes" in answer:
#             selected = offered
#         else:
#             selected = [t for t in offered if t in answer]

#         if not selected:
#             reply = "No problem — let me know if you need anything else."
#             update_session(req.session_id, waiting_for=None)
#             append_history(req.session_id, "assistant", reply)
#             return ChatResponse(session_id=req.session_id, reply=reply, awaiting=None)

#         extended_plan = list(dict.fromkeys(prev_state.get("plan", []) + selected))
#         result = graph.invoke({**prev_state, "plan": extended_plan})

#     # ── Fresh query — new symptoms/question, nothing pending ────────
#     else:
#         result = graph.invoke({
#             "user_input": req.message,
#             "user_age": _extract_age(req.message),
#             "forced_tool": req.tool,
#         })

#     # ── Doctor tool needs location — pause and ask ───────────────────
#     if result.get("stage") == "doctor_need_location":
#         reply = "To find a nearby doctor, could you share your city and state? (e.g. 'Mumbai, Maharashtra')"
#         update_session(req.session_id, graph_state=result, waiting_for="location")
#         append_history(req.session_id, "assistant", reply)
#         return ChatResponse(session_id=req.session_id, reply=reply, awaiting="location")

#     # ── Normal completion (possibly with a follow-up offer attached) ─
#     final_response = result.get("final_response", "Sorry, I couldn't process that.")
#     awaiting = "follow_up" if result.get("follow_up_offered") else None

#     update_session(req.session_id, graph_state=result, waiting_for=awaiting)
#     append_history(req.session_id, "assistant", final_response)

#     return ChatResponse(
#         session_id=req.session_id,
#         reply=final_response,
#         criticality=result.get("criticality"),
#         plan=result.get("plan"),
#         awaiting=awaiting,
#     )



import os
import re
import sys
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel
from starlette.middleware.sessions import SessionMiddleware
from starlette.requests import Request

load_dotenv()

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.graph.graphs import build_graph
from api import auth
from api import safety, user_store
from api.auth import require_role, require_user, verify_origin
from api.session_manager import append_history, create_session, get_session, update_session
from src.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(title="Agentic Doctor System")

# ── Auth wiring ──────────────────────────────────────────────────────
# Cookie is SIGNED with SESSION_SECRET (tamper-proof) but not encrypted, so
# auth.py stores only identity claims in it — never tokens.
_SESSION_SECRET = os.getenv("SESSION_SECRET")
if not _SESSION_SECRET or len(_SESSION_SECRET) < 32:
    raise RuntimeError("Set SESSION_SECRET in .env to a random string of 32+ characters.")

app.add_middleware(
    SessionMiddleware,
    secret_key=_SESSION_SECRET,
    session_cookie="doctor_session",
    same_site="lax",
    https_only=auth.APP_BASE_URL.startswith("https"),
    max_age=8 * 60 * 60,
)
app.include_router(auth.router)

# Creates the app_users table in MySQL on first run (no-op afterwards).
user_store.init_db()

# Graph is built once at startup and reused for every request — it's just
# a compiled node/edge definition, no per-conversation state lives on it.
graph = build_graph()

STATIC_DIR = Path(__file__).parent.parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

AGE_PATTERN = re.compile(r"\b(\d{1,3})\s*(?:years?|yrs?|y/?o)\b", re.IGNORECASE)
LOCATION_SPLIT = re.compile(r"\s*,\s*")


class ChatRequest(BaseModel):
    session_id: str
    message: str
    tool: Optional[str] = None  # "medicine" | "lab" | "doctor" | "first_aid" | None (= Auto)


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    criticality: Optional[str] = None
    plan: Optional[List[str]] = None
    awaiting: Optional[str] = None  # "location" | "follow_up" | None


def _extract_age(text: str) -> str:
    """Best-effort — picks up '25 years old', '8 yrs', etc. from free text.
    If nothing matches, medicine_finder defaults to adult dosage (age=-1)."""
    match = AGE_PATTERN.search(text)
    return match.group(1) if match else ""


@app.get("/")
def serve_index(request: Request):
    if not request.session.get("user"):
        return RedirectResponse("/login")
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/session", dependencies=[Depends(verify_origin)])
def new_session(user: dict = Depends(require_user)):
    session_id = create_session(owner_oid=user["oid"])
    logger.info("New session %s for user %s", session_id, user["oid"])
    return {"session_id": session_id}


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(verify_origin)])
def chat(req: ChatRequest, user: dict = Depends(require_user)):
    session = get_session(req.session_id)
    # Same 404 for "missing" and "someone else's" so session_ids can't be probed.
    if session is None or session.get("owner_oid") != user["oid"]:
        raise HTTPException(status_code=404, detail="Unknown session_id — call POST /session first.")

    # ── Guardrails, input side: mask PII, then run the input rails ──────
    # Everything below (history, graph, logs) sees the masked text only.
    req.message = safety.mask_pii(req.message)
    waiting_for = session.get("waiting_for")
    # A short reply to the assistant's own question (a city, "both", a name and
    # e-mail) only gets the instant regex check, never the hosted model.
    short_reply = bool(waiting_for) and len(req.message.split()) <= 6
    verdict = safety.check_input(req.message, light=short_reply)
    if not verdict.allowed:
        append_history(req.session_id, "user", req.message)
        append_history(req.session_id, "assistant", verdict.message)
        # Session state is left untouched, so a pending question stays pending.
        return ChatResponse(session_id=req.session_id, reply=verdict.message, awaiting=waiting_for)

    append_history(req.session_id, "user", req.message)
    prev_state = session.get("graph_state", {})

    # ── Resuming: doctor tool paused for location ───────────────────
    if waiting_for == "location":
        parts = LOCATION_SPLIT.split(req.message.strip())
        if len(parts) >= 2:
            user_city, user_state = parts[0], parts[1]
        else:
            user_city, user_state = "", parts[0]

        result = graph.invoke({
            **prev_state,
            "user_state": user_state.title(),
            "user_city": user_city.title(),
        })

    # ── Resuming: an order/booking tool paused for a patient name ────
    elif waiting_for == "patient_name":
        result = graph.invoke({
            **prev_state,
            "patient_name": req.message.strip().title(),
        })

    # ── Resuming: answer to "want lab/doctor too?" ──────────────────
    elif waiting_for == "follow_up":
        offered = prev_state.get("follow_up_offered", [])
        answer = req.message.strip().lower()

        if "both" in answer or "yes" in answer:
            selected = offered
        else:
            selected = [t for t in offered if t in answer]

        if not selected:
            reply = "No problem — let me know if you need anything else."
            update_session(req.session_id, waiting_for=None)
            append_history(req.session_id, "assistant", reply)
            return ChatResponse(session_id=req.session_id, reply=reply, awaiting=None)

        extended_plan = list(dict.fromkeys(prev_state.get("plan", []) + selected))
        result = graph.invoke({**prev_state, "plan": extended_plan})

    # ── Fresh query — new symptoms/question, nothing pending ────────
    else:
        result = graph.invoke({
            "user_input": req.message,
            "user_age": _extract_age(req.message),
            "forced_tool": req.tool,
        })

    # ── Doctor tool needs location — pause and ask ───────────────────
    if result.get("stage") == "doctor_need_location":
        reply = "To find a nearby doctor, could you share your city and state? (e.g. 'Mumbai, Maharashtra')"
        update_session(req.session_id, graph_state=result, waiting_for="location")
        append_history(req.session_id, "assistant", reply)
        return ChatResponse(session_id=req.session_id, reply=reply, awaiting="location")

    # ── Order/booking tool needs a patient name — pause and ask ──────
    if result.get("stage") == "need_patient_name":
        reply = "Who is this order/appointment for? (patient's name)"
        update_session(req.session_id, graph_state=result, waiting_for="patient_name")
        append_history(req.session_id, "assistant", reply)
        return ChatResponse(session_id=req.session_id, reply=reply, awaiting="patient_name")

    # ── Normal completion (possibly with a follow-up offer attached) ─
    final_response = result.get("final_response", "Sorry, I couldn't process that.")
    # Guardrails, output side: medical-safety check on the finished reply.
    final_response = safety.guard_output(req.message, final_response)
    awaiting = "follow_up" if result.get("follow_up_offered") else None

    update_session(req.session_id, graph_state=result, waiting_for=awaiting)
    append_history(req.session_id, "assistant", final_response)

    return ChatResponse(
        session_id=req.session_id,
        reply=final_response,
        criticality=result.get("criticality"),
        plan=result.get("plan"),
        awaiting=awaiting,
    )


# ── Admin endpoints (role = 'admin' only) ────────────────────────────
class RoleChange(BaseModel):
    role: str  # "customer" | "admin"


class ActiveChange(BaseModel):
    active: bool


@app.get("/admin/users")
def admin_list_users(admin: dict = Depends(require_role("admin"))):
    return {"users": user_store.list_users()}


@app.post("/admin/users/{oid}/role", dependencies=[Depends(verify_origin)])
def admin_set_role(oid: str, body: RoleChange, admin: dict = Depends(require_role("admin"))):
    # Stops the last admin from demoting themselves and locking everyone out.
    if oid == admin["oid"]:
        raise HTTPException(status_code=400, detail="You cannot change your own role.")
    if body.role not in user_store.VALID_ROLES:
        raise HTTPException(status_code=400, detail=f"role must be one of {sorted(user_store.VALID_ROLES)}")
    if not user_store.set_role(oid, body.role):
        raise HTTPException(status_code=404, detail="User not found")
    logger.info("Admin %s set role of %s to %s", admin["email"], oid, body.role)
    return {"oid": oid, "role": body.role}


@app.post("/admin/users/{oid}/active", dependencies=[Depends(verify_origin)])
def admin_set_active(oid: str, body: ActiveChange, admin: dict = Depends(require_role("admin"))):
    if oid == admin["oid"]:
        raise HTTPException(status_code=400, detail="You cannot deactivate yourself.")
    if not user_store.set_active(oid, body.active):
        raise HTTPException(status_code=404, detail="User not found")
    logger.info("Admin %s set active=%s for %s", admin["email"], body.active, oid)
    return {"oid": oid, "active": body.active}