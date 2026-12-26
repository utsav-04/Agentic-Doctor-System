
import uuid
from typing import Any, Dict, Optional

_sessions: Dict[str, Dict[str, Any]] = {}


def _blank_session(owner_oid: Optional[str] = None) -> Dict[str, Any]:
    return {"graph_state": {}, "waiting_for": None, "history": [], "owner_oid": owner_oid}


def create_session(owner_oid: str) -> str:
    session_id = str(uuid.uuid4())
    _sessions[session_id] = _blank_session(owner_oid)
    return session_id


def get_session(session_id: str) -> Optional[Dict[str, Any]]:
    return _sessions.get(session_id)


def update_session(session_id: str, **fields) -> None:
    session = _sessions.setdefault(session_id, _blank_session())
    session.update(fields)


def append_history(session_id: str, role: str, content: str) -> None:
    session = _sessions.setdefault(session_id, _blank_session())
    session["history"].append({"role": role, "content": content})