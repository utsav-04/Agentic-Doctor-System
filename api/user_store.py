"""
api/user_store.py
=================
Authorization data for the main app, kept in MySQL.

Entra ID answers "WHO is this?" (authentication, tenant check).
This table answers "WHAT may they do here?" (authorization): customer or admin.

Why key on `oid`: it is Entra's permanent object ID for the user. Emails and
display names can change; the oid never does.

Env var (put in .env):
    AUTH_DB_URL=mysql+pymysql://<user>:<password>@127.0.0.1:3307/<database>

Install (you already have these for order-management-app):
    pip install sqlalchemy pymysql
"""

import os
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from sqlalchemy import Boolean, DateTime, Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

load_dotenv()

ROLE_CUSTOMER = "customer"
ROLE_ADMIN = "admin"
VALID_ROLES = {ROLE_CUSTOMER, ROLE_ADMIN}

_DB_URL = os.getenv("AUTH_DB_URL")
if not _DB_URL:
    raise RuntimeError(
        "Set AUTH_DB_URL in .env, e.g. mysql+pymysql://user:pass@127.0.0.1:3307/your_db"
    )

# pool_pre_ping + pool_recycle: MySQL closes idle connections after a while;
# without these the first request after a quiet period can fail.
_engine = create_engine(_DB_URL, pool_pre_ping=True, pool_recycle=280)
_Session = sessionmaker(bind=_engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class AppUser(Base):
    __tablename__ = "app_users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    oid: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    email: Mapped[str] = mapped_column(String(255), default="")
    name: Mapped[str] = mapped_column(String(255), default="")
    role: Mapped[str] = mapped_column(String(20), default=ROLE_CUSTOMER, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    last_login_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


def init_db() -> None:
    """Creates the app_users table if it does not exist. Call once at startup."""
    Base.metadata.create_all(_engine)


@contextmanager
def _session():
    s = _Session()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


def _to_dict(u: AppUser) -> Dict[str, Any]:
    return {
        "oid": u.oid,
        "email": u.email,
        "name": u.name,
        "role": u.role,
        "is_active": u.is_active,
    }


def upsert_on_login(oid: str, name: str, email: str) -> Dict[str, Any]:
    """
    Called right after Entra has verified the user (and the tenant check passed).

    First sign-in  -> creates the row with role 'customer' (just-in-time
                      provisioning). Nobody becomes admin automatically.
    Later sign-ins -> refreshes name/email/last_login, and NEVER touches the
                      role, so an admin's promotion survives re-login.
    """
    with _session() as s:
        user = s.scalar(select(AppUser).where(AppUser.oid == oid))
        if user is None:
            user = AppUser(oid=oid, name=name, email=email, role=ROLE_CUSTOMER)
            s.add(user)
        else:
            user.name = name or user.name
            user.email = email or user.email
        user.last_login_at = datetime.utcnow()
        s.flush()
        return _to_dict(user)


def get_user(oid: str) -> Optional[Dict[str, Any]]:
    with _session() as s:
        user = s.scalar(select(AppUser).where(AppUser.oid == oid))
        return _to_dict(user) if user else None


def list_users() -> List[Dict[str, Any]]:
    with _session() as s:
        return [_to_dict(u) for u in s.scalars(select(AppUser).order_by(AppUser.id))]


def set_role(oid: str, role: str) -> bool:
    """Returns False if the user does not exist. Raises ValueError on a bad role."""
    if role not in VALID_ROLES:
        raise ValueError(f"role must be one of {sorted(VALID_ROLES)}")
    with _session() as s:
        user = s.scalar(select(AppUser).where(AppUser.oid == oid))
        if user is None:
            return False
        user.role = role
        return True


def set_active(oid: str, active: bool) -> bool:
    """Deactivate = blocked in the app immediately, even though Entra still signs them in."""
    with _session() as s:
        user = s.scalar(select(AppUser).where(AppUser.oid == oid))
        if user is None:
            return False
        user.is_active = active
        return True