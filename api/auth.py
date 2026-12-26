import os
from urllib.parse import urlencode

import msal
from dotenv import load_dotenv
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from api import user_store
from src.logger import get_logger

load_dotenv()
logger = get_logger(__name__)

TENANT_ID = os.getenv("ENTRA_TENANT_ID", "")
CLIENT_ID = os.getenv("ENTRA_CLIENT_ID", "")
CLIENT_SECRET = os.getenv("ENTRA_CLIENT_SECRET", "")

# Public base URL of THIS app — no trailing slash. Used to build the
# redirect URIs and to check the Origin header on state-changing requests.
APP_BASE_URL = os.getenv("APP_BASE_URL", "http://localhost:8000").rstrip("/")
REDIRECT_URI = f"{APP_BASE_URL}/auth/callback"
POST_LOGOUT_URI = f"{APP_BASE_URL}/signed-out"

AUTHORITY = f"https://login.microsoftonline.com/{TENANT_ID}"

# Sign-in only: MSAL adds openid/profile/offline_access itself, and we call
# no downstream API, so no extra scopes are requested.
SCOPES: list = []

router = APIRouter()


def _msal_app() -> msal.ConfidentialClientApplication:
    """Built fresh on every call (deliberately NOT cached).

    Building it fetches Entra's metadata over the network, and we don't want
    a missing/typo'd tenant to crash startup, so it is lazy. A cached app
    would also keep one HTTP connection pool alive between /login and
    /auth/callback; the user spends a while typing their password in
    between, Microsoft closes the idle connection, and the token POST then
    fails with RemoteDisconnected. We keep no MSAL token cache (tokens are
    never stored), so nothing is lost by rebuilding."""
    if not (TENANT_ID and CLIENT_ID and CLIENT_SECRET):
        raise HTTPException(
            status_code=500,
            detail="Entra is not configured: set ENTRA_TENANT_ID, ENTRA_CLIENT_ID and ENTRA_CLIENT_SECRET.",
        )
    return msal.ConfidentialClientApplication(
        CLIENT_ID, authority=AUTHORITY, client_credential=CLIENT_SECRET
    )


@router.get("/login")
def login(request: Request):
    # MSAL generates state, nonce and the PKCE verifier; we only need to
    # hold the returned flow dict until the callback.
    flow = _msal_app().initiate_auth_code_flow(SCOPES, redirect_uri=REDIRECT_URI)
    request.session["auth_flow"] = flow
    return RedirectResponse(flow["auth_uri"])


@router.get("/auth/callback")
def auth_callback(request: Request):
    flow = request.session.pop("auth_flow", None)
    if not flow:
        # Callback hit without a login in progress (expired cookie, replay,
        # or someone opening this URL directly) — just start over.
        return RedirectResponse("/login")

    # Validates state/nonce/PKCE and exchanges the code for tokens.
    result = _msal_app().acquire_token_by_auth_code_flow(
        flow, dict(request.query_params)
    )

    if "error" in result:
        logger.warning(
            "Entra sign-in failed: %s — %s",
            result.get("error"), result.get("error_description"),
        )
        return HTMLResponse(
            "<h3>Sign-in failed</h3><p>Please <a href='/login'>try again</a>.</p>",
            status_code=401,
        )

    claims = result.get("id_token_claims", {})

    # Single-tenant check. The authority already points at our tenant, but
    # verifying the claim keeps this safe if someone later switches the
    # authority to /common or /organizations.
    if claims.get("tid") != TENANT_ID:
        logger.warning("Rejected sign-in from tenant %s", claims.get("tid"))
        return HTMLResponse("<h3>Access denied</h3><p>Wrong tenant.</p>", status_code=403)

    oid = claims.get("oid")
    if not oid:
        logger.warning("Token has no oid claim")
        return HTMLResponse("<h3>Sign-in failed</h3><p>Missing user id.</p>", status_code=401)

    name = claims.get("name", "")
    email = claims.get("email") or claims.get("preferred_username", "")

    # Authorization data lives in MySQL. First sign-in creates a 'customer'
    # row; an existing row keeps whatever role an admin gave it.
    try:
        db_user = user_store.upsert_on_login(oid, name, email)
    except Exception:
        logger.exception("Could not read/write app_users")
        return HTMLResponse(
            "<h3>Service unavailable</h3><p>Please try again shortly.</p>",
            status_code=503,
        )

    if not db_user["is_active"]:
        logger.warning("Rejected deactivated user %s", email)
        return HTMLResponse(
            "<h3>Access denied</h3><p>Your account has been deactivated. "
            "Contact an administrator.</p>"
            "<p><a href='/logout'>Sign out</a></p>",
            status_code=403,
        )

    # Only identity goes in the cookie — NOT the role (that is re-read from
    # the database on every request) and never tokens. Starlette's session
    # cookie is signed (tamper-proof) but NOT encrypted.
    request.session["user"] = {"oid": oid, "name": name, "email": email}
    logger.info("Signed in %s", request.session["user"]["email"])
    return RedirectResponse("/")


@router.get("/logout")
def logout(request: Request):
    request.session.clear()
    params = urlencode({"post_logout_redirect_uri": POST_LOGOUT_URI})
    return RedirectResponse(f"{AUTHORITY}/oauth2/v2.0/logout?{params}")


@router.get("/signed-out")
def signed_out():
    return HTMLResponse(
        "<h3>You've been signed out.</h3><p><a href='/login'>Sign in again</a></p>"
    )


@router.get("/me")
def me(request: Request):
    user = require_user(request)
    return {"name": user["name"], "email": user["email"], "role": user["role"]}


# ── Dependencies used by the protected endpoints in api/main.py ──────────

def require_user(request: Request) -> dict:
    """
    401 unless there's a signed-in user in the session cookie. Returns the
    user with their CURRENT role from MySQL: {oid, name, email, role}.
    """
    session_user = request.session.get("user")
    if not session_user:
        raise HTTPException(status_code=401, detail="Not signed in")

    db_user = user_store.get_user(session_user["oid"])
    if db_user is None:
        # Row was deleted after sign-in — force a fresh login.
        request.session.clear()
        raise HTTPException(status_code=401, detail="Not signed in")
    if not db_user["is_active"]:
        raise HTTPException(status_code=403, detail="Account deactivated")

    return {
        "oid": db_user["oid"],
        "name": db_user["name"] or session_user.get("name", ""),
        "email": db_user["email"] or session_user.get("email", ""),
        "role": db_user["role"],
    }


def require_role(*allowed: str):
    """
    Dependency factory:  Depends(require_role("admin"))
    403 unless the signed-in user's role is one of `allowed`.
    """
    def _check(user: dict = Depends(require_user)) -> dict:
        if user["role"] not in allowed:
            raise HTTPException(status_code=403, detail="Insufficient permissions")
        return user
    return _check


def verify_origin(request: Request) -> None:
    """
    CSRF guard for state-changing requests. SameSite=Lax on the cookie
    already blocks most cross-site POSTs; this additionally rejects any
    request whose Origin header names a different site.
    """
    origin = request.headers.get("origin")
    if origin and origin.rstrip("/") != APP_BASE_URL:
        raise HTTPException(status_code=403, detail="Cross-origin request blocked")