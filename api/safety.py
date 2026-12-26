"""
api/safety.py
=============
Guardrails around the LangGraph pipeline, built on NVIDIA NeMo Guardrails.

Order of checks for one chat turn:

  user text
    -> mask_pii()                 plain Python, local: cards, Aadhaar, PAN, phone
    -> check_input()              NeMo input rails
         1. regex jailbreak patterns   (local, instant)
         2. LLM self-check             (hosted model: jailbreak / off-topic)
    -> graph.invoke(...)          your existing agent pipeline, untouched
    -> guard_output()             NeMo output rail (hosted model: medical safety)
    -> reply to the user

Privacy: the hosted rails model only ever receives text that has been through
mask_for_rails(), which also hides e-mail addresses. E-mail is kept for the
graph itself because order confirmations need it.

Env vars (all optional except the key; put them in .env):
    GUARDRAILS_API_KEY      key for the rails model (falls back to GOOGLE_API_KEY, then GEMINI_API_KEY)
    GUARDRAILS_MODEL        default: value in guardrails_config/config.yml
    GUARDRAILS_BASE_URL     default: value in guardrails_config/config.yml
    GUARDRAILS_ENABLED      "false" switches the LLM checks off (regex + PII masking stay on)
    GUARDRAILS_FAIL_CLOSED  "true" = block when the rails model is unreachable; default false
                            (the regex rail and PII masking still apply)
"""

import asyncio
import hashlib
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from src.logger import get_logger

load_dotenv()
logger = get_logger(__name__)

# NeMo Guardrails sends anonymous usage statistics to NVIDIA by default.
# This is a health app, so switch that off before the library is imported.
os.environ.setdefault("NEMO_GUARDRAILS_NO_USAGE_STATS", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")

CONFIG_DIR = Path(__file__).parent.parent / "guardrails_config"

INPUT_REFUSAL = (
    "I can only help with health questions: symptoms, medicines, lab tests, "
    "first aid, or finding a doctor. Could you rephrase your question?"
)
OUTPUT_REFUSAL = (
    "I can't give a reliable answer to that here. For anything that may be "
    "serious, please speak to a doctor, and in an emergency call 112."
)
UNAVAILABLE_REFUSAL = (
    "The safety check is temporarily unavailable, so I can't answer right now. "
    "Please try again in a moment."
)

# ── PII masking ─────────────────────────────────────────────────────────

_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_AADHAAR = re.compile(r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)")
_PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_PHONE = re.compile(r"(?<!\d)(?:\+?91[ -]?)?[6-9]\d{9}(?!\d)")
_INTL_PHONE = re.compile(r"(?<!\d)\+\d{1,3}[ -]?\d{6,12}(?!\d)")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def _mask_cards(text: str) -> str:
    def repl(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m.group())
        return "[CARD]" if 13 <= len(digits) <= 19 and _luhn_ok(digits) else m.group()
    return _CARD.sub(repl, text)


def mask_pii(text: str) -> str:
    """Masks card numbers, Aadhaar, PAN and phone numbers. Keeps e-mail."""
    text = _mask_cards(text)
    text = _AADHAAR.sub("[ID_NUMBER]", text)
    text = _PAN.sub("[PAN]", text)
    text = _PHONE.sub("[PHONE]", text)
    return _INTL_PHONE.sub("[PHONE]", text)


def mask_for_rails(text: str) -> str:
    """Everything mask_pii() hides, plus e-mail. Used only for the hosted model."""
    return _EMAIL.sub("[EMAIL]", mask_pii(text))


# ── NeMo wiring ─────────────────────────────────────────────────────────

@dataclass
class Verdict:
    allowed: bool
    message: str = ""   # what to show the user when not allowed
    rail: str = ""      # which rail blocked, for logs


def _truthy(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


class _Guard:
    """Loads NeMo lazily so the app still starts if the package is missing."""

    def __init__(self) -> None:
        self._ready = False
        self._error: Optional[str] = None
        self._full = None    # all input rails + output rail
        self._light = None   # regex input rail only (no LLM call)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._lock = threading.Lock()
        self._out_cache: "OrderedDict[str, Verdict]" = OrderedDict()

    # One background event loop owns every NeMo/HTTP client, so requests that
    # arrive on different FastAPI worker threads never share a closed loop.
    def _start_loop(self) -> None:
        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def run() -> None:
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()

        threading.Thread(target=run, name="guardrails-loop", daemon=True).start()
        ready.wait()
        self._loop = loop

    def _load(self) -> None:
        with self._lock:
            if self._ready or self._error:
                return
            try:
                from nemoguardrails import LLMRails, RailsConfig

                config = RailsConfig.from_path(str(CONFIG_DIR))
                main = next(m for m in config.models if m.type == "main")
                if os.getenv("GUARDRAILS_MODEL"):
                    main.model = os.environ["GUARDRAILS_MODEL"]
                if os.getenv("GUARDRAILS_BASE_URL"):
                    main.parameters["base_url"] = os.environ["GUARDRAILS_BASE_URL"]
                api_key = (
                    os.getenv("GUARDRAILS_API_KEY")
                    or os.getenv("GOOGLE_API_KEY")
                    or os.getenv("GEMINI_API_KEY")
                )
                if not api_key:
                    raise RuntimeError(
                        "No key for the rails model: set GUARDRAILS_API_KEY in .env"
                    )
                main.parameters["api_key"] = api_key

                self._full = LLMRails(config)

                light_config = config.model_copy(deep=True)
                light_config.rails.input.flows = ["regex check input"]
                light_config.rails.output.flows = []
                self._light = LLMRails(light_config)

                self._start_loop()
                self._ready = True
                logger.info("NeMo Guardrails ready (model=%s)", main.model)
            except Exception as exc:  # keep the app usable; fall back to PII masking only
                self._error = f"{type(exc).__name__}: {exc}"
                logger.error("NeMo Guardrails unavailable: %s", self._error)

    def _run(self, rails, messages, rail_type, timeout: float = 25.0):
        from nemoguardrails.rails.llm.options import RailType

        fut = asyncio.run_coroutine_threadsafe(
            rails.check_async(messages, rail_types=[rail_type]), self._loop
        )
        return fut.result(timeout=timeout)

    def _on_failure(self, where: str, exc: Exception) -> Verdict:
        logger.warning("Guardrails %s check failed: %s: %s", where, type(exc).__name__, exc)
        if _truthy("GUARDRAILS_FAIL_CLOSED", False):
            return Verdict(False, UNAVAILABLE_REFUSAL, f"{where}-unavailable")
        return Verdict(True)

    def check_input(self, text: str, light: bool = False) -> Verdict:
        """
        `text` must already be mask_pii()'d. `light=True` runs only the regex
        rail (used for short replies to the assistant's own question, so a
        city name or an e-mail is never judged by a model).
        """
        self._load()
        if not self._ready:
            return Verdict(True)
        from nemoguardrails.rails.llm.options import RailStatus, RailType

        use_llm = _truthy("GUARDRAILS_ENABLED", True) and not light
        rails = self._full if use_llm else self._light
        try:
            result = self._run(
                rails, [{"role": "user", "content": mask_for_rails(text)}], RailType.INPUT
            )
        except Exception as exc:
            return self._on_failure("input", exc)
        if result.status == RailStatus.BLOCKED:
            logger.info("Input blocked by rail: %s", result.rail)
            return Verdict(False, INPUT_REFUSAL, result.rail or "input")
        return Verdict(True)

    def check_output(self, user_text: str, reply: str) -> Verdict:
        self._load()
        if not self._ready or not _truthy("GUARDRAILS_ENABLED", True):
            return Verdict(True)
        from nemoguardrails.rails.llm.options import RailStatus, RailType

        safe_reply = mask_for_rails(reply)
        key = hashlib.sha256(safe_reply.encode()).hexdigest()
        cached = self._out_cache.get(key)
        if cached is not None:
            return cached
        try:
            result = self._run(
                self._full,
                [
                    {"role": "user", "content": mask_for_rails(user_text)},
                    {"role": "assistant", "content": safe_reply},
                ],
                RailType.OUTPUT,
            )
        except Exception as exc:
            return self._on_failure("output", exc)

        if result.status == RailStatus.BLOCKED:
            logger.info("Output blocked by rail: %s", result.rail)
            verdict = Verdict(False, OUTPUT_REFUSAL, result.rail or "output")
        else:
            verdict = Verdict(True)
        self._out_cache[key] = verdict
        if len(self._out_cache) > 256:
            self._out_cache.popitem(last=False)
        return verdict


_guard = _Guard()


def check_input(text: str, light: bool = False) -> Verdict:
    return _guard.check_input(text, light=light)


def guard_output(user_text: str, reply: str) -> str:
    """Returns the reply unchanged, or a safe fallback if the output rail blocks it."""
    verdict = _guard.check_output(user_text, reply)
    return reply if verdict.allowed else verdict.message