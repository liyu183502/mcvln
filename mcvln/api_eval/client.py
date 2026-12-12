"""Single-request visual Chat Completions transport for MC-VLN. Python 3.10+."""
from __future__ import annotations

import base64
from contextlib import closing
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import ipaddress
import json
import math
import re
import time
from urllib.parse import urlsplit

from . import validate_action


PROMPT = """Navigate in Minecraft using the current first-person image, the navigation instruction
and your previous actions. Choose exactly one next action. forward moves about 0.2 blocks
per tick (1 to 25 ticks). left and right turn in place 10 degrees per tick (1 to 9 ticks).
Use stop with 0 ticks when you reach the destination. Return only a JSON object with
action ("forward", "left", "right" or "stop") and integer ticks, e.g. {"action":"forward","ticks":5}."""
_FIELDS = {"id", "step", "model", "instruction", "history", "jpeg"}
_RESPONSE_LIMIT = 1024 * 1024


def _endpoint(url):
    if not isinstance(url, str) or re.search(r"[^!-~]|[?#\\]", url):
        raise ValueError("Invalid endpoint URL")
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError:
        raise ValueError("Invalid endpoint URL") from None
    if (not host or parts.username is not None or port == 0 or "%" in parts.netloc
            or not parts.path.endswith("/chat/completions")):
        raise ValueError("Expected a full chat/completions endpoint")
    authority = f"[{host}]" if ":" in host else host
    if parts.netloc.lower() != authority + (f":{port}" if port else ""):
        raise ValueError("Invalid endpoint authority")
    try:
        local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = host == "localhost"
    if parts.scheme != "https" and not (local and parts.scheme == "http"):
        raise ValueError("HTTPS is required outside loopback")
    return parts, local


def _check_action(value):
    if not isinstance(value, dict) or set(value) != {"action", "ticks"}:
        raise ValueError("Invalid action")
    validate_action(value["action"], value["ticks"])


def _body(job):
    if (not isinstance(job, dict) or set(job) != _FIELDS
            or not isinstance(job["id"], str) or not re.fullmatch(r"[0-9a-fA-F]{32}", job["id"])
            or type(job["step"]) is not int or job["step"] < 1
            or not isinstance(job["model"], str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9/_.:-]{0,127}", job["model"])
            or not isinstance(job["instruction"], str) or not job["instruction"].strip()
            or len(job["instruction"]) > 16384 or not isinstance(job["history"], list)
            or len(job["history"]) > min(job["step"] - 1, 12)
            or not isinstance(job["jpeg"], str) or len(job["jpeg"]) > 4 * 1024 * 1024):
        raise ValueError("Invalid navigation request")
    for move in job["history"]:
        _check_action(move)
    try:
        image = base64.b64decode(job["jpeg"], validate=True)
    except ValueError:
        raise ValueError("Invalid JPEG encoding") from None
    if (not image.startswith(b"\xff\xd8") or not image.endswith(b"\xff\xd9")
            or base64.b64encode(image).decode("ascii") != job["jpeg"]):
        raise ValueError("Invalid JPEG data")
    text = json.dumps({"instruction": job["instruction"], "history": job["history"]},
                      separators=(",", ":"))
    content = [{"type": "text", "text": text},
               {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + job["jpeg"]}}]
    messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": content}]
    return json.dumps({"model": job["model"], "messages": messages}).encode("utf-8")


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def _parse(raw):
    try:
        reply = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
        text = reply["choices"][0]["message"]["content"]
        if not isinstance(text, str) or len(text) > 512:
            raise ValueError
        move = json.loads(text, object_pairs_hook=_unique)
        _check_action(move)
        counts = reply.get("usage")
        if counts is not None and not isinstance(counts, dict):
            raise ValueError
        usage = {}
        for name in ("prompt_tokens", "completion_tokens"):
            number = (counts or {}).get(name)
            if number is not None and (type(number) is not int or number < 0):
                raise ValueError
            usage[name] = number or 0
    except (ValueError, TypeError, KeyError, IndexError, RecursionError):
        raise ValueError("Invalid visual model response") from None
    return move, usage


class ChatClient:
    """Issue one POST per exchange. No redirects, retries, or response logging."""

    def __init__(self, url: str, key: str | None = None, timeout: float = 90.0):
        self._url, local = _endpoint(url)
        if key is None or key == "":
            if not local:
                raise ValueError("A bearer token is required outside loopback")
        elif not isinstance(key, str) or not re.fullmatch(r"[!-~]+", key):
            raise ValueError("Invalid bearer token")
        if type(timeout) not in (int, float) or not 0 < timeout <= 600 or not math.isfinite(timeout):
            raise ValueError("Timeout must be in (0, 600] seconds")
        self._key = key
        self._timeout = timeout

    def exchange(self, request: dict) -> dict:
        payload = _body(request)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._key:
            headers["Authorization"] = "Bearer " + self._key
        connect = HTTPSConnection if self._url.scheme == "https" else HTTPConnection
        start = time.monotonic()
        try:
            with closing(connect(self._url.hostname, self._url.port, timeout=self._timeout)) as conn:
                conn.request("POST", self._url.path, body=payload, headers=headers)
                with conn.getresponse() as response:
                    if not 200 <= response.status < 300:
                        raise RuntimeError(f"Chat Completions HTTP {response.status}")
                    raw = response.read(_RESPONSE_LIMIT + 1)
        except (HTTPException, OSError, ValueError):
            raise RuntimeError("Chat Completions transport failed") from None
        if len(raw) > _RESPONSE_LIMIT:
            raise RuntimeError("Chat Completions response too large")
        move, usage = _parse(raw)
        return dict(id=request["id"], step=request["step"], model=request["model"], mock=False,
                    **move, elapsed_ms=round((time.monotonic()-start)*1000), usage=usage)
