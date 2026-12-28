"""Client for a local, OpenAI-compatible LLM server. Refuses to talk to anything off-box."""
from __future__ import annotations

import ipaddress
import json
import os
import socket
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"  # Ollama's OpenAI-compatible endpoint
DEFAULT_MODEL = "gemma4:31b-it-qat"


class RemoteEndpointError(RuntimeError):
    pass


class LLMUnavailable(RuntimeError):
    pass


def assert_loopback(base_url: str) -> None:
    """Sample values are sent to the model, so the endpoint must be this machine."""
    host = urlparse(base_url).hostname
    if not host:
        raise RemoteEndpointError(f"cannot parse LLM endpoint: {base_url!r}")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise RemoteEndpointError(f"cannot resolve LLM host {host!r}: {exc}") from exc
    for info in infos:
        addr = ipaddress.ip_address(info[4][0].split("%")[0])
        if not addr.is_loopback:
            raise RemoteEndpointError(
                f"LLM endpoint {base_url} resolves to {addr}, which is not this machine. "
                "fauxtocopy sends raw sample values to the model, so it only talks to loopback "
                "addresses. Pass --allow-remote only for a server you control and trust.")


class LocalLLM:
    def __init__(self, base_url: str | None = None, model: str | None = None,
                 allow_remote: bool = False, log_path: Path | None = None, timeout: float = 900,
                 think: bool = False):
        self.base_url = (base_url or os.environ.get("FAUXTOCOPY_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or os.environ.get("FAUXTOCOPY_MODEL") or DEFAULT_MODEL
        if not allow_remote:
            assert_loopback(self.base_url)
        self.log_path = log_path
        # Hidden reasoning makes each call several times slower; off unless asked for.
        self.reasoning_effort: str | None = None if think else "none"
        # trust_env=False: never route prompts through an HTTP(S)_PROXY from the environment
        self._http = httpx.Client(timeout=timeout, trust_env=False)

    def available_models(self) -> list[str]:
        try:
            r = self._http.get(f"{self.base_url}/models", timeout=5)
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMUnavailable(f"no LLM server at {self.base_url} ({exc.__class__.__name__})") from exc
        return [m["id"] for m in r.json().get("data", [])]

    def check(self) -> None:
        models = self.available_models()
        if self.model not in models:
            raise LLMUnavailable(
                f"model {self.model!r} is not loaded at {self.base_url} (available: {models or 'none'})")

    def ask_json(self, system: str, user: str, schema: dict, name: str = "answer") -> dict:
        """One chat turn whose reply is constrained to `schema`."""
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": name, "schema": schema, "strict": True}},
        }
        started = time.time()
        try:
            r = self._post(body)
            if r.status_code == 400 and self.reasoning_effort:
                self.reasoning_effort = None  # this server does not know the parameter
                r = self._post(body)
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMUnavailable(f"LLM request failed: {exc}") from exc
        content = r.json()["choices"][0]["message"]["content"]
        self._log({"t": started, "seconds": round(time.time() - started, 2), "model": self.model,
                   "system": system, "user": user, "reply": content})
        return json.loads(content)

    def _post(self, body: dict) -> httpx.Response:
        if self.reasoning_effort:
            body = {**body, "reasoning_effort": self.reasoning_effort}
        return self._http.post(f"{self.base_url}/chat/completions", json=body)

    def _log(self, record: dict) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.log_path.exists()
        with self.log_path.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
        if new:
            self.log_path.chmod(0o600)  # the log holds raw sample values
