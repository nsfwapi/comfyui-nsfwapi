from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

DEFAULT_BASE_URL = "https://nsfwapi.io/api/v1"
DEFAULT_KEY_FILE = Path.home() / ".config" / "nsfwapi" / "api_key"


class NsfwApiNodeError(RuntimeError):
    """Error raised when an NSFW API request or generation task fails."""

    def __init__(
        self,
        message: str,
        *,
        status: int = 0,
        code: str = "unknown_error",
        details: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details


def resolve_api_key(*, key_file: Optional[Path] = None) -> str:
    """Resolve API key from `NSFWAPI_KEY` env var or local `~/.config/nsfwapi/api_key` file.

    API keys are intentionally never accepted as ComfyUI node widget inputs so they
    cannot leak into exported workflow JSON or PNG metadata.
    """
    env_key = os.environ.get("NSFWAPI_KEY", "").strip()
    if env_key:
        return env_key

    path = key_file if key_file is not None else DEFAULT_KEY_FILE
    try:
        if path.is_file():
            file_key = path.read_text(encoding="utf-8").strip().splitlines()[0].strip()
            if file_key:
                return file_key
    except (OSError, IndexError):
        pass

    raise ValueError(
        "NSFW API key is not configured. Set the NSFWAPI_KEY environment variable "
        "or place your key in ~/.config/nsfwapi/api_key (chmod 600)."
    )


def resolve_base_url() -> str:
    """Resolve API base URL from `NSFWAPI_BASE_URL` env var, defaulting to `https://nsfwapi.io/api/v1`.

    Base URL is intentionally never accepted as a ComfyUI node widget input so shared
    workflows cannot redirect credentials to an untrusted host.
    """
    env_url = os.environ.get("NSFWAPI_BASE_URL", "").strip()
    return (env_url or DEFAULT_BASE_URL).rstrip("/")


def encode_multipart_formdata(
    *,
    fields: list[tuple[str, str]],
    file_field: str,
    filename: str,
    content_type: str,
    file_bytes: bytes,
) -> tuple[bytes, str]:
    """Encode a multipart/form-data payload with text fields placed before the file part."""
    boundary = f"----nsfwapi-{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    safe_filename = filename.replace('"', "_").replace("\r", "").replace("\n", "")

    for name, value in fields:
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("utf-8")
        )

    chunks.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{file_field}"; filename="{safe_filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode("utf-8")
    )
    chunks.append(file_bytes)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))

    body = b"".join(chunks)
    return body, f"multipart/form-data; boundary={boundary}"


def _parse_error_payload(status: int, raw: bytes) -> NsfwApiNodeError:
    code = f"http_{status}"
    message = f"NSFW API request failed with HTTP {status}."
    details: Optional[list[dict[str, Any]]] = None

    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        parsed = None

    if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
        err = parsed["error"]
        if isinstance(err.get("code"), str):
            code = err["code"]
        if isinstance(err.get("message"), str):
            message = err["message"]
        if isinstance(err.get("details"), list):
            details = [d for d in err["details"] if isinstance(d, dict)]
    elif raw:
        message = raw.decode("utf-8", errors="replace")[:500]

    if details:
        detail_text = "; ".join(
            f"{d.get('field', 'input')}: {d.get('message', '')}" for d in details
        )
        message = f"{message} ({detail_text})"

    return NsfwApiNodeError(message, status=status, code=code, details=details)


def _set_response_socket_timeout(resp: Any, remaining: float) -> None:
    """Best-effort tighten the underlying socket timeout before each streamed read."""
    if remaining <= 0:
        return
    fp = getattr(resp, "fp", None)
    candidates = [
        getattr(getattr(fp, "raw", None), "_sock", None),
        getattr(getattr(getattr(fp, "fp", None), "raw", None), "_sock", None),
        getattr(getattr(resp, "raw", None), "_sock", None),
        getattr(resp, "_sock", None),
    ]
    for sock in candidates:
        if sock is not None and hasattr(sock, "settimeout"):
            try:
                sock.settimeout(remaining)
            except OSError:
                pass
            return


def _read_stream_with_deadline(
    resp: Any,
    *,
    eff_deadline: Optional[float],
    check_cancelled: Optional[Callable[[], None]] = None,
    timeout_message: str = "NSFW API request timed out.",
    chunk_size: int = 65536,
) -> bytes:
    """Read an HTTP response stream incrementally (`read1` when available) with deadline enforcement."""
    read_fn = getattr(resp, "read1", None)
    if not callable(read_fn):
        read_fn = resp.read

    chunks: list[bytes] = []
    while True:
        if check_cancelled is not None:
            check_cancelled()
        if eff_deadline is not None:
            left = eff_deadline - time.monotonic()
            if left <= 0:
                raise NsfwApiNodeError(timeout_message, status=0, code="timeout")
            _set_response_socket_timeout(resp, left)
        try:
            chunk = read_fn(chunk_size)
        except TypeError:
            # Compatibility fallback for simple test mocks with zero-arg read()
            chunk = resp.read()
            if eff_deadline is not None and (eff_deadline - time.monotonic()) <= 0:
                raise NsfwApiNodeError(timeout_message, status=0, code="timeout")
            if chunk:
                chunks.append(chunk)
            break
        if eff_deadline is not None and (eff_deadline - time.monotonic()) <= 0:
            raise NsfwApiNodeError(timeout_message, status=0, code="timeout")
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


class NsfwApiClient:
    """Lightweight stdlib HTTP client for NSFW API `/api/v1` endpoints."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        base_url: Optional[str] = None,
        timeout: float = 60.0,
        key_file: Optional[Path] = None,
        opener: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._api_key = (api_key.strip() if api_key else resolve_api_key(key_file=key_file))
        self._base_url = (base_url.strip().rstrip("/") if base_url else resolve_base_url())
        self._timeout = timeout
        self._opener = opener or urllib.request.urlopen

    def _effective_timeout_and_deadline(
        self, timeout: Optional[float], deadline: Optional[float]
    ) -> tuple[float, Optional[float]]:
        base = self._timeout if timeout is None else timeout
        own_deadline = (time.monotonic() + base) if base > 0 else None
        if deadline is not None and own_deadline is not None:
            eff_deadline: Optional[float] = min(deadline, own_deadline)
        else:
            eff_deadline = deadline if deadline is not None else own_deadline

        if eff_deadline is not None:
            remaining = eff_deadline - time.monotonic()
            if remaining <= 0:
                raise NsfwApiNodeError("NSFW API request timed out.", status=0, code="timeout")
            return remaining, eff_deadline
        return base, None

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        body: Optional[bytes] = None,
        content_type: Optional[str] = None,
        extra_headers: Optional[dict[str, str]] = None,
        timeout: Optional[float] = None,
        deadline: Optional[float] = None,
        check_cancelled: Optional[Callable[[], None]] = None,
    ) -> dict[str, Any]:
        eff_timeout, eff_deadline = self._effective_timeout_and_deadline(timeout, deadline)
        url = f"{self._base_url}{path}"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
            "User-Agent": "comfyui-nsfwapi/0.1.0",
        }
        if content_type:
            headers["Content-Type"] = content_type
        if extra_headers:
            headers.update(extra_headers)

        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with self._opener(req, timeout=eff_timeout) as resp:
                raw = _read_stream_with_deadline(
                    resp,
                    eff_deadline=eff_deadline,
                    check_cancelled=check_cancelled,
                    timeout_message="NSFW API request timed out.",
                )
                if not raw:
                    return {}
                return json.loads(raw.decode("utf-8"))
        except NsfwApiNodeError:
            raise
        except urllib.error.HTTPError as exc:
            try:
                raw = _read_stream_with_deadline(
                    exc,
                    eff_deadline=eff_deadline,
                    check_cancelled=check_cancelled,
                    timeout_message="NSFW API request timed out.",
                )
            except (TimeoutError, socket.timeout) as timeout_exc:
                raise NsfwApiNodeError("NSFW API request timed out.", status=0, code="timeout") from timeout_exc
            raise _parse_error_payload(exc.code, raw) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise NsfwApiNodeError("NSFW API request timed out.", status=0, code="timeout") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise NsfwApiNodeError("NSFW API request timed out.", status=0, code="timeout") from exc
            raise NsfwApiNodeError(
                f"Network error contacting NSFW API: {exc.reason}",
                status=0,
                code="network_error",
            ) from exc

    def upload_bytes(
        self,
        data: bytes,
        *,
        filename: str = "input.png",
        content_type: str = "image/png",
        model: Optional[str] = None,
        field: Optional[str] = None,
        deadline: Optional[float] = None,
    ) -> dict[str, Any]:
        """Upload raw image bytes to `POST /api/v1/files` as multipart/form-data."""
        has_model = bool(model and model.strip())
        has_field = bool(field and field.strip())
        if has_model != has_field:
            raise ValueError("`model` and `field` must be provided together (or both omitted).")

        fields: list[tuple[str, str]] = []
        if has_model and has_field:
            fields.append(("model", model.strip()))  # type: ignore[union-attr]
            fields.append(("field", field.strip()))  # type: ignore[union-attr]
        body, header_ct = encode_multipart_formdata(
            fields=fields,
            file_field="file",
            filename=filename,
            content_type=content_type,
            file_bytes=data,
        )
        return self._request_json("POST", "/files", body=body, content_type=header_ct, deadline=deadline)

    def create_task(
        self,
        model: str,
        input_payload: dict[str, Any],
        *,
        idempotency_key: Optional[str] = None,
        deadline: Optional[float] = None,
    ) -> dict[str, Any]:
        """Submit a task to `POST /api/v1/tasks`."""
        payload = json.dumps({"model": model, "input": input_payload}).encode("utf-8")
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        return self._request_json(
            "POST",
            "/tasks",
            body=payload,
            content_type="application/json",
            extra_headers=headers,
            deadline=deadline,
        )

    def get_task(
        self,
        task_id: str,
        *,
        deadline: Optional[float] = None,
        check_cancelled: Optional[Callable[[], None]] = None,
    ) -> dict[str, Any]:
        """Fetch a task from `GET /api/v1/tasks/{id}`."""
        return self._request_json(
            "GET",
            f"/tasks/{urllib.parse.quote(task_id, safe='')}",
            deadline=deadline,
            check_cancelled=check_cancelled,
        )

    def wait_task(
        self,
        task_id: str,
        *,
        poll_interval: float = 2.0,
        timeout: float = 300.0,
        deadline: Optional[float] = None,
        check_cancelled: Optional[Callable[[], None]] = None,
    ) -> dict[str, Any]:
        """Poll a task until it reaches `success` or `fail`, enforcing a strict total deadline."""
        eff_deadline = deadline if deadline is not None else (time.monotonic() + timeout)
        while True:
            if check_cancelled is not None:
                check_cancelled()
            remaining = eff_deadline - time.monotonic()
            if remaining <= 0:
                raise NsfwApiNodeError(
                    f"Task {task_id} timed out after {timeout:.2f}s.",
                    status=0,
                    code="timeout",
                )

            task = self.get_task(task_id, deadline=eff_deadline, check_cancelled=check_cancelled)
            status = task.get("status")
            if status in ("success", "fail"):
                return task

            remaining = eff_deadline - time.monotonic()
            if remaining <= 0:
                raise NsfwApiNodeError(
                    f"Task {task_id} timed out after {timeout:.2f}s (last status: {status}).",
                    status=0,
                    code="timeout",
                )

            sleep_until = min(time.monotonic() + max(poll_interval, 0.01), eff_deadline)
            while True:
                if check_cancelled is not None:
                    check_cancelled()
                left = sleep_until - time.monotonic()
                if left <= 0:
                    break
                time.sleep(min(0.2, left))

    def download_bytes(
        self,
        url: str,
        *,
        timeout: float = 120.0,
        deadline: Optional[float] = None,
        check_cancelled: Optional[Callable[[], None]] = None,
    ) -> bytes:
        """Download a generated result asset in chunks without sending API credentials."""
        eff_timeout, eff_deadline = self._effective_timeout_and_deadline(timeout, deadline)
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "comfyui-nsfwapi/0.1.0"},
            method="GET",
        )
        try:
            with self._opener(req, timeout=eff_timeout) as resp:
                return _read_stream_with_deadline(
                    resp,
                    eff_deadline=eff_deadline,
                    check_cancelled=check_cancelled,
                    timeout_message="Timed out downloading generated asset.",
                )
        except NsfwApiNodeError:
            raise
        except urllib.error.HTTPError as exc:
            raise NsfwApiNodeError(
                f"Failed to download generated asset (HTTP {exc.code}).",
                status=exc.code,
                code="download_failed",
            ) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise NsfwApiNodeError("Timed out downloading generated asset.", status=0, code="timeout") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise NsfwApiNodeError("Timed out downloading generated asset.", status=0, code="timeout") from exc
            raise NsfwApiNodeError(
                f"Network error downloading generated asset: {exc.reason}",
                status=0,
                code="download_failed",
            ) from exc
