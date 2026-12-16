from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Callable, Optional

DEFAULT_BASE_URL = "https://nsfwapi.io/api/v1"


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


def resolve_api_key(api_key: str = "") -> str:
    """Resolve API key from explicit parameter or `NSFWAPI_KEY` environment variable."""
    key = (api_key or "").strip() or os.environ.get("NSFWAPI_KEY", "").strip()
    if not key:
        raise ValueError(
            "NSFW API key is not configured. Set the NSFWAPI_KEY environment variable "
            "(recommended) or enter a key in the node's api_key field."
        )
    return key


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


class NsfwApiClient:
    """Lightweight stdlib HTTP client for NSFW API `/api/v1` endpoints."""

    def __init__(
        self,
        api_key: str = "",
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        opener: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._api_key = resolve_api_key(api_key)
        self._base_url = (base_url or DEFAULT_BASE_URL).strip().rstrip("/")
        self._timeout = timeout
        self._opener = opener or urllib.request.urlopen

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        body: Optional[bytes] = None,
        content_type: Optional[str] = None,
        extra_headers: Optional[dict[str, str]] = None,
    ) -> dict[str, Any]:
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
            with self._opener(req, timeout=self._timeout) as resp:
                raw = resp.read()
                if not raw:
                    return {}
                return json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            raise _parse_error_payload(exc.code, raw) from exc
        except urllib.error.URLError as exc:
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
    ) -> dict[str, Any]:
        """Upload raw image bytes to `POST /api/v1/files` as multipart/form-data."""
        fields: list[tuple[str, str]] = []
        if model and field:
            fields.append(("model", model))
            fields.append(("field", field))
        body, header_ct = encode_multipart_formdata(
            fields=fields,
            file_field="file",
            filename=filename,
            content_type=content_type,
            file_bytes=data,
        )
        return self._request_json("POST", "/files", body=body, content_type=header_ct)

    def create_task(
        self,
        model: str,
        input_payload: dict[str, Any],
        *,
        idempotency_key: Optional[str] = None,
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
        )

    def get_task(self, task_id: str) -> dict[str, Any]:
        """Fetch a task from `GET /api/v1/tasks/{id}`."""
        return self._request_json("GET", f"/tasks/{urllib.parse.quote(task_id, safe='')}")

    def wait_task(
        self,
        task_id: str,
        *,
        poll_interval: float = 2.0,
        timeout: float = 300.0,
    ) -> dict[str, Any]:
        """Poll a task until it reaches `success` or `fail`."""
        deadline = time.monotonic() + timeout
        while True:
            task = self.get_task(task_id)
            status = task.get("status")
            if status in ("success", "fail"):
                return task
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise NsfwApiNodeError(
                    f"Task {task_id} timed out after {timeout:.0f}s (last status: {status}).",
                    status=0,
                    code="timeout",
                )
            time.sleep(min(max(poll_interval, 0.1), remaining))

    def download_bytes(self, url: str, *, timeout: float = 120.0) -> bytes:
        """Download a generated result asset without sending API credentials."""
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "comfyui-nsfwapi/0.1.0"},
            method="GET",
        )
        try:
            with self._opener(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            raise NsfwApiNodeError(
                f"Failed to download generated asset (HTTP {exc.code}).",
                status=exc.code,
                code="download_failed",
            ) from exc
        except urllib.error.URLError as exc:
            raise NsfwApiNodeError(
                f"Network error downloading generated asset: {exc.reason}",
                status=0,
                code="download_failed",
            ) from exc
