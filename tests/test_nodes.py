from __future__ import annotations

import io
import json
import sys
import urllib.error
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from client import NsfwApiClient, NsfwApiNodeError, encode_multipart_formdata, resolve_api_key  # noqa: E402
from nodes import (  # noqa: E402
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    NSFWAPIGenerateImage,
    NSFWAPIGenerateVideo,
    image_bytes_to_tensor,
    tensor_to_png_bytes,
)


class FakeHttpResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> FakeHttpResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _make_png(width: int = 8, height: int = 6, color: tuple[int, int, int] = (20, 120, 220)) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_node_mappings_and_api_key_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "NSFWAPIGenerateImage" in NODE_CLASS_MAPPINGS
    assert "NSFWAPIGenerateVideo" in NODE_CLASS_MAPPINGS
    assert NODE_DISPLAY_NAME_MAPPINGS["NSFWAPIGenerateImage"] == "NSFW API Generate Image"
    assert NODE_DISPLAY_NAME_MAPPINGS["NSFWAPIGenerateVideo"] == "NSFW API Generate Video"

    monkeypatch.delenv("NSFWAPI_KEY", raising=False)
    with pytest.raises(ValueError, match="NSFWAPI_KEY"):
        resolve_api_key("")

    monkeypatch.setenv("NSFWAPI_KEY", "sk-env-comfy")
    assert resolve_api_key("") == "sk-env-comfy"
    assert resolve_api_key("sk-explicit") == "sk-explicit"


def test_multipart_places_model_and_field_before_file() -> None:
    body, content_type = encode_multipart_formdata(
        fields=[("model", "seedream-5.5"), ("field", "image_urls")],
        file_field="file",
        filename="input_0.png",
        content_type="image/png",
        file_bytes=b"\x89PNGdata",
    )
    assert content_type.startswith("multipart/form-data; boundary=")
    assert body.index(b'name="model"') < body.index(b'name="file"')
    assert body.index(b'name="field"') < body.index(b'name="file"')
    assert b'filename="input_0.png"' in body


def test_tensor_png_roundtrip() -> None:
    arr = np.zeros((1, 4, 6, 3), dtype=np.float32)
    arr[0, :, :, 0] = 1.0
    arr[0, :, :, 1] = 0.5
    pngs = tensor_to_png_bytes(arr)
    assert len(pngs) == 1
    assert pngs[0].startswith(b"\x89PNG")

    restored = image_bytes_to_tensor(pngs)
    restored_np = restored.detach().cpu().numpy() if hasattr(restored, "detach") else restored
    assert restored_np.shape == (1, 4, 6, 3)
    assert restored_np.dtype == np.float32
    assert np.allclose(restored_np[0, 0, 0, 0], 1.0, atol=1 / 255)
    assert np.allclose(restored_np[0, 0, 0, 1], 0.5, atol=1 / 255)


def test_generate_image_node_with_img2img_upload() -> None:
    output_png = _make_png(12, 8, (10, 200, 50))
    seen_requests: list[dict[str, Any]] = []
    polls = 0

    def opener(req: Any, timeout: float = 60.0) -> FakeHttpResponse:
        nonlocal polls
        url = req.full_url
        method = req.get_method()
        headers = {k.lower(): v for k, v in req.header_items()}
        seen_requests.append({"method": method, "url": url, "headers": headers, "data": req.data})

        if method == "POST" and url.endswith("/api/v1/files"):
            assert headers["authorization"] == "Bearer sk-comfy"
            assert req.data.index(b'name="model"') < req.data.index(b'name="file"')
            return FakeHttpResponse(
                json.dumps(
                    {
                        "id": "file_1",
                        "url": "https://cdn.nsfwapi.io/inputs/usr_1/file_1.png",
                    }
                ).encode("utf-8")
            )
        if method == "POST" and url.endswith("/api/v1/tasks"):
            payload = json.loads(req.data.decode("utf-8"))
            assert payload["model"] == "nano-banana-2.1"
            assert payload["input"]["resolution"] == "2K"
            assert payload["input"]["image_urls"] == ["https://cdn.nsfwapi.io/inputs/usr_1/file_1.png"]
            assert payload["input"]["custom_flag"] is True
            return FakeHttpResponse(json.dumps({"id": "task_img_1", "status": "waiting"}).encode("utf-8"))
        if method == "GET" and url.endswith("/api/v1/tasks/task_img_1"):
            polls += 1
            if polls == 1:
                return FakeHttpResponse(json.dumps({"id": "task_img_1", "status": "generating"}).encode("utf-8"))
            return FakeHttpResponse(
                json.dumps(
                    {
                        "id": "task_img_1",
                        "status": "success",
                        "output": {"urls": ["https://cdn.nsfwapi.io/results/img_1.png"]},
                    }
                ).encode("utf-8")
            )
        if method == "GET" and url == "https://cdn.nsfwapi.io/results/img_1.png":
            assert "authorization" not in headers
            return FakeHttpResponse(output_png)
        raise AssertionError(f"Unexpected call: {method} {url}")

    client = NsfwApiClient("sk-comfy", opener=opener)
    node = NSFWAPIGenerateImage()
    input_tensor = np.full((1, 4, 4, 3), 0.25, dtype=np.float32)

    out_tensor, out_url, task_id = node.generate(
        model="nano-banana-2.1",
        prompt="a futuristic skyline",
        aspect_ratio="3:2",
        resolution="2k",
        output_format="png",
        image=input_tensor,
        extra_input_json='{"custom_flag": true}',
        poll_interval_sec=0.01,
        timeout_sec=10.0,
        _client=client,
    )

    out_np = out_tensor.detach().cpu().numpy() if hasattr(out_tensor, "detach") else out_tensor
    assert out_np.shape == (1, 8, 12, 3)
    assert out_url == "https://cdn.nsfwapi.io/results/img_1.png"
    assert task_id == "task_img_1"


def test_generate_video_node_with_first_frame_and_download(tmp_path: Path) -> None:
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"

    def opener(req: Any, timeout: float = 60.0) -> FakeHttpResponse:
        url = req.full_url
        method = req.get_method()
        if method == "POST" and url.endswith("/api/v1/files"):
            return FakeHttpResponse(
                json.dumps({"id": "file_v1", "url": "https://cdn.nsfwapi.io/inputs/usr_1/first.png"}).encode("utf-8")
            )
        if method == "POST" and url.endswith("/api/v1/tasks"):
            payload = json.loads(req.data.decode("utf-8"))
            assert payload["model"] == "seedance-2.0"
            assert payload["input"]["image_urls"] == ["https://cdn.nsfwapi.io/inputs/usr_1/first.png"]
            assert payload["input"]["duration"] == 5
            assert payload["input"]["seed"] == 42
            return FakeHttpResponse(json.dumps({"id": "task_vid_1", "status": "waiting"}).encode("utf-8"))
        if method == "GET" and url.endswith("/api/v1/tasks/task_vid_1"):
            return FakeHttpResponse(
                json.dumps(
                    {
                        "id": "task_vid_1",
                        "status": "success",
                        "output": {"urls": ["https://cdn.nsfwapi.io/results/clip.mp4"]},
                    }
                ).encode("utf-8")
            )
        if method == "GET" and url == "https://cdn.nsfwapi.io/results/clip.mp4":
            return FakeHttpResponse(fake_mp4)
        raise AssertionError(f"Unexpected call: {method} {url}")

    client = NsfwApiClient("sk-comfy", opener=opener)
    node = NSFWAPIGenerateVideo()
    first_frame = np.full((1, 4, 4, 3), 0.5, dtype=np.float32)

    video_path, video_url, task_id = node.generate(
        model="seedance-2.0",
        prompt="slow pan across a misty harbor",
        duration=5,
        resolution="720p",
        aspect_ratio="16:9",
        generate_audio=True,
        first_frame=first_frame,
        seed=42,
        output_dir=str(tmp_path),
        poll_interval_sec=0.01,
        timeout_sec=10.0,
        _client=client,
    )

    saved = Path(video_path)
    assert saved.exists()
    assert saved.suffix == ".mp4"
    assert saved.read_bytes() == fake_mp4
    assert video_url == "https://cdn.nsfwapi.io/results/clip.mp4"
    assert task_id == "task_vid_1"


def test_video_last_frame_requires_first_frame_and_failed_task_raises() -> None:
    node = NSFWAPIGenerateVideo()
    dummy_frame = np.zeros((1, 4, 4, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="last_frame requires first_frame"):
        node.generate(model="seedance-2.0", prompt="test", last_frame=dummy_frame)

    def fail_opener(req: Any, timeout: float = 60.0) -> FakeHttpResponse:
        if req.get_method() == "POST":
            return FakeHttpResponse(json.dumps({"id": "task_fail_1", "status": "waiting"}).encode("utf-8"))
        return FakeHttpResponse(
            json.dumps(
                {
                    "id": "task_fail_1",
                    "status": "fail",
                    "error": {"code": "upstream_rejected", "message": "Image too small"},
                    "refunded": True,
                }
            ).encode("utf-8")
        )

    client = NsfwApiClient("sk-comfy", opener=fail_opener)
    img_node = NSFWAPIGenerateImage()
    with pytest.raises(NsfwApiNodeError, match="full refund issued"):
        img_node.generate(model="seedream-5.5", prompt="test", poll_interval_sec=0.01, _client=client)


def test_http_error_parsing() -> None:
    def err_opener(req: Any, timeout: float = 60.0) -> FakeHttpResponse:
        body = json.dumps(
            {
                "error": {
                    "code": "insufficient_balance",
                    "message": "Balance is too low.",
                }
            }
        ).encode("utf-8")
        raise urllib.error.HTTPError(req.full_url, 402, "Payment Required", {}, io.BytesIO(body))

    client = NsfwApiClient("sk-comfy", opener=err_opener)
    with pytest.raises(NsfwApiNodeError) as exc_info:
        client.create_task("seedream-5.5", {"prompt": "test"})
    assert exc_info.value.status == 402
    assert exc_info.value.code == "insufficient_balance"
