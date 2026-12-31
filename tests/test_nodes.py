from __future__ import annotations

import io
import json
import sys
import time
import types
import urllib.error
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from client import (  # noqa: E402
    DEFAULT_BASE_URL,
    NsfwApiClient,
    NsfwApiNodeError,
    encode_multipart_formdata,
    resolve_api_key,
    resolve_base_url,
)
from nodes import (  # noqa: E402
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    NSFWAPIGenerateImage,
    NSFWAPIGenerateVideo,
    _validate_and_build_video_input,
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


def test_security_no_api_key_or_base_url_widget_inputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert "NSFWAPIGenerateImage" in NODE_CLASS_MAPPINGS
    assert "NSFWAPIGenerateVideo" in NODE_CLASS_MAPPINGS
    assert NODE_DISPLAY_NAME_MAPPINGS["NSFWAPIGenerateImage"] == "NSFW API Generate Image"
    assert NODE_DISPLAY_NAME_MAPPINGS["NSFWAPIGenerateVideo"] == "NSFW API Generate Video"

    for cls in (NSFWAPIGenerateImage, NSFWAPIGenerateVideo):
        spec = cls.INPUT_TYPES()
        all_inputs = set(spec.get("required", {}).keys()) | set(spec.get("optional", {}).keys())
        assert "api_key" not in all_inputs
        assert "base_url" not in all_inputs

    missing_file = tmp_path / "does-not-exist"
    monkeypatch.delenv("NSFWAPI_KEY", raising=False)
    with pytest.raises(ValueError, match="NSFWAPI_KEY"):
        resolve_api_key(key_file=missing_file)

    key_file = tmp_path / "api_key"
    key_file.write_text("sk-from-local-file\n", encoding="utf-8")
    assert resolve_api_key(key_file=key_file) == "sk-from-local-file"

    monkeypatch.setenv("NSFWAPI_KEY", "sk-env-comfy")
    assert resolve_api_key(key_file=key_file) == "sk-env-comfy"

    monkeypatch.delenv("NSFWAPI_BASE_URL", raising=False)
    assert resolve_base_url() == DEFAULT_BASE_URL
    monkeypatch.setenv("NSFWAPI_BASE_URL", "https://custom.example/api/v1///")
    assert resolve_base_url() == "https://custom.example/api/v1"


def test_multipart_ordering_and_model_field_pair_validation() -> None:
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

    client = NsfwApiClient("sk-comfy", opener=lambda *_a, **_k: FakeHttpResponse(b"{}"))
    with pytest.raises(ValueError, match="together"):
        client.upload_bytes(b"abc", model="seedream-5.5")
    with pytest.raises(ValueError, match="together"):
        client.upload_bytes(b"abc", field="image_urls")


def test_tensor_png_roundtrip_and_alpha_stripping() -> None:
    arr = np.zeros((1, 4, 6, 4), dtype=np.float32)
    arr[0, :, :, 0] = 1.0
    arr[0, :, :, 1] = 0.5
    arr[0, :, :, 3] = 0.8

    rgba_png = tensor_to_png_bytes(arr, strip_alpha=False)[0]
    with Image.open(io.BytesIO(rgba_png)) as im:
        assert im.mode == "RGBA"

    rgb_png = tensor_to_png_bytes(arr, strip_alpha=True)[0]
    with Image.open(io.BytesIO(rgb_png)) as im:
        assert im.mode == "RGB"

    restored = image_bytes_to_tensor([rgb_png])
    restored_np = restored.detach().cpu().numpy() if hasattr(restored, "detach") else restored
    assert restored_np.shape == (1, 4, 6, 3)
    assert restored_np.dtype == np.float32
    assert np.allclose(restored_np[0, 0, 0, 0], 1.0, atol=1 / 255)


def test_model_schema_validation_prevents_422_combinations() -> None:
    called = False

    def fail_if_called(*_a: Any, **_k: Any) -> FakeHttpResponse:
        nonlocal called
        called = True
        raise AssertionError("HTTP call must not happen when validation fails")

    guard_client = NsfwApiClient("sk-comfy", opener=fail_if_called)

    img_node = NSFWAPIGenerateImage()
    with pytest.raises(ValueError, match="aspect_ratio"):
        img_node.generate(model="seedream-5.5", prompt="test", aspect_ratio="auto", _client=guard_client)
    with pytest.raises(ValueError, match="output_format"):
        img_node.generate(model="seedream-5.5", prompt="test", output_format="webp", _client=guard_client)
    # Must also catch invalid overrides passed via extra_input_json (assembled first, validated last)
    with pytest.raises(ValueError, match="output_format"):
        img_node.generate(
            model="seedream-5.5",
            prompt="test",
            extra_input_json='{"output_format": "webp"}',
            _client=guard_client,
        )
    with pytest.raises(ValueError, match="resolution"):
        img_node.generate(model="seedream-5.0-pro", prompt="test", resolution="4k", _client=guard_client)
    with pytest.raises(ValueError, match="resolution"):
        img_node.generate(model="nano-banana-2.1", prompt="test", resolution="1.5k", _client=guard_client)
    with pytest.raises(ValueError, match="Transparent"):
        img_node.generate(
            model="seedream-5.5",
            prompt="sticker",
            output_format="jpg",
            extra_input_json='{"background": "transparent"}',
            _client=guard_client,
        )

    vid_node = NSFWAPIGenerateVideo()
    dummy_frame = np.zeros((1, 4, 4, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="last_frame requires first_frame"):
        vid_node.generate(model="seedance-2.0", prompt="test", last_frame=dummy_frame, _client=guard_client)
    with pytest.raises(ValueError, match="resolution"):
        vid_node.generate(model="seedance-2.0-fast", prompt="test", resolution="1080p", _client=guard_client)
    with pytest.raises(ValueError, match="resolution"):
        vid_node.generate(model="seedance-2.0-fast", prompt="test", resolution="4k", _client=guard_client)
    # Must also catch invalid overrides passed via extra_input_json
    with pytest.raises(ValueError, match="resolution"):
        vid_node.generate(
            model="seedance-2.0-fast",
            prompt="test",
            extra_input_json='{"resolution": "4k"}',
            _client=guard_client,
        )
    with pytest.raises(ValueError, match="resolution"):
        vid_node.generate(model="wan-3.0", prompt="test", resolution="4k", _client=guard_client)
    with pytest.raises(ValueError, match="duration"):
        vid_node.generate(model="seedance-2.0", prompt="test", duration=20, _client=guard_client)
    with pytest.raises(ValueError, match="duration"):
        vid_node.generate(model="seedance-2.0", prompt="test", duration=2, _client=guard_client)
    with pytest.raises(ValueError, match="reference_images"):
        vid_node.generate(
            model="seedance-2.0",
            prompt="test",
            first_frame=dummy_frame,
            extra_input_json='{"reference_images": ["https://example.com/ref.png"]}',
            _client=guard_client,
        )
    # Seedance 2.5 draft_task_id forbids duration, prompt, etc.
    with pytest.raises(ValueError, match="duration"):
        vid_node.generate(
            model="seedance-2.5",
            prompt="",
            resolution="1080p",
            extra_input_json='{"draft_task_id": "task_draft123", "duration": 5}',
            _client=guard_client,
        )
    with pytest.raises(ValueError, match="prompt"):
        vid_node.generate(
            model="seedance-2.5",
            prompt="",
            resolution="1080p",
            extra_input_json='{"draft_task_id": "task_draft123", "prompt": "not allowed"}',
            _client=guard_client,
        )
    assert called is False


@pytest.mark.parametrize(
    "model,expected_resolution",
    [("seedream-5.5", "2k"), ("nano-banana-2.1", "2K")],  # Include legacy widget casing.
)
def test_generate_image_node_with_img2img_upload(model: str, expected_resolution: str) -> None:
    output_png = _make_png(12, 8, (10, 200, 50))
    polls = 0

    def opener(req: Any, timeout: float = 60.0) -> FakeHttpResponse:
        nonlocal polls
        url = req.full_url
        method = req.get_method()
        headers = {k.lower(): v for k, v in req.header_items()}

        if method == "POST" and url.endswith("/api/v1/files"):
            assert headers["authorization"] == "Bearer sk-comfy"
            assert req.data.index(b'name="model"') < req.data.index(b'name="file"')
            return FakeHttpResponse(
                json.dumps({"id": "file_1", "url": "https://cdn.nsfwapi.io/inputs/usr_1/file_1.png"}).encode("utf-8")
            )
        if method == "POST" and url.endswith("/api/v1/tasks"):
            payload = json.loads(req.data.decode("utf-8"))
            assert payload["model"] == model
            assert payload["input"]["resolution"] == expected_resolution
            assert payload["input"]["image_urls"] == ["https://cdn.nsfwapi.io/inputs/usr_1/file_1.png"]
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
        model=model,
        prompt="a futuristic skyline",
        aspect_ratio="3:2",
        resolution="2k",
        output_format="png",
        image=input_tensor,
        poll_interval_sec=0.01,
        timeout_sec=10.0,
        _client=client,
    )

    out_np = out_tensor.detach().cpu().numpy() if hasattr(out_tensor, "detach") else out_tensor
    assert out_np.shape == (1, 8, 12, 3)
    assert out_url == "https://cdn.nsfwapi.io/results/img_1.png"
    assert task_id == "task_img_1"


@pytest.mark.parametrize("model", ["wan-3.0", "wan-3.0-prime"])
def test_generate_video_node_wan_strips_alpha_and_downloads(tmp_path: Path, model: str) -> None:
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"

    def opener(req: Any, timeout: float = 60.0) -> FakeHttpResponse:
        url = req.full_url
        method = req.get_method()
        if method == "POST" and url.endswith("/api/v1/files"):
            # Extract uploaded PNG bytes and confirm alpha was stripped for Wan
            start = req.data.index(b"\x89PNG")
            end = req.data.index(b"\r\n------nsfwapi-", start)
            with Image.open(io.BytesIO(req.data[start:end])) as uploaded_img:
                assert uploaded_img.mode == "RGB"
            field = "last_image" if b'filename="last_frame.png"' in req.data else "image_urls"
            assert f'name="field"\r\n\r\n{field}'.encode() in req.data
            url = f"https://cdn.nsfwapi.io/inputs/usr_1/{field}.png"
            return FakeHttpResponse(json.dumps({"id": f"file_{field}", "url": url}).encode(), status=201)
        if method == "POST" and url.endswith("/api/v1/tasks"):
            payload = json.loads(req.data.decode("utf-8"))
            assert payload["model"] == model
            assert payload["input"]["duration"] == 3
            assert payload["input"]["image_urls"] == ["https://cdn.nsfwapi.io/inputs/usr_1/image_urls.png"]
            assert payload["input"]["last_image"] == "https://cdn.nsfwapi.io/inputs/usr_1/last_image.png"
            assert "return_last_frame" not in payload["input"]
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
    rgba_frame = np.full((1, 240, 240, 4), 0.5, dtype=np.float32)

    video_path, video_url, task_id = node.generate(
        model=model,
        prompt="slow pan across a misty harbor",
        duration=3,
        resolution="1080p",
        aspect_ratio="adaptive",
        generate_audio=True,
        first_frame=rgba_frame,
        last_frame=rgba_frame,
        output_dir=str(tmp_path),
        poll_interval_sec=0.01,
        timeout_sec=10.0,
        _client=client,
    )

    saved = Path(video_path)
    assert saved.exists()
    assert saved.read_bytes() == fake_mp4
    assert video_url == "https://cdn.nsfwapi.io/results/clip.mp4"
    assert task_id == "task_vid_1"


def test_wait_task_total_deadline_and_comfy_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_timeouts: list[float] = []

    def slow_opener(req: Any, timeout: float = 60.0) -> FakeHttpResponse:
        seen_timeouts.append(timeout)
        time.sleep(0.04)
        return FakeHttpResponse(json.dumps({"id": "task_slow", "status": "generating"}).encode("utf-8"))

    client = NsfwApiClient("sk-comfy", opener=slow_opener)
    with pytest.raises(NsfwApiNodeError) as exc_info:
        client.wait_task("task_slow", poll_interval=0.05, timeout=0.025)
    assert exc_info.value.code == "timeout"
    assert seen_timeouts and seen_timeouts[0] <= 0.03

    # Simulate ComfyUI interrupt during polling
    class FakeInterruptedError(RuntimeError):
        pass

    calls = 0

    def fake_throw() -> None:
        nonlocal calls
        calls += 1
        if calls >= 3:
            raise FakeInterruptedError("ComfyUI processing interrupted")

    fake_comfy = types.ModuleType("comfy")
    fake_mm = types.ModuleType("comfy.model_management")
    fake_mm.throw_exception_if_processing_interrupted = fake_throw  # type: ignore[attr-defined]
    fake_comfy.model_management = fake_mm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", fake_mm)

    def poll_opener(req: Any, timeout: float = 60.0) -> FakeHttpResponse:
        if req.get_method() == "POST":
            return FakeHttpResponse(json.dumps({"id": "task_cancel", "status": "waiting"}).encode("utf-8"))
        return FakeHttpResponse(json.dumps({"id": "task_cancel", "status": "generating"}).encode("utf-8"))

    cancel_client = NsfwApiClient("sk-comfy", opener=poll_opener)
    node = NSFWAPIGenerateImage()
    with pytest.raises(FakeInterruptedError, match="interrupted"):
        node.generate(model="seedream-5.5", prompt="test", poll_interval_sec=0.02, timeout_sec=10.0, _client=cancel_client)


def test_http_error_parsing_and_failed_task() -> None:
    def err_opener(req: Any, timeout: float = 60.0) -> FakeHttpResponse:
        body = json.dumps(
            {"error": {"code": "insufficient_balance", "message": "Balance is too low."}}
        ).encode("utf-8")
        raise urllib.error.HTTPError(req.full_url, 402, "Payment Required", {}, io.BytesIO(body))

    client = NsfwApiClient("sk-comfy", opener=err_opener)
    with pytest.raises(NsfwApiNodeError) as exc_info:
        client.create_task("seedream-5.5", {"prompt": "test"})
    assert exc_info.value.status == 402
    assert exc_info.value.code == "insufficient_balance"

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

    fail_client = NsfwApiClient("sk-comfy", opener=fail_opener)
    node = NSFWAPIGenerateImage()
    with pytest.raises(NsfwApiNodeError, match="full refund issued"):
        node.generate(model="seedream-5.5", prompt="test", poll_interval_sec=0.01, _client=fail_client)


def test_slow_chunked_response_and_download_timeout() -> None:
    class FakeSock:
        def __init__(self) -> None:
            self.timeouts: list[float] = []

        def settimeout(self, t: float) -> None:
            self.timeouts.append(t)

    class SlowChunkedResponse:
        def __init__(self, chunks: list[bytes], delay: float = 0.02) -> None:
            self._chunks = list(chunks)
            self._delay = delay
            self._sock = FakeSock()

        def read(self, size: int = -1) -> bytes:
            if not self._chunks:
                return b""
            time.sleep(self._delay)
            return self._chunks.pop(0)

        def __enter__(self) -> SlowChunkedResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    json_resp = SlowChunkedResponse([b'{"id":"task_1",', b'"status":"success"}'], delay=0.02)
    client = NsfwApiClient("sk-comfy", timeout=0.025, opener=lambda *_a, **_k: json_resp)
    with pytest.raises(NsfwApiNodeError) as exc_json:
        client.get_task("task_1")
    assert exc_json.value.code == "timeout"
    assert json_resp._sock.timeouts and json_resp._sock.timeouts[0] <= 0.03

    dl_resp = SlowChunkedResponse([b"part1", b"part2", b"part3"], delay=0.02)
    dl_client = NsfwApiClient("sk-comfy", opener=lambda *_a, **_k: dl_resp)
    with pytest.raises(NsfwApiNodeError) as exc_dl:
        dl_client.download_bytes("https://cdn.nsfwapi.io/results/clip.mp4", timeout=0.025)
    assert exc_dl.value.code == "timeout"
    assert dl_resp._sock.timeouts and dl_resp._sock.timeouts[0] <= 0.03


def test_loopback_slow_200_and_422_responses_timeout_promptly() -> None:
    import socket
    import threading

    def run_slow_server(status_line: bytes, first_chunk: bytes) -> tuple[int, threading.Event, threading.Thread]:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        stop_evt = threading.Event()

        def serve() -> None:
            try:
                conn, _ = srv.accept()
                with conn:
                    conn.recv(4096)
                    conn.sendall(
                        status_line
                        + b"\r\nContent-Type: application/json\r\nContent-Length: 128\r\n\r\n"
                        + first_chunk
                    )
                    # Drip tiny chunks slowly past the client's total deadline
                    for _ in range(30):
                        if stop_evt.wait(0.03):
                            break
                        try:
                            conn.sendall(b" ")
                        except OSError:
                            break
            except OSError:
                pass
            finally:
                srv.close()

        t = threading.Thread(target=serve, daemon=True)
        t.start()
        return port, stop_evt, t

    # 1. Slow dripping 200 OK body
    port_200, stop_200, t_200 = run_slow_server(b"HTTP/1.1 200 OK", b'{"id":"task_1",')
    try:
        client = NsfwApiClient("sk-comfy", base_url=f"http://127.0.0.1:{port_200}", timeout=0.08)
        t0 = time.monotonic()
        with pytest.raises(NsfwApiNodeError) as exc_200:
            client.get_task("task_1")
        assert exc_200.value.code == "timeout"
        assert (time.monotonic() - t0) < 0.4
    finally:
        stop_200.set()
        t_200.join(timeout=1.0)

    # 2. Slow dripping 422 error body
    port_422, stop_422, t_422 = run_slow_server(b"HTTP/1.1 422 Unprocessable Entity", b'{"error":{"code":')
    try:
        client = NsfwApiClient("sk-comfy", base_url=f"http://127.0.0.1:{port_422}", timeout=0.08)
        t1 = time.monotonic()
        with pytest.raises(NsfwApiNodeError) as exc_422:
            client.create_task("seedream-5.5", {"prompt": "test"})
        assert exc_422.value.code == "timeout"
        assert (time.monotonic() - t1) < 0.4
    finally:
        stop_422.set()
        t_422.join(timeout=1.0)


@pytest.mark.parametrize("resolution", ["1080p", "4k"])
def test_seedance_draft_and_final_inputs(tmp_path: Path, resolution: str) -> None:
    clip = "https://cdn.nsfwapi.io/results/clip.mp4"
    inputs = []

    def opener(req: Any, timeout: float) -> FakeHttpResponse:
        if req.get_method() == "POST":
            inputs.append(json.loads(req.data)["input"])
            task_id = "task_example" if len(inputs) == 1 else "task_final"
            return FakeHttpResponse(json.dumps({"id": task_id, "status": "waiting"}).encode(), status=201)
        if req.full_url.endswith(("/tasks/task_example", "/tasks/task_final")):
            output: dict[str, Any] = {"urls": [clip]}
            if req.full_url.endswith("/task_final"):
                output["last_frame_url"] = "https://cdn.nsfwapi.io/results/frame.png"
            return FakeHttpResponse(json.dumps({"status": "success", "output": output}).encode())
        assert req.full_url == clip
        return FakeHttpResponse(b"video")

    client = NsfwApiClient("sk-comfy", opener=opener)
    node = NSFWAPIGenerateVideo()
    _, _, draft_id = node.generate(
        model="seedance-2.5", prompt="a paper boat", resolution="480p",
        extra_input_json='{"draft":true}', output_dir=str(tmp_path), _client=client,
    )
    result = node.generate(
        model="seedance-2.5", prompt="ignored", resolution=resolution, seed=42, aspect_ratio="16:9",
        extra_input_json=json.dumps({"draft_task_id": draft_id, "return_last_frame": True}),
        output_dir=str(tmp_path), _client=client,
    )
    assert inputs == [
        {"prompt": "a paper boat", "duration": 5, "generate_audio": True, "resolution": "480p", "draft": True},
        {"resolution": resolution, "draft_task_id": "task_example", "return_last_frame": True},
    ]
    assert result[1:] == (clip, "task_final")


def test_layers_custom_model_returns_rgb_batch_and_first_url() -> None:
    urls = [f"https://cdn.nsfwapi.io/results/{i}.png" for i in range(2)]
    source = "https://example.com/poster.png"
    overlay = tensor_to_png_bytes(np.zeros((1, 3, 4, 4), dtype=np.float32))[0]

    def opener(req: Any, timeout: float) -> FakeHttpResponse:
        if req.get_method() == "POST":
            assert json.loads(req.data) == {
                "model": "seedream-5.5-layers",
                "input": {"image_urls": [source], "max_images": 6, "text_recognition": True},
            }
            return FakeHttpResponse(b'{"id":"task_layers","status":"waiting"}', status=201)
        if req.full_url.endswith("/tasks/task_layers"):
            layers = [{"url": url, "z_index": i} for i, url in enumerate(urls)]
            output = {"urls": urls, "layers": layers}
            return FakeHttpResponse(json.dumps({"status": "success", "output": output}).encode())
        return FakeHttpResponse({urls[0]: _make_png(), urls[1]: overlay}[req.full_url])

    images, first_url, task_id = NSFWAPIGenerateImage().generate(
        model="seedream-5.5", custom_model="seedream-5.5-layers", prompt="",
        extra_input_json=json.dumps({"image_urls": [source], "max_images": 6, "text_recognition": True}),
        _client=NsfwApiClient("sk-comfy", opener=opener),
    )
    assert images.shape == (2, 6, 8, 3)
    assert (first_url, task_id) == (urls[0], "task_layers")


def test_reexecuting_after_create_timeout_sends_a_new_key() -> None:
    keys = []

    def opener(req: Any, timeout: float) -> FakeHttpResponse:
        assert req.get_method() == "POST" and req.full_url.endswith("/tasks")
        keys.append(req.get_header("Idempotency-key"))
        raise TimeoutError

    client = NsfwApiClient("sk-comfy", opener=opener)
    node = NSFWAPIGenerateImage()
    for _ in range(2):
        with pytest.raises(NsfwApiNodeError) as exc:
            node.generate(model="seedream-5.5", prompt="a paper boat", resolution="2k", _client=client)
        assert exc.value.code == "timeout"
    assert len(keys) == 2 and all(keys) and keys[0] != keys[1]


@pytest.mark.parametrize("model", ["happywan", "happywan-prime"])
def test_happywan_video_inputs(model: str) -> None:
    args = dict(model=model, prompt="", duration=45, resolution="1080p", aspect_ratio="default",
                generate_audio=False, has_first_frame=False, has_last_frame=True, seed=-1, extra={})
    build = _validate_and_build_video_input
    assert build(**args) == {"duration": 45, "resolution": "1080p", "generate_audio": False}
    refs = {"reference_videos": ["https://example.org/ref.mp4"]}
    for patch in [{"duration": 46}, {"extra": refs}, {"seed": 1}, {"extra": {"seed": 1}},
                  {"resolution": "4k-hdr", "extra": {"output_format": "mov"}},
                  {"resolution": "4k", "aspect_ratio": "DCI"}]:
        with pytest.raises(ValueError):
            build(**{**args, **patch})
    args.update(has_last_frame=False, extra={**refs, "omni_reference_task_type": "edit"})
    assert build(**args)["duration"] == -1
    args.update(extra={**refs, "omni_reference_task_type": "extend", "reference_images": ["https://example.org/x.png"]})
    with pytest.raises(ValueError):
        build(**args)
    args.update(prompt="A paper crane", resolution="4k-hdr", aspect_ratio="UHD", extra={})
    if model == "happywan-prime":
        assert build(**args)["resolution"] == "4k-hdr"
    else:
        with pytest.raises(ValueError):
            build(**args)
