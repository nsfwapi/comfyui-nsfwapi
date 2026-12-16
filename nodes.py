from __future__ import annotations

import io
import json
import os
import tempfile
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

try:
    import torch
except ImportError:  # pragma: no cover - optional for headless/unit-test environments
    torch = None  # type: ignore[assignment]

try:
    import folder_paths  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - available inside ComfyUI runtime
    folder_paths = None

try:
    from .client import DEFAULT_BASE_URL, NsfwApiClient, NsfwApiNodeError
except ImportError:
    from client import DEFAULT_BASE_URL, NsfwApiClient, NsfwApiNodeError

IMAGE_MODELS = [
    "seedream-5.5",
    "seedream-5.0-pro",
    "nano-banana-2.1",
]

VIDEO_MODELS = [
    "seedance-2.5",
    "seedance-2.0",
    "seedance-2.0-fast",
    "seedance-2.0-mini",
    "wan-3.0",
    "wan-3.0-prime",
]


def _to_numpy_image_batch(image: Any) -> np.ndarray:
    """Convert a ComfyUI IMAGE tensor (`[B, H, W, C]` or `[H, W, C]`) to a float32 NumPy batch."""
    if hasattr(image, "detach"):
        arr = image.detach().cpu().numpy()
    else:
        arr = np.asarray(image)

    if arr.ndim == 3:
        arr = arr[np.newaxis, ...]
    if arr.ndim != 4:
        raise ValueError(f"Expected IMAGE tensor with shape [B, H, W, C], got shape {arr.shape}.")
    return arr.astype(np.float32, copy=False)


def tensor_to_png_bytes(image: Any) -> list[bytes]:
    """Encode every frame in a ComfyUI IMAGE tensor batch as PNG bytes."""
    batch = _to_numpy_image_batch(image)
    encoded: list[bytes] = []
    for frame in batch:
        clipped = np.clip(frame, 0.0, 1.0)
        uint8 = np.rint(clipped * 255.0).astype(np.uint8)
        channels = uint8.shape[2]
        if channels == 1:
            pil_img = Image.fromarray(uint8[:, :, 0], mode="L").convert("RGB")
        elif channels == 3:
            pil_img = Image.fromarray(uint8, mode="RGB")
        elif channels == 4:
            pil_img = Image.fromarray(uint8, mode="RGBA")
        else:
            pil_img = Image.fromarray(uint8[:, :, :3], mode="RGB")

        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        encoded.append(buf.getvalue())
    return encoded


def image_bytes_to_tensor(images_bytes: list[bytes]) -> Any:
    """Decode downloaded image bytes into a ComfyUI IMAGE tensor `[N, H, W, 3]` float32 in [0, 1]."""
    if not images_bytes:
        raise NsfwApiNodeError("Task returned no output images.", code="empty_output")

    frames: list[np.ndarray] = []
    target_size: Optional[tuple[int, int]] = None
    for raw in images_bytes:
        with Image.open(io.BytesIO(raw)) as img:
            rgb = img.convert("RGB")
            if target_size is None:
                target_size = rgb.size
            elif rgb.size != target_size:
                rgb = rgb.resize(target_size, Image.Resampling.LANCZOS)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            frames.append(arr)

    stacked = np.stack(frames, axis=0)
    if torch is not None:
        return torch.from_numpy(stacked)
    return stacked


def _parse_extra_input(extra_input_json: str) -> dict[str, Any]:
    raw = (extra_input_json or "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"extra_input_json must be a valid JSON object: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("extra_input_json must decode to a JSON object.")
    return parsed


def _normalize_image_resolution(model: str, resolution: str) -> Optional[str]:
    if not resolution or resolution == "default":
        return None
    if model == "nano-banana-2.1":
        mapping = {"1k": "1K", "2k": "2K", "4k": "4K"}
        return mapping.get(resolution.lower(), resolution)
    return resolution


def _default_video_output_dir(output_dir: str) -> Path:
    custom = (output_dir or "").strip()
    if custom:
        path = Path(custom).expanduser()
    elif folder_paths is not None:
        path = Path(folder_paths.get_output_directory())
    else:
        path = Path(tempfile.gettempdir()) / "comfyui-nsfwapi"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _video_extension_from_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    ext = Path(parsed.path).suffix.lower()
    if ext in (".mp4", ".mov", ".webm"):
        return ext
    return ".mp4"


def _assert_task_succeeded(task: dict[str, Any]) -> list[str]:
    status = task.get("status")
    if status != "success":
        err = task.get("error") or {}
        code = err.get("code", "task_failed") if isinstance(err, dict) else "task_failed"
        msg = err.get("message", "Generation task failed.") if isinstance(err, dict) else "Generation task failed."
        refunded = bool(task.get("refunded", False))
        refund_note = " (full refund issued)" if refunded else ""
        raise NsfwApiNodeError(f"Task {task.get('id', '')} failed [{code}]: {msg}{refund_note}", code=code)

    output = task.get("output") or {}
    urls = output.get("urls") if isinstance(output, dict) else None
    if not isinstance(urls, list) or not urls:
        raise NsfwApiNodeError(f"Task {task.get('id', '')} succeeded without output URLs.", code="empty_output")
    return [str(u) for u in urls]


class NSFWAPIGenerateImage:
    """Generate or edit images via NSFW API (`/api/v1/tasks`) with automatic PNG upload."""

    CATEGORY = "NSFW API"
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "image_url", "task_id")
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model": (IMAGE_MODELS, {"default": "seedream-5.5"}),
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "portrait of a woman in a rain-soaked neon alley, 35mm, shallow depth of field",
                    },
                ),
                "aspect_ratio": (
                    ["default", "1:1", "3:4", "4:3", "2:3", "3:2", "9:16", "16:9", "21:9", "auto"],
                    {"default": "default"},
                ),
                "resolution": (
                    ["default", "1k", "1.5k", "2k", "4k"],
                    {"default": "2k"},
                ),
                "output_format": (
                    ["png", "jpg", "webp"],
                    {"default": "png"},
                ),
            },
            "optional": {
                "image": ("IMAGE",),
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Leave blank to read NSFWAPI_KEY from environment (recommended so keys stay out of workflow JSON).",
                    },
                ),
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL}),
                "custom_model": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional model ID override for newly released models.",
                    },
                ),
                "extra_input_json": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Optional JSON object merged into the model input payload.",
                    },
                ),
                "poll_interval_sec": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 30.0, "step": 0.5}),
                "timeout_sec": ("FLOAT", {"default": 300.0, "min": 10.0, "max": 1800.0, "step": 10.0}),
            },
        }

    def generate(
        self,
        model: str,
        prompt: str,
        aspect_ratio: str = "default",
        resolution: str = "2k",
        output_format: str = "png",
        image: Any = None,
        api_key: str = "",
        base_url: str = DEFAULT_BASE_URL,
        custom_model: str = "",
        extra_input_json: str = "",
        poll_interval_sec: float = 2.0,
        timeout_sec: float = 300.0,
        _client: Optional[NsfwApiClient] = None,
    ) -> tuple[Any, str, str]:
        selected_model = (custom_model or "").strip() or model
        client = _client or NsfwApiClient(api_key=api_key, base_url=base_url)

        input_payload: dict[str, Any] = {"prompt": prompt}
        if aspect_ratio and aspect_ratio != "default":
            input_payload["aspect_ratio"] = aspect_ratio
        norm_res = _normalize_image_resolution(selected_model, resolution)
        if norm_res:
            input_payload["resolution"] = norm_res
        if output_format:
            input_payload["output_format"] = output_format

        if image is not None:
            png_list = tensor_to_png_bytes(image)
            uploaded_urls: list[str] = []
            for idx, png_bytes in enumerate(png_list):
                uploaded = client.upload_bytes(
                    png_bytes,
                    filename=f"input_{idx}.png",
                    content_type="image/png",
                    model=selected_model,
                    field="image_urls",
                )
                uploaded_urls.append(str(uploaded["url"]))
            input_payload["image_urls"] = uploaded_urls

        extra = _parse_extra_input(extra_input_json)
        input_payload.update(extra)

        created = client.create_task(
            selected_model,
            input_payload,
            idempotency_key=f"comfy-img-{uuid.uuid4().hex}",
        )
        task_id = str(created["id"])
        final_task = (
            created
            if created.get("status") in ("success", "fail")
            else client.wait_task(task_id, poll_interval=poll_interval_sec, timeout=timeout_sec)
        )
        urls = _assert_task_succeeded(final_task)

        downloaded = [client.download_bytes(u) for u in urls]
        tensor = image_bytes_to_tensor(downloaded)
        return (tensor, urls[0], task_id)


class NSFWAPIGenerateVideo:
    """Generate text-to-video or image-to-video clips via NSFW API (`/api/v1/tasks`)."""

    CATEGORY = "NSFW API"
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("video_path", "video_url", "task_id")
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model": (VIDEO_MODELS, {"default": "seedance-2.0"}),
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "a paper boat drifting down a rainy street at night, slow dolly shot",
                    },
                ),
                "duration": (
                    "INT",
                    {
                        "default": 5,
                        "min": -1,
                        "max": 20,
                        "step": 1,
                        "tooltip": "Duration in seconds, or -1 to let supported models decide automatically.",
                    },
                ),
                "resolution": (
                    ["default", "480p", "720p", "1080p", "4k"],
                    {"default": "720p"},
                ),
                "aspect_ratio": (
                    ["default", "adaptive", "16:9", "9:16", "1:1", "4:3", "3:4", "21:9"],
                    {"default": "16:9"},
                ),
                "generate_audio": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "first_frame": ("IMAGE",),
                "last_frame": ("IMAGE",),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2147483647}),
                "output_dir": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Directory to save the downloaded video file. Defaults to ComfyUI's output directory.",
                    },
                ),
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Leave blank to read NSFWAPI_KEY from environment (recommended so keys stay out of workflow JSON).",
                    },
                ),
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL}),
                "custom_model": ("STRING", {"default": ""}),
                "extra_input_json": ("STRING", {"default": "", "multiline": True}),
                "poll_interval_sec": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 60.0, "step": 1.0}),
                "timeout_sec": ("FLOAT", {"default": 900.0, "min": 30.0, "max": 3600.0, "step": 10.0}),
            },
        }

    def generate(
        self,
        model: str,
        prompt: str,
        duration: int = 5,
        resolution: str = "720p",
        aspect_ratio: str = "16:9",
        generate_audio: bool = True,
        first_frame: Any = None,
        last_frame: Any = None,
        seed: int = -1,
        output_dir: str = "",
        api_key: str = "",
        base_url: str = DEFAULT_BASE_URL,
        custom_model: str = "",
        extra_input_json: str = "",
        poll_interval_sec: float = 5.0,
        timeout_sec: float = 900.0,
        _client: Optional[NsfwApiClient] = None,
    ) -> tuple[str, str, str]:
        if last_frame is not None and first_frame is None:
            raise ValueError("last_frame requires first_frame to be connected.")

        selected_model = (custom_model or "").strip() or model
        client = _client or NsfwApiClient(api_key=api_key, base_url=base_url)

        input_payload: dict[str, Any] = {
            "prompt": prompt,
            "duration": int(duration),
            "generate_audio": bool(generate_audio),
        }
        if resolution and resolution != "default":
            input_payload["resolution"] = resolution
        if aspect_ratio and aspect_ratio != "default":
            input_payload["aspect_ratio"] = aspect_ratio
        if seed >= 0:
            input_payload["seed"] = int(seed)

        if first_frame is not None:
            first_png = tensor_to_png_bytes(first_frame)[0]
            uploaded_first = client.upload_bytes(
                first_png,
                filename="first_frame.png",
                content_type="image/png",
                model=selected_model,
                field="image_urls",
            )
            input_payload["image_urls"] = [str(uploaded_first["url"])]

        if last_frame is not None:
            last_png = tensor_to_png_bytes(last_frame)[0]
            uploaded_last = client.upload_bytes(
                last_png,
                filename="last_frame.png",
                content_type="image/png",
                model=selected_model,
                field="last_image",
            )
            input_payload["last_image"] = str(uploaded_last["url"])

        extra = _parse_extra_input(extra_input_json)
        input_payload.update(extra)

        created = client.create_task(
            selected_model,
            input_payload,
            idempotency_key=f"comfy-vid-{uuid.uuid4().hex}",
        )
        task_id = str(created["id"])
        final_task = (
            created
            if created.get("status") in ("success", "fail")
            else client.wait_task(task_id, poll_interval=poll_interval_sec, timeout=timeout_sec)
        )
        urls = _assert_task_succeeded(final_task)
        video_url = urls[0]

        video_bytes = client.download_bytes(video_url)
        target_dir = _default_video_output_dir(output_dir)
        safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in task_id)
        ext = _video_extension_from_url(video_url)
        out_path = target_dir / f"nsfwapi_{safe_id}{ext}"
        out_path.write_bytes(video_bytes)

        return (str(out_path), video_url, task_id)


NODE_CLASS_MAPPINGS = {
    "NSFWAPIGenerateImage": NSFWAPIGenerateImage,
    "NSFWAPIGenerateVideo": NSFWAPIGenerateVideo,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NSFWAPIGenerateImage": "NSFW API Generate Image",
    "NSFWAPIGenerateVideo": "NSFW API Generate Video",
}
