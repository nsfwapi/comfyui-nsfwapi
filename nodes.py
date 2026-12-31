from __future__ import annotations

import io
import json
import tempfile
import time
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
    from .client import NsfwApiClient, NsfwApiNodeError
except ImportError:
    from client import NsfwApiClient, NsfwApiNodeError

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
    "happywan",
    "happywan-prime",
]

# Contract constraints mirrored from live NSFW API model schemas to catch invalid
# parameter combinations locally before uploading files or returning HTTP 422.
_SEEDREAM_RATIOS = {"16:9", "9:16", "4:3", "3:4", "1:1", "21:9", "3:2", "2:3"}
_NANO_BANANA_RATIOS = {
    "auto", "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4",
    "9:16", "16:9", "21:9", "1:4", "4:1", "1:8", "8:1",
}

IMAGE_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "seedream-5.5": {
        "aspect_ratios": _SEEDREAM_RATIOS,
        "resolutions": {"1k": "1k", "1.5k": "1.5k", "2k": "2k", "4k": "4k"},
        "output_formats": {"png", "jpg"},
        "max_images": 10,
        "requires_prompt": True,
        "transparent_needs_single_input": False,
    },
    "seedream-5.0-pro": {
        "aspect_ratios": _SEEDREAM_RATIOS,
        "resolutions": {"1k": "1k", "1.5k": "1.5k", "2k": "2k"},
        "output_formats": {"png", "jpg", "webp"},
        "max_images": 10,
        "requires_prompt": True,
        "transparent_needs_single_input": True,
    },
    "nano-banana-2.1": {
        "aspect_ratios": _NANO_BANANA_RATIOS,
        "resolutions": {"1k": "1K", "2k": "2K", "4k": "4K"},
        "output_formats": {"jpg", "png"},
        "max_images": 10,
        "requires_prompt": True,
        "transparent_needs_single_input": False,
    },
}

_VIDEO_RATIOS = {"16:9", "9:16", "4:3", "3:4", "1:1", "21:9", "adaptive"}
_REFERENCE_MEDIA_FIELDS = ("reference_images", "reference_videos", "reference_audios")

VIDEO_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "seedance-2.5": {
        "resolutions": {"480p", "720p", "1080p", "4k"},
        "min_duration": 4,
        "max_duration": 30,
        "aspect_ratios": _VIDEO_RATIOS,
        "strip_alpha": False,
        "supports_draft": True,
    },
    "seedance-2.0": {
        "resolutions": {"480p", "720p", "1080p", "4k"},
        "min_duration": 4,
        "max_duration": 15,
        "aspect_ratios": _VIDEO_RATIOS,
        "strip_alpha": False,
        "supports_draft": False,
    },
    "seedance-2.0-fast": {
        "resolutions": {"480p", "720p"},
        "min_duration": 4,
        "max_duration": 15,
        "aspect_ratios": _VIDEO_RATIOS,
        "strip_alpha": False,
        "supports_draft": False,
    },
    "seedance-2.0-mini": {
        "resolutions": {"480p", "720p"},
        "min_duration": 4,
        "max_duration": 15,
        "aspect_ratios": _VIDEO_RATIOS,
        "strip_alpha": False,
        "supports_draft": False,
    },
    "happywan": {
        "resolutions": {"480p", "720p", "1080p"},
        "min_duration": 2,
        "max_duration": 45,
        "aspect_ratios": _VIDEO_RATIOS,
        "strip_alpha": False,
        "supports_draft": False,
    },
    "happywan-prime": {
        "resolutions": {"480p", "720p", "1080p", "4k", "4k-hdr"},
        "min_duration": 2,
        "max_duration": 45,
        "aspect_ratios": _VIDEO_RATIOS | {"UHD", "DCI"},
        "strip_alpha": False,
        "supports_draft": False,
    },
    "wan-3.0": {
        "resolutions": {"480p", "720p", "1080p"},
        "min_duration": 2,
        "max_duration": 30,
        "aspect_ratios": _VIDEO_RATIOS,
        "strip_alpha": True,
        "supports_draft": False,
    },
    "wan-3.0-prime": {
        "resolutions": {"480p", "720p", "1080p"},
        "min_duration": 2,
        "max_duration": 30,
        "aspect_ratios": _VIDEO_RATIOS,
        "strip_alpha": True,
        "supports_draft": False,
    },
}


def check_comfy_interrupted() -> None:
    """Honor ComfyUI's cancel/interrupt button when running inside ComfyUI."""
    try:
        import comfy.model_management as mm  # type: ignore[import-not-found]
    except ImportError:
        return
    fn = getattr(mm, "throw_exception_if_processing_interrupted", None)
    if callable(fn):
        fn()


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


def tensor_to_png_bytes(image: Any, *, strip_alpha: bool = False) -> list[bytes]:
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
        elif channels == 4 and not strip_alpha:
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


def _validate_and_build_image_input(
    *,
    model: str,
    prompt: str,
    aspect_ratio: str,
    resolution: str,
    output_format: str,
    image_count: int,
    extra: dict[str, Any],
) -> dict[str, Any]:
    spec = IMAGE_MODEL_SPECS.get(model)

    # 1. Assemble the complete payload first (widget values + extra overrides).
    payload: dict[str, Any] = {}
    clean_prompt = (prompt or "").strip()
    if clean_prompt:
        payload["prompt"] = clean_prompt
    if aspect_ratio and aspect_ratio != "default":
        payload["aspect_ratio"] = aspect_ratio
    if resolution and resolution != "default":
        payload["resolution"] = resolution
    if output_format and output_format != "default":
        payload["output_format"] = output_format

    payload.update(extra)

    # Normalize nano-banana-2.1 resolution casing if given in lowercase (e.g. "2k" -> "2K").
    if spec and isinstance(payload.get("resolution"), str):
        mapped = spec["resolutions"].get(payload["resolution"].lower())
        if mapped:
            payload["resolution"] = mapped

    # 2. Validate the final assembled payload once (never mutated for these fields afterwards).
    if spec:
        final_prompt = payload.get("prompt")
        if spec["requires_prompt"] and (not isinstance(final_prompt, str) or not final_prompt.strip()):
            raise ValueError(f"Model '{model}' requires a non-empty prompt.")

        if "aspect_ratio" in payload:
            ar = payload["aspect_ratio"]
            if ar not in spec["aspect_ratios"]:
                allowed = ", ".join(sorted(spec["aspect_ratios"]))
                raise ValueError(f"Model '{model}' does not support aspect_ratio '{ar}' (allowed: {allowed}).")

        if "resolution" in payload:
            res = payload["resolution"]
            if res not in spec["resolutions"].values():
                allowed = ", ".join(sorted(spec["resolutions"].values()))
                raise ValueError(f"Model '{model}' does not support resolution '{res}' (allowed: {allowed}).")

        if "output_format" in payload:
            fmt = payload["output_format"]
            if fmt not in spec["output_formats"]:
                allowed = ", ".join(sorted(spec["output_formats"]))
                raise ValueError(f"Model '{model}' does not support output_format '{fmt}' (allowed: {allowed}).")

        extra_urls = payload.get("image_urls")
        if image_count > 0 and extra_urls is not None:
            raise ValueError("Do not pass `image_urls` in extra_input_json when the `image` input is connected.")
        total_imgs = image_count if image_count > 0 else (len(extra_urls) if isinstance(extra_urls, list) else 0)
        if total_imgs > spec["max_images"]:
            raise ValueError(f"Model '{model}' accepts at most {spec['max_images']} input images (got {total_imgs}).")

        if payload.get("background") == "transparent":
            if payload.get("output_format") == "jpg":
                raise ValueError("Transparent background cannot be combined with output_format 'jpg'.")
            if spec["transparent_needs_single_input"]:
                if total_imgs != 1:
                    raise ValueError(f"Model '{model}' with transparent background requires exactly 1 PNG input image.")
                if payload.get("output_format") not in ("png", "webp"):
                    raise ValueError(f"Model '{model}' with transparent background requires output_format 'png' or 'webp'.")

    return payload


def _validate_and_build_video_input(
    *,
    model: str,
    prompt: str,
    duration: int,
    resolution: str,
    aspect_ratio: str,
    generate_audio: bool,
    has_first_frame: bool,
    has_last_frame: bool,
    seed: int,
    extra: dict[str, Any],
) -> dict[str, Any]:
    happywan = model in {"happywan", "happywan-prime"}
    if has_last_frame and not has_first_frame and not happywan:
        raise ValueError("last_frame requires first_frame to be connected.")

    spec = VIDEO_MODEL_SPECS.get(model)
    is_draft_finalize = bool(extra.get("draft_task_id"))
    if is_draft_finalize:
        if spec and not spec["supports_draft"]:
            raise ValueError(f"Model '{model}' does not support draft_task_id.")
        if has_first_frame or has_last_frame:
            raise ValueError("draft_task_id cannot be combined with first_frame or last_frame.")
        forbidden_with_draft = (
            "prompt",
            "image_urls",
            "last_image",
            "duration",
            "aspect_ratio",
            "generate_audio",
            "seed",
            "omni_reference_task_type",
            "draft",
            *_REFERENCE_MEDIA_FIELDS,
        )
        bad_fields = [k for k in forbidden_with_draft if k in extra]
        if bad_fields:
            raise ValueError(
                f"seedance-2.5 draft_task_id cannot be combined with: {', '.join(bad_fields)}."
            )
        payload: dict[str, Any] = {}
        if resolution and resolution != "default":
            payload["resolution"] = resolution
        payload.update(extra)
        if payload.get("resolution") not in ("1080p", "4k"):
            raise ValueError("seedance-2.5 draft_task_id requires resolution '1080p' or '4k'.")
        return payload

    # 1. Assemble the complete payload first (widget values + extra overrides).
    payload = {}
    clean_prompt = (prompt or "").strip()
    if clean_prompt:
        payload["prompt"] = clean_prompt

    is_edit_mode = extra.get("omni_reference_task_type") == "edit"
    if happywan and is_edit_mode:
        payload["duration"] = -1
    elif not is_edit_mode or duration == -1:
        payload["duration"] = int(duration)

    payload["generate_audio"] = bool(generate_audio)

    if resolution and resolution != "default":
        payload["resolution"] = resolution
    if aspect_ratio and aspect_ratio != "default":
        payload["aspect_ratio"] = aspect_ratio
    if seed >= 0:
        payload["seed"] = int(seed)

    payload.update(extra)

    # 2. Validate the final assembled payload once (never mutated for these fields afterwards).
    if has_first_frame and "image_urls" in extra:
        raise ValueError("Do not pass `image_urls` in extra_input_json when `first_frame` is connected.")
    if has_last_frame and "last_image" in extra:
        raise ValueError("Do not pass `last_image` in extra_input_json when `last_frame` is connected.")

    has_image_urls = has_first_frame or bool(payload.get("image_urls"))
    has_last = has_last_frame or bool(payload.get("last_image"))
    if happywan:
        allowed = {
            "prompt", "duration", "aspect_ratio", "resolution", "generate_audio",
            "image_urls", "last_image", "output_format", "return_last_frame",
            "omni_reference_task_type", *_REFERENCE_MEDIA_FIELDS,
        }
        unsupported = set(payload) - allowed
        if unsupported:
            raise ValueError(f"Unsupported HappyWan fields: {', '.join(sorted(unsupported))}.")
        mode = payload.get("omni_reference_task_type", "auto")
        if mode not in ("auto", "reference", "edit", "extend"):
            raise ValueError("Unknown HappyWan reference mode.")
        if mode == "reference" and not any(payload.get(k) for k in _REFERENCE_MEDIA_FIELDS):
            raise ValueError("Reference mode requires reference media.")
        if mode in ("edit", "extend"):
            if not payload.get("reference_videos") or payload.get("aspect_ratio", "adaptive") != "adaptive":
                raise ValueError("Edit and extend require reference_videos and adaptive aspect ratio.")
            if mode == "edit" and payload.get("duration") != -1:
                raise ValueError("HappyWan edit requires duration -1.")
            if mode == "extend" and (payload.get("reference_images") or payload.get("reference_audios")):
                raise ValueError("HappyWan extend accepts only video references.")
        for field, count in (("image_urls", 1), ("reference_images", 50),
                             ("reference_videos", 10), ("reference_audios", 10)):
            if field in payload and (not isinstance(payload[field], list) or not 1 <= len(payload[field]) <= count):
                raise ValueError(f"Expected 1 to {count} entries for {field}.")
        four_k = payload.get("resolution") in ("4k", "4k-hdr")
        if payload.get("aspect_ratio") in ("UHD", "DCI") and (not four_k or has_image_urls or has_last):
            raise ValueError("UHD and DCI require 4K without keyframes.")
        fmt = payload.get("output_format", "mp4")
        if fmt not in ("mp4", "mov") or (four_k and fmt != "mp4"):
            raise ValueError("Use mp4 or mov. HappyWan Prime 4K requires mp4.")
    if payload.get("last_image") and not has_image_urls and not happywan:
        raise ValueError("last_image requires a first frame in image_urls / first_frame.")
    if (has_image_urls or has_last) and any(payload.get(f) for f in _REFERENCE_MEDIA_FIELDS):
        raise ValueError("first_frame (image_urls) cannot be combined with reference_images/reference_videos/reference_audios.")

    if spec:
        if "duration" in payload:
            dur = payload["duration"]
            if not isinstance(dur, int) or isinstance(dur, bool) or (
                dur != -1 and not (spec["min_duration"] <= dur <= spec["max_duration"])
            ):
                raise ValueError(
                    f"Model '{model}' requires duration -1 or {spec['min_duration']}..{spec['max_duration']} seconds (got {dur})."
                )

        if "resolution" in payload:
            res = payload["resolution"]
            if res not in spec["resolutions"]:
                allowed = ", ".join(sorted(spec["resolutions"]))
                raise ValueError(f"Model '{model}' does not support resolution '{res}' (allowed: {allowed}).")

        if "aspect_ratio" in payload:
            ar = payload["aspect_ratio"]
            if ar not in spec["aspect_ratios"]:
                allowed = ", ".join(sorted(spec["aspect_ratios"]))
                raise ValueError(f"Model '{model}' does not support aspect_ratio '{ar}' (allowed: {allowed}).")

        if payload.get("draft") is True and payload.get("resolution") != "480p":
            raise ValueError("seedance-2.5 draft mode requires resolution '480p'.")

    has_any_driver = bool(
        payload.get("prompt")
        or has_image_urls
        or has_last
        or any(payload.get(f) for f in _REFERENCE_MEDIA_FIELDS)
        or payload.get("reference_document")
        or payload.get("reference_webpage")
    )
    if not has_any_driver:
        raise ValueError("Provide a prompt, first_frame, or reference media in extra_input_json.")

    return payload


class NSFWAPIGenerateImage:
    """Generate or edit images via NSFW API (`/api/v1/tasks`) with automatic PNG upload.

    Credentials are read strictly from `NSFWAPI_KEY` (or `~/.config/nsfwapi/api_key`)
    and never stored in workflow JSON.
    """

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
                    {"default": "default"},
                ),
                "output_format": (
                    ["default", "png", "jpg", "webp"],
                    {"default": "default"},
                ),
            },
            "optional": {
                "image": ("IMAGE",),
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
        resolution: str = "default",
        output_format: str = "default",
        image: Any = None,
        custom_model: str = "",
        extra_input_json: str = "",
        poll_interval_sec: float = 2.0,
        timeout_sec: float = 300.0,
        _client: Optional[NsfwApiClient] = None,
    ) -> tuple[Any, str, str]:
        check_comfy_interrupted()
        selected_model = (custom_model or "").strip() or model
        extra = _parse_extra_input(extra_input_json)
        png_list = tensor_to_png_bytes(image) if image is not None else []

        input_payload = _validate_and_build_image_input(
            model=selected_model,
            prompt=prompt,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            output_format=output_format,
            image_count=len(png_list),
            extra=extra,
        )

        client = _client or NsfwApiClient()
        deadline = time.monotonic() + timeout_sec

        if png_list:
            uploaded_urls: list[str] = []
            for idx, png_bytes in enumerate(png_list):
                check_comfy_interrupted()
                uploaded = client.upload_bytes(
                    png_bytes,
                    filename=f"input_{idx}.png",
                    content_type="image/png",
                    model=selected_model,
                    field="image_urls",
                    deadline=deadline,
                )
                uploaded_urls.append(str(uploaded["url"]))
            input_payload["image_urls"] = uploaded_urls

        check_comfy_interrupted()
        created = client.create_task(
            selected_model,
            input_payload,
            idempotency_key=f"comfy-img-{uuid.uuid4().hex}",
            deadline=deadline,
        )
        task_id = str(created["id"])
        final_task = (
            created
            if created.get("status") in ("success", "fail")
            else client.wait_task(
                task_id,
                poll_interval=poll_interval_sec,
                timeout=timeout_sec,
                deadline=deadline,
                check_cancelled=check_comfy_interrupted,
            )
        )
        urls = _assert_task_succeeded(final_task)

        check_comfy_interrupted()
        downloaded = [client.download_bytes(u, deadline=deadline, check_cancelled=check_comfy_interrupted) for u in urls]
        tensor = image_bytes_to_tensor(downloaded)
        return (tensor, urls[0], task_id)


class NSFWAPIGenerateVideo:
    """Generate text-to-video or image-to-video clips via NSFW API (`/api/v1/tasks`).

    Credentials are read strictly from `NSFWAPI_KEY` (or `~/.config/nsfwapi/api_key`)
    and never stored in workflow JSON.
    """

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
                        "max": 45,
                        "step": 1,
                        "tooltip": "Duration in seconds (Seedance: 4-15 or 4-30; Wan: 2-30; HappyWan: 2-45), or -1 for automatic.",
                    },
                ),
                "resolution": (
                    ["default", "480p", "720p", "1080p", "4k", "4k-hdr"],
                    {"default": "default"},
                ),
                "aspect_ratio": (
                    ["default", "adaptive", "16:9", "9:16", "1:1", "4:3", "3:4", "21:9", "UHD", "DCI"],
                    {"default": "default"},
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
        resolution: str = "default",
        aspect_ratio: str = "default",
        generate_audio: bool = True,
        first_frame: Any = None,
        last_frame: Any = None,
        seed: int = -1,
        output_dir: str = "",
        custom_model: str = "",
        extra_input_json: str = "",
        poll_interval_sec: float = 5.0,
        timeout_sec: float = 900.0,
        _client: Optional[NsfwApiClient] = None,
    ) -> tuple[str, str, str]:
        check_comfy_interrupted()
        selected_model = (custom_model or "").strip() or model
        extra = _parse_extra_input(extra_input_json)

        input_payload = _validate_and_build_video_input(
            model=selected_model,
            prompt=prompt,
            duration=duration,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            generate_audio=generate_audio,
            has_first_frame=first_frame is not None,
            has_last_frame=last_frame is not None,
            seed=seed,
            extra=extra,
        )

        spec = VIDEO_MODEL_SPECS.get(selected_model)
        strip_alpha = bool(spec and spec["strip_alpha"])
        client = _client or NsfwApiClient()
        deadline = time.monotonic() + timeout_sec

        if first_frame is not None:
            check_comfy_interrupted()
            first_png = tensor_to_png_bytes(first_frame, strip_alpha=strip_alpha)[0]
            uploaded_first = client.upload_bytes(
                first_png,
                filename="first_frame.png",
                content_type="image/png",
                model=selected_model,
                field="image_urls",
                deadline=deadline,
            )
            input_payload["image_urls"] = [str(uploaded_first["url"])]

        if last_frame is not None:
            check_comfy_interrupted()
            last_png = tensor_to_png_bytes(last_frame, strip_alpha=strip_alpha)[0]
            uploaded_last = client.upload_bytes(
                last_png,
                filename="last_frame.png",
                content_type="image/png",
                model=selected_model,
                field="last_image",
                deadline=deadline,
            )
            input_payload["last_image"] = str(uploaded_last["url"])

        check_comfy_interrupted()
        created = client.create_task(
            selected_model,
            input_payload,
            idempotency_key=f"comfy-vid-{uuid.uuid4().hex}",
            deadline=deadline,
        )
        task_id = str(created["id"])
        final_task = (
            created
            if created.get("status") in ("success", "fail")
            else client.wait_task(
                task_id,
                poll_interval=poll_interval_sec,
                timeout=timeout_sec,
                deadline=deadline,
                check_cancelled=check_comfy_interrupted,
            )
        )
        urls = _assert_task_succeeded(final_task)
        video_url = urls[0]

        check_comfy_interrupted()
        video_bytes = client.download_bytes(video_url, deadline=deadline, check_cancelled=check_comfy_interrupted)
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
