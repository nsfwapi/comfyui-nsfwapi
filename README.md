# ComfyUI NSFW API (`comfyui-nsfwapi`)

Use [NSFW API](https://nsfwapi.io) from [ComfyUI](https://github.com/Comfy-Org/ComfyUI) to generate images and videos in the cloud. This guide covers **v0.1.0**. Each node execution that creates a new task costs money. [Check the original task before requeuing](#timeouts-and-charges).

## Installation

Use the Python environment that runs ComfyUI (Python 3.9+). Run these commands from the directory containing `ComfyUI`.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/nsfwapi/comfyui-nsfwapi.git
python -m pip install -r comfyui-nsfwapi/requirements.txt
```

### Authentication

[Create a key](https://nsfwapi.io/dashboard/keys) with access to the exact model IDs you plan to use. Set it **before starting ComfyUI**. The nodes read `NSFWAPI_KEY` first, then the first nonblank line of `~/.config/nsfwapi/api_key` (use mode `0600` on Unix). Keep keys out of prompts, JSON and shared workflows.

In Bash, enter the key at the hidden prompt.

```bash
read -rs -p 'NSFW API key: ' NSFWAPI_KEY
export NSFWAPI_KEY
```

In PowerShell, use the secure prompt.

```powershell
$secret = Read-Host 'NSFW API key' -AsSecureString
$env:NSFWAPI_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
```

Restart ComfyUI from the configured environment. Find both nodes under **NSFW API**. Neither the key nor the endpoint is a widget. The default endpoint is `https://nsfwapi.io/api/v1`. Only set `NSFWAPI_BASE_URL` locally for a trusted endpoint.

An expired key returns `401`. A model outside the key's scope can return `model_not_found`. [Key expiration](https://nsfwapi.io/docs/authentication#model-access-and-expiration) does not stop accepted tasks or their charges.

## Using the nodes

Connect the result to an output node, such as **Preview Image** for images or a compatible string display for video paths. Both nodes upload connected images as PNGs to [Files](https://nsfwapi.io/docs/api/upload-file) and submit a task to `POST /api/v1/tasks`. Uploads require a positive balance and expire after 24 hours.

- `custom_model` overrides the dropdown ID. Check the [current catalog](https://nsfwapi.io/docs/models) or call `GET /api/v1/models` with your key first. The dropdown is static and still includes `nano-banana-2.1`, which is absent from the public catalog. Unknown IDs skip model-specific checks and use the same output handling.
- `extra_input_json` accepts one JSON object of **input fields**. Its values override widget fields before validation. Leave it blank when unused. Never put headers, a task envelope or a key here. The API enforces additional constraints.

### NSFW API Generate Image (`NSFWAPIGenerateImage`)

Choose `seedream-5.5`, enter **a paper boat on a blue pond**, set `resolution` to `2k` and leave other fields at default. This costs **USD 0.035** without input images.

For edits, connect 1–10 images to `image` or provide `image_urls` in JSON. Use only one source. Each input adds USD 0.008 on [`seedream-5.5`](https://nsfwapi.io/docs/models/seedream-5-5). On [`seedream-5.0-pro`](https://nsfwapi.io/docs/models/seedream-5-0-pro), each after the first adds USD 0.005.

For transparency on 5.5, choose `png` and enter `{"background":"transparent"}`. On 5.0 Pro, supply exactly one PNG **with alpha** and choose `png` or `webp`. An RGB image alone cannot preserve transparency.

**Outputs** — `image` is an RGB `IMAGE` batch `[N, H, W, 3]`. The node downloads all files in `output.urls`, drops alpha and resizes to the first image's dimensions. `image_url` is only the first URL. It and `task_id` are strings. Download the original file to keep alpha.

### Splitting an image into layers

[Layers](https://nsfwapi.io/docs/image-generation#split-an-image-into-layers) has no dedicated node. To preview the files as an RGB batch, connect **one** image (512 × 512 pixels, for example) to Generate Image, clear the prompt for automatic splitting and leave ratio, resolution and format at `default`.

- Set `custom_model` to `seedream-5.5-layers`. Try `{"max_images":6,"text_recognition":true}`. The limit includes the base (2–30, default 10). At automatic resolution the example holds USD 0.240 and costs USD 0.160 for four delivered images.
- For `seedream-5.0-pro-layers`, clear the JSON. It rejects both fields above and holds for 17 images including the base (USD 0.714 at automatic resolution, USD 0.168 for four delivered).

Use `task_id` to [fetch the task](https://nsfwapi.io/docs/api/get-task) for the original transparent overlays and optional `output.layers` metadata. Match entries to `output.urls` by index. The node has no dedicated layer, mask or text outputs.

### NSFW API Generate Video (`NSFWAPIGenerateVideo`)

Try `seedance-2.0` with **a paper boat drifting downstream**, `duration` 5 and `resolution` `720p`. With no references this costs **USD 0.805**. Use whole seconds or `-1` for automatic length.

| Model | Seconds | Resolution |
| --- | --- | --- |
| `seedance-2.5` | 4–30 | 480p, 720p, 1080p, 4k |
| `seedance-2.0` | 4–15 | 480p, 720p, 1080p, 4k |
| `seedance-2.0-fast`, `seedance-2.0-mini` | 4–15 | 480p, 720p |
| `wan-3.0`, `wan-3.0-prime` | 2–30 | 480p, 720p, 1080p |
| `happywan` | 2–45 | 480p, 720p, 1080p |
| `happywan-prime` | 2–45 | 480p, 720p, 1080p, 4k (SDR), 4k-hdr |

**Frames** — Connect `first_frame` and optionally `last_frame`. Both HappyWan versions also allow a last frame alone. Leave their seed at `-1`. Each socket uses only the first image in its batch. These become `image_urls` (one URL) and `last_image`. Do not duplicate them in JSON. The node strips alpha on connected Wan frames. Wan requires 240–8000 pixels per side, up to 20 MB per image.

**References** — Disconnect both frames and omit `image_urls` and `last_image`. Supply public HTTPS URL arrays in `reference_images`, `reference_videos` or `reference_audios` via JSON. Check [clip lengths](https://nsfwapi.io/docs/video-generation#reference-media) and the [per-model counts](https://nsfwapi.io/docs/models).

- Seedance 2.0, Fast and Mini allow up to 9 images, 3 videos and 3 audio clips. Audio requires a reference image or video. Seedance 2.5 allows 30 images, 10 videos and 10 audio clips, including audio alone.
- On 2.5, `omni_reference_task_type` values `edit` and `extend` require `reference_videos`. Leave ratio at `default` or choose `adaptive`. For edits the node omits a positive duration widget value. Use `-1` or omit duration in JSON. Extensions use the normal duration range.
- Wan accepts up to 10 images, 5 videos and 5 audio clips. Reference video totals at most 15 seconds, with input plus output at most 30 seconds. Use either `reference_document` or `reference_webpage` for a document or page URL. Omit `prompt_extend` or set it to `true` with either.

- HappyWan accepts up to 50 images, 10 videos and 10 audio clips. Audio and video each have a 45-second total limit. Use a video reference with adaptive ratio for edits or extensions. Edits set duration to `-1` and extensions allow only video references. Prime bills input seconds separately from output. UHD and DCI require Prime 4K without keyframes.

**Outputs** — The three strings are `video_path` (saved under `output_dir` or ComfyUI's output directory), `video_url` (first URL) and `task_id`. Seedance 2.5 and HappyWan support `output_format` (`mp4` or `mov`). Prime 4K requires MP4. On Seedance and HappyWan, `{"return_last_frame":true}` requests an optional `output.last_frame_url` in the task. Fetch it by ID. The video node has no last-frame output. **Both Wan models reject this option** even though they accept a last frame as input. Wan accepts a seed but does not return one.

### Seedance 2.5 draft and final render

These are [two separately billed tasks](https://nsfwapi.io/docs/video-generation#drafts).

1. Select `seedance-2.5`, enter a prompt, choose `480p` and 5 seconds, and set `extra_input_json` to `{"draft":true}`. Without a reference video this costs USD 0.555. Save the successful draft's `task_id`.
2. Within 14 days, use your own successful draft on the same model. Disconnect frames, choose `1080p` or `4k` and **replace** the JSON with `{"draft_task_id":"task_example"}`, substituting the saved ID. The 1080p final costs USD 3.070 for this example.

The node skips prompt, duration, ratio, audio and seed widgets on final render. Only `output_format` and `return_last_frame` may accompany the ID and resolution. Length and reference video billing carry over from the draft.

## Timeouts and charges

**Check before requeuing.** A local interrupt, timeout or failed download can leave a paid task running or already complete. Each new node execution generates a fresh idempotency key and may charge again. The nodes do not expose the key for replay.

1. [Get the task](https://nsfwapi.io/docs/api/get-task) by ID or [list recent tasks](https://nsfwapi.io/docs/api/list-tasks) if the node stopped before returning it. Poll through `waiting`, `queuing` and `generating` until `success` or `fail`. Keep result URLs private and save files before expiry.
2. Check [billing](https://nsfwapi.io/docs/billing#charges-that-settle-later). Creation (`201`) charges upfront. Automatic duration, reference videos (input plus output) and Layers reserve an upper bound. On success, `cost` shows the final USD amount and unused funds return to the balance and key allowance. Missing usage can leave the full charge in place. A remote `fail` gets a full refund (`refunded: true`).
3. For direct API clients, [retry a lost create response](https://nsfwapi.io/docs/errors#idempotency) with the original `Idempotency-Key` and identical body within the retention window (at least 24 hours). A replay returns `200` with `Idempotent-Replayed: true` and without a second charge. Changed input with that key returns `409`.

`timeout_sec` covers uploads, creation, polling and downloads together (image 300 s, video 900 s by default). Individual requests can time out sooner. Default polling intervals are 2 s for images and 5 s for video.

## Running unit tests (no GPU required)

Run these commands from the cloned repository after installing the dependencies.

```bash
python -m pip install pytest
python -m pytest -v tests/test_nodes.py
```

## Links

- [Website & Console](https://nsfwapi.io)
- [API documentation](https://nsfwapi.io/docs)
- [Model catalog](https://nsfwapi.io/docs/models)
- [Remote MCP setup](https://nsfwapi.io/mcp) — the [MCP endpoint](https://nsfwapi.io/docs/mcp) is `https://nsfwapi.io/api/mcp`. Documentation tools work without a key. Account access, quotes and generation require authentication.

## License

MIT
