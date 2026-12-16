# ComfyUI NSFW API (`comfyui-nsfwapi`)

Custom nodes for [ComfyUI](https://github.com/comfyanonymous/ComfyUI) that connect your local workflows directly to [NSFW API](https://nsfwapi.io) (`/api/v1/tasks` and `/api/v1/files`) for cloud image and video generation.

## Nodes included

- **NSFW API Generate Image (`NSFWAPIGenerateImage`)**
  - Text-to-image and image-to-image / image editing (`seedream-5.5`, `seedream-5.0-pro`, `nano-banana-2.1`, plus `custom_model` override)
  - Optional `image` (`IMAGE` tensor) input: automatically encodes PNGs, uploads them to `/api/v1/files` (24-hour input hosting), submits `/api/v1/tasks`, polls until completion (honoring ComfyUI's cancel button), and converts the result back into a ComfyUI `IMAGE` tensor (`[N, H, W, 3]`)
  - Outputs: `image` (`IMAGE`), `image_url` (`STRING`), `task_id` (`STRING`)
- **NSFW API Generate Video (`NSFWAPIGenerateVideo`)**
  - Text-to-video and image-to-video (`seedance-2.5`, `seedance-2.0`, `seedance-2.0-fast`, `seedance-2.0-mini`, `wan-3.0`, `wan-3.0-prime`, plus `custom_model` override)
  - Supports optional `first_frame` and `last_frame` `IMAGE` inputs (automatically strips alpha channels for Wan models), polls the asynchronous task while honoring ComfyUI cancellation, downloads the finished `.mp4`/`.mov` clip locally, and returns both local path and CDN URL
  - Outputs: `video_path` (`STRING`), `video_url` (`STRING`), `task_id` (`STRING`)

## Installation

### Via Git clone

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/nsfwapi/comfyui-nsfwapi.git
pip install -r comfyui-nsfwapi/requirements.txt
```

Restart ComfyUI after installing. Both nodes appear under the **NSFW API** category.

## Authentication & Security

By design, **neither `api_key` nor `base_url` is exposed as a node widget input**. ComfyUI embeds all widget values into workflow JSON and exported PNG metadata, so keeping secrets and endpoint configuration out of workflow inputs prevents accidental key leakage and prevents untrusted shared workflows from redirecting your credentials.

Configure your API key from the [NSFW API Console](https://nsfwapi.io/docs/authentication) using either method:

1. **Environment variable (recommended):**
   ```bash
   export NSFWAPI_KEY="sk-..."
   ```
   On Windows PowerShell:
   ```powershell
   $env:NSFWAPI_KEY = "sk-..."
   ```
2. **Local key file (mode `0600`):**
   ```bash
   mkdir -p ~/.config/nsfwapi
   printf '%s\n' "sk-..." > ~/.config/nsfwapi/api_key
   chmod 600 ~/.config/nsfwapi/api_key
   ```

The API endpoint defaults to `https://nsfwapi.io/api/v1` and can only be overridden locally via `NSFWAPI_BASE_URL`.

## Advanced parameters

- **`custom_model`**: Enter any model ID from `GET /api/v1/models` (or https://nsfwapi.io/docs/models) to use newly launched models immediately without updating the node.
- **`extra_input_json`**: Pass a JSON object of additional model-specific fields (for example `{"background": "transparent"}` or `{"optimize_prompt": "standard"}`), merged into the task `input` payload.

## Running unit tests (no GPU required)

```bash
PYTHONDONTWRITEBYTECODE=1 pytest -v
```

## Links

- Website & Console: https://nsfwapi.io
- API Documentation: https://nsfwapi.io/docs
- Model Catalog: https://nsfwapi.io/docs/models
- Remote MCP Server: https://nsfwapi.io/mcp

## License

MIT
