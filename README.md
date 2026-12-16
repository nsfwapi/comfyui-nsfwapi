# ComfyUI NSFW API (`comfyui-nsfwapi`)

Custom nodes for [ComfyUI](https://github.com/comfyanonymous/ComfyUI) that connect your local workflows directly to [NSFW API](https://nsfwapi.io) (`/api/v1/tasks` and `/api/v1/files`) for cloud image and video generation.

## Nodes included

- **NSFW API Generate Image (`NSFWAPIGenerateImage`)**
  - Text-to-image and image-to-image / image editing
  - Optional `image` (`IMAGE` tensor) input: automatically encodes PNGs, uploads them to `/api/v1/files` (24-hour input hosting), submits `/api/v1/tasks`, polls until completion, and converts the result back into a ComfyUI `IMAGE` tensor (`[N, H, W, 3]`)
  - Outputs: `image` (`IMAGE`), `image_url` (`STRING`), `task_id` (`STRING`)
- **NSFW API Generate Video (`NSFWAPIGenerateVideo`)**
  - Text-to-video and image-to-video (supports optional `first_frame` and `last_frame` `IMAGE` inputs)
  - Automatically uploads frame tensors to `/api/v1/files`, polls the asynchronous video task, downloads the finished `.mp4`/`.mov` clip locally, and returns both local path and CDN URL
  - Outputs: `video_path` (`STRING`), `video_url` (`STRING`), `task_id` (`STRING`)

## Installation

### Via Git clone

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/nsfwapi/comfyui-nsfwapi.git
pip install -r comfyui-nsfwapi/requirements.txt
```

Restart ComfyUI after installing. Both nodes appear under the **NSFW API** category.

## Authentication (recommended: environment variable)

Create an API key in the [NSFW API Console](https://nsfwapi.io/docs/authentication) and set it as an environment variable before launching ComfyUI:

```bash
export NSFWAPI_KEY="sk-..."
```

On Windows PowerShell:

```powershell
$env:NSFWAPI_KEY = "sk-..."
```

> **Security tip:** Leave the node's `api_key` input blank and rely on `NSFWAPI_KEY` so your API key is never saved inside exported ComfyUI workflow JSON or PNG metadata.

## Advanced parameters

- **`custom_model`**: Enter any model ID from `GET /api/v1/models` (or https://nsfwapi.io/docs/models) to use newly launched models immediately without updating the node.
- **`extra_input_json`**: Pass a JSON object of additional model-specific fields (for example `{"background": "transparent"}` or `{"optimize_prompt": "standard"}`), merged into the task `input` payload.

## Running unit tests (no GPU required)

```bash
pytest -v
```

## Links

- Website & Console: https://nsfwapi.io
- API Documentation: https://nsfwapi.io/docs
- Model Catalog: https://nsfwapi.io/docs/models
- Remote MCP Server: https://nsfwapi.io/mcp

## License

MIT
