# flyai-i2i-server

OpenAI-compatible web API for local inference with `Qwen/Qwen-Image-Edit-2511` in the quantized `bnb_int8` format.

## What it exposes

- `POST /v1/images/edits` for OpenAI-style multipart image editing requests
- `POST /v1/images/generations` for prompt-only generation requests
- `GET /v1/models` to advertise the local model
- `GET /healthz` and `GET /readyz` for health checks
- `GET /outputs/{filename}` for generated files when `response_format=url`

## Model location

Place the quantized model directory here:

```text
artifacts/Qwen-Image-Edit-2511-bnb-int8
```

## Local run with uv

```bash
uv sync
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Example request

```bash
curl -X POST http://localhost:8000/v1/images/edits \
  -F "model=Qwen-Image-Edit-2511-bnb-int8" \
  -F "prompt=Turn this photo into a watercolor illustration" \
  -F "response_format=b64_json" \
  -F "image=@input.png"
```

For `response_format=url`, the server writes files into `outputs/` and returns URLs under `/outputs/...`.

## Docker

```bash
docker compose up --build
```

The compose stack expects NVIDIA Container Toolkit on the host and mounts:

- `./artifacts/Qwen-Image-Edit-2511-bnb-int8` as read-only model data
- `./outputs` for generated images

## Important notes

- `mask` is currently rejected because this Qwen pipeline does not support OpenAI-style masked edits.
- Authentication is optional. Set `API_KEY` to require `Authorization: Bearer <key>`.
- By default the model is loaded lazily on the first request. Set `PRELOAD_MODEL=true` to load it at startup.
