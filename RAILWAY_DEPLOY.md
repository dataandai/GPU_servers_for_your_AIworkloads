# Railway Deploy Guide

## What is already prepared

- The app can build directly from the root `Dockerfile`.
- `ui_server.py` now prefers Railway's injected `PORT` variable, then falls back to `UI_SERVER_PORT`, then `8765`.
- `railway.json` configures the health check at `GET /api/health`.

## Deploy steps

1. Push this repository to GitHub.
2. In Railway, create a new service from the GitHub repository.
3. Let Railway build from the root `Dockerfile`.
4. In the service variables, add `HF_TOKEN` if you want Hugging Face model loading.
5. Deploy the service.

## Important note about files

The generated files under `output/generated_scenarios/` and `output/results/` are written to the container filesystem.
On Railway that storage is not persistent by default, so redeploys or restarts can remove those files unless you attach a volume or move the outputs to external storage.
