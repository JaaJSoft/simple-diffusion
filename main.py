"""OpenAI-compatible image generation / edit API backed by diffusers.

Run with: uv run uvicorn main:app
Importing this module reads config.yaml (or IMAGES_API_CONFIG); tests use app.factory directly.
"""

from app.factory import create_app

app = create_app()
