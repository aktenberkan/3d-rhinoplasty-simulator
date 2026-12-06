"""Dedicated local-only experimental FLAME preview ASGI entry point.

Refuses to initialize unless FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW=1 is explicitly set.
Production code must use services.api.compose_ai:app instead.
"""

from __future__ import annotations

from services.api.preview_app import create_preview_app

app = create_preview_app()
