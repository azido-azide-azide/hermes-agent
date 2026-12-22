"""gpu-rig: rig telemetry behind the desktop status-bar chip.

Everything this plugin does lives in ``dashboard/plugin_api.py`` — a FastAPI
router the dashboard mounts at ``/api/plugins/gpu-rig`` and the desktop half
(``desktop-plugins/gpu-rig/plugin.js``) polls every few seconds:

* ``GET /rig`` -> which model is resident in GPU memory (probes the local
  engines' OpenAI-compatible ``/v1/models``: nInfer and Basalt),
  plus per-GPU core utilisation + VRAM from ``nvidia-smi`` on the host
  over an SSH alias.

This module is deliberately inert: the runtime requires a ``register()``
callable for a plugin to load cleanly, and the agent half has nothing to
register. Keeping it empty means the plugin is inventory-visible
(``hermes plugins list``) and toggleable in Settings -> Plugins, while its
Python only ever runs inside the dashboard's plugin API request path.
"""

from __future__ import annotations


def register(ctx) -> None:
    """No agent-side tools or hooks — the dashboard router is the whole plugin."""
    return None
