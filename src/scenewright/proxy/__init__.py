"""The MCP proxy: the agent's only way to Blender. Runs in the blender container.

    python -m scenewright.proxy serve --case-tools views|frames [--scene scene.blend] [--max-steps N]
    python -m scenewright.proxy finalize

serve.py starts Blender (sw-blender, with scenewright/blender/boot.py on loopback) and the proxy (server.py, uid 2000,
port 8000), which records everything the agent does in /trajectory and keeps the scenes in /scenes.
Stdlib and mcp only: this package is mounted into the container, not installed.
"""

from pathlib import Path

TRAJECTORY = Path("/trajectory")  # calls, tool list, captured images, summary
SCENES = Path("/scenes")  # snapshots (state json + blend), submissions, the final scene
STAGE = Path("/stage")  # where Blender saves copies for the proxy to take (Blender's own)
WORK = Path("/work")  # the agent's workspace, shared with its container; input/ inside it is read-only
INPUT = WORK / "input"
RENDERS = WORK / "renders"  # render_view's images (the agent can open them)
LOGS = Path("/logs")
PORT = 8000  # the proxy, for the agent
BLENDER_PORT = 9876  # boot.py, loopback only
OP_LIMIT_S = 480  # serve.py stops Blender when one request runs longer (under the harness's 600 s per tool call)
MEM_LIMIT_GB = 48  # serve.py stops Blender when it holds more (under the container's 64 GB); both are in the prompt
