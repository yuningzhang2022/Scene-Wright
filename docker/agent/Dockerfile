# check=skip=InvalidDefaultArgInFrom
# scenewright-agent: agent harnesses (Codex, opencode) and media toolkit (Python, ffmpeg, ImageMagick).
# Build with: docker/build.sh agent

ARG MIRROR_DOCKER
ARG UBUNTU
FROM ${MIRROR_DOCKER}/library/ubuntu:${UBUNTU}
# Fail a RUN when any command in a pipe fails, so `cmd --version | head -1` checks really check.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG MIRROR_APT
RUN sed -i -E "s#http://(archive|security)\.ubuntu\.com#http://${MIRROR_APT}#g" /etc/apt/sources.list \
 && echo force-unsafe-io > /etc/dpkg/dpkg.cfg.d/unsafe-io \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
        ca-certificates curl git xz-utils ripgrep jq procps less \
        libfontconfig1 libfreetype6 libx11-6 libharfbuzz0b libfribidi0 \
 && rm -rf /var/lib/apt/lists/*

ARG MIRROR_GITHUB
ARG MIRROR_PIP
ARG UV
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_PYTHON_PREFERENCE=only-managed UV_NO_CACHE=1
RUN curl -fsSL --retry 3 "${MIRROR_GITHUB}/astral-sh/uv/releases/download/${UV}/uv-x86_64-unknown-linux-gnu.tar.gz" \
        | tar -xz -C /usr/local/bin --strip-components=1

# Media toolkit: Python with the packages in requirements.txt (first on PATH), ffmpeg, ImageMagick.
ARG MEDIA_PYTHON
RUN --mount=type=bind,source=requirements.txt,target=/tmp/requirements.txt \
    UV_PYTHON_INSTALL_MIRROR="${MIRROR_GITHUB}/astral-sh/python-build-standalone/releases/download" \
        uv venv --seed --python "${MEDIA_PYTHON}" /opt/media \
 && uv pip install --python /opt/media/bin/python --index-url "${MIRROR_PIP}" -r /tmp/requirements.txt
ENV PATH=/opt/media/bin:$PATH

ARG MIRROR_FFMPEG
ARG FFMPEG
# to a file first, so a dropped connection resumes (-C -) instead of truncating the archive
RUN for i in 1 2 3 4 5; do curl -fsSL --retry 5 --retry-all-errors -C - -o /tmp/ffmpeg.tar.xz \
        "${MIRROR_FFMPEG}/ffmpeg-${FFMPEG}-amd64-static.tar.xz" && break; sleep 5; done \
 && tar -xJf /tmp/ffmpeg.tar.xz -C /tmp && rm /tmp/ffmpeg.tar.xz \
 && mv /tmp/ffmpeg-${FFMPEG}-amd64-static/ffmpeg /tmp/ffmpeg-${FFMPEG}-amd64-static/ffprobe /usr/local/bin/ \
 && rm -rf /tmp/ffmpeg-${FFMPEG}-amd64-static \
 && ffmpeg -hide_banner -version | head -1

# The AppImage is unpacked, so it runs without FUSE; the libraries it expects from the system are
# installed with apt above.
ARG IMAGEMAGICK
RUN cd /tmp \
 && curl -fsSL --retry 3 -o magick.AppImage \
        "${MIRROR_GITHUB}/ImageMagick/ImageMagick/releases/download/${IMAGEMAGICK}/ImageMagick-${IMAGEMAGICK}-gcc-x86_64.AppImage" \
 && chmod +x magick.AppImage \
 && ./magick.AppImage --appimage-extract >/dev/null \
 && mv squashfs-root /opt/imagemagick \
 && rm magick.AppImage \
 && printf '#!/bin/sh\nexec /opt/imagemagick/AppRun "$@"\n' > /usr/local/bin/magick \
 && for t in convert identify mogrify composite montage compare; do \
        printf '#!/bin/sh\nexec /opt/imagemagick/AppRun %s "$@"\n' "$t" > /usr/local/bin/$t; done \
 && chmod +x /usr/local/bin/magick /usr/local/bin/convert /usr/local/bin/identify /usr/local/bin/mogrify \
        /usr/local/bin/composite /usr/local/bin/montage /usr/local/bin/compare \
 && magick -version | head -1 \
 && convert -size 8x8 xc:red /tmp/check.png && identify /tmp/check.png && rm /tmp/check.png

ARG MIRROR_NPM
ARG NODE
ARG MIRROR_NODE
RUN curl -fsSL --retry 3 "${MIRROR_NODE}/v${NODE}/node-v${NODE}-linux-x64.tar.xz" | tar -xJ -C /opt \
 && mv /opt/node-v${NODE}-linux-x64 /opt/node
ENV PATH=/opt/node/bin:$PATH

# Harnesses, one layer each so bumping one version rebuilds only its layer. --allow-scripts names
# the packages whose install scripts may run (npm blocks the rest).
ARG CODEX
RUN npm install -g --registry "${MIRROR_NPM}" --no-fund --no-audit "@openai/codex@${CODEX}" && codex --version
ARG OPENCODE
RUN npm install -g --registry "${MIRROR_NPM}" --no-fund --no-audit --allow-scripts=opencode-ai "opencode-ai@${OPENCODE}" \
 && opencode --version

# Codex's model catalog, as Codex ships it except for sub-agents. The gpt models keep their native
# tool_mode "code_mode_only" (one JavaScript tool, exec, from which the model calls every other tool,
# MCP included); multi_agent_version "v2" would give them sub-agent tools whatever features.multi_agent
# says, so this copy turns it off and changes nothing else. Models the catalog lacks (glm, deepseek)
# get Codex's fallback metadata: direct tool calls. harnesses/codex.py points Codex at this copy.
RUN mkdir /opt/codex && /opt/media/bin/python - <<'PY'
import glob, json
binary, = glob.glob("/opt/node/lib/node_modules/@openai/codex/node_modules/@openai/codex-linux-x64/vendor/*/bin/codex")
data = open(binary, "rb").read().decode("utf-8", "replace")
catalog, _ = json.JSONDecoder().raw_decode(data[data.index('{\n  "models": ['):])
for model in catalog["models"]:
    model["multi_agent_version"] = None
json.dump(catalog, open("/opt/codex/models.json", "w"), indent=1)
print(len(catalog["models"]), "models:", ", ".join(f"{m['slug']} ({m['tool_mode']})" for m in catalog["models"]))
PY

# The relay harnesses/gemini.py puts between Gemini CLI and the channel (docker/compose.yaml mounts the repo's copy
# over it at run time).
COPY agy_relay.py /opt/agy/relay.py

WORKDIR /work
