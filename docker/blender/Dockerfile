# check=skip=InvalidDefaultArgInFrom
# scenewright-blender: headless Blender 4.5 and the MCP proxy runtime.
# Build with: docker/build.sh blender

ARG MIRROR_DOCKER
ARG UBUNTU
FROM ${MIRROR_DOCKER}/library/ubuntu:${UBUNTU}
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG MIRROR_APT
RUN sed -i -E "s#http://(archive|security)\.ubuntu\.com#http://${MIRROR_APT}#g" /etc/apt/sources.list \
 && echo force-unsafe-io > /etc/dpkg/dpkg.cfg.d/unsafe-io \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
        ca-certificates curl xz-utils \
        libegl1 libgl1 libopengl0 \
        libx11-6 libxext6 libxi6 libxfixes3 libxrender1 libxxf86vm1 libxkbcommon0 libsm6 libice6 \
 && rm -rf /var/lib/apt/lists/* \
 && mkdir -p /usr/share/glvnd/egl_vendor.d \
 && echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' \
        > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

ARG MIRROR_BLENDER
ARG BLENDER
RUN cd /tmp \
 && url=${MIRROR_BLENDER}/Blender${BLENDER%.*} name=blender-${BLENDER}-linux-x64.tar.xz \
 && curl -fsSLO --retry 3 "$url/$name" \
 && curl -fsSL --retry 3 "$url/blender-${BLENDER}.sha256" | grep " $name\$" | sha256sum -c \
 && mkdir /opt/blender \
 && tar -xJf "$name" -C /opt/blender --strip-components=1 \
 && rm "$name" \
 && ln -s /opt/blender/blender /usr/local/bin/blender \
 && ! ldd /opt/blender/blender | grep 'not found' \
 && blender -b --factory-startup --version | head -1

ARG MIRROR_GITHUB
ARG MIRROR_PIP
ARG UV
ARG PROXY_PYTHON
ARG MCP
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_PYTHON_PREFERENCE=only-managed UV_NO_CACHE=1
RUN curl -fsSL --retry 3 "${MIRROR_GITHUB}/astral-sh/uv/releases/download/${UV}/uv-x86_64-unknown-linux-gnu.tar.gz" \
        | tar -xz -C /usr/local/bin --strip-components=1 \
 && UV_PYTHON_INSTALL_MIRROR="${MIRROR_GITHUB}/astral-sh/python-build-standalone/releases/download" \
        uv venv --python "${PROXY_PYTHON}" /opt/proxy \
 && uv pip install --python /opt/proxy/bin/python --index-url "${MIRROR_PIP}" "mcp==${MCP}" \
 && /opt/proxy/bin/python -c "import sys, mcp; print('proxy python', sys.version.split()[0])"

# Blender runs the agent's Python as SW_UID; the proxy runs as uid 2000, out of its reach.
ARG SW_UID=1000
RUN useradd -u ${SW_UID} -m -d /home/blender sw-blender && useradd -u 2000 -m -d /home/proxy sw-proxy
