#!/usr/bin/env bash
# Build one image into the local Docker:
#
#   docker/build.sh blender | agent | agent-claude | agent-gemini      -> scenewright-<image>:latest
#
# Build args come from versions.toml: [base], [mirrors] as MIRROR_<KEY>, and the image's own section, keys upper-cased;
# for blender also SW_UID, the uid Blender and the agent run as (1000 as root, else yours). Build agent before
# agent-claude / agent-gemini (they start from it). SW_BUILD_PROXY=http://host:port routes the build's downloads
# through an HTTP proxy on this machine (the build then runs on the host network).
set -euo pipefail

image=${1:?usage: docker/build.sh blender|agent|agent-claude|agent-gemini}
root=$(cd "$(dirname "$0")/.." && pwd)

toml() {  # toml FILE <section>...: KEY=value lines from those sections
    local file=$1; shift
    awk -v want=" $* " '
        /^\[/ { sec = substr($0, 2, index($0, "]") - 2); next }
        index(want, " " sec " ") && /^[a-z0-9_]+ *=/ {
            key = $0; sub(/ *=.*/, "", key)
            val = $0; sub(/^[^=]*= *"/, "", val); sub(/".*/, "", val)
            print (sec == "mirrors" ? "MIRROR_" : "") toupper(key) "=" val
        }' "$file"
}

args=()
while IFS= read -r kv; do args+=(--build-arg "$kv"); done < <(toml "$root/versions.toml" base mirrors "$image")
# SW_MIRRORS=FILE (e.g. docker/mirrors.cn.toml): its [mirrors] override versions.toml's (later --build-arg wins), and its
# hosts go into the no-proxy list so that only the rest (GitHub, ffmpeg) goes through SW_BUILD_PROXY
if [[ -n ${SW_MIRRORS:-} ]]; then
    hosts=()
    while IFS= read -r kv; do
        args+=(--build-arg "$kv"); h=${kv#*=}; h=${h#*://}; hosts+=("${h%%/*}")
    done < <(toml "$SW_MIRRORS" mirrors)
    SW_BUILD_NO_PROXY=$(IFS=,; echo "${SW_BUILD_NO_PROXY:+$SW_BUILD_NO_PROXY,}${hosts[*]}")
fi
[[ $image == blender ]] && args+=(--build-arg "SW_UID=$( (( $(id -u) == 0 )) && echo 1000 || id -u)")
if [[ -n ${SW_BUILD_PROXY:-} ]]; then
    args+=(--network host --build-arg "http_proxy=$SW_BUILD_PROXY" --build-arg "https_proxy=$SW_BUILD_PROXY"
           --build-arg "no_proxy=${SW_BUILD_NO_PROXY:-}")
fi

DOCKER_BUILDKIT=1 docker build "${args[@]}" --label sw.project=scenewright -t "scenewright-$image:latest" "$root/docker/$image"
docker image ls "scenewright-$image:latest"
