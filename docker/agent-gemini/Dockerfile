# scenewright-agent-gemini: scenewright-agent plus Gemini CLI.
# Build with: docker/build.sh agent-gemini
ARG BASE_IMAGE=scenewright-agent:latest
FROM ${BASE_IMAGE}
ARG MIRROR_NPM
ARG GEMINI_CLI
RUN npm install -g --registry "${MIRROR_NPM}" --no-fund --no-audit "@google/gemini-cli@${GEMINI_CLI}" \
 && gemini --version
