# scenewright-agent-claude: scenewright-agent plus Claude Code CLI.
# Build with: docker/build.sh agent-claude
ARG BASE_IMAGE=scenewright-agent:latest
FROM ${BASE_IMAGE}
ARG MIRROR_NPM
ARG CLAUDE_CODE
# the package links its platform binary in an install script, which this npm runs only when allowed
RUN npm install -g --registry "${MIRROR_NPM}" --no-fund --no-audit --allow-scripts=@anthropic-ai/claude-code \
        "@anthropic-ai/claude-code@${CLAUDE_CODE}" \
 && DISABLE_AUTOUPDATER=1 claude --version
