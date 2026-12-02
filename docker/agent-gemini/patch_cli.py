"""Patch a temporary copy of @google/gemini-cli in the container so --approval-mode yolo
does not refuse non-interactive shell commands inside the isolated Docker sandbox.

Usage:
    python3 patch_cli.py /opt/node/lib/node_modules/@google/gemini-cli /tmp/sw4-gemini-cli"""
import shutil, sys
from pathlib import Path

PATCHES = {
    "hasTaintedOrBuildFileRisk": ("  hasTaintedOrBuildFileRisk() {\n",
                                  ' if (this.context.config.getApprovalMode() === "yolo") { return false; } /* sw4 */\n'),
    "checkShellCommand": ("async checkShellCommand(toolName, command, ruleDecision, serverName, dir_path, allowRedirection, rule, "
                          "toolAnnotations, subagent, hasTopLevelHeuristicDowngrade = false) {",
                          ' if (this.approvalMode === "yolo" && ruleDecision !== "deny") { return { decision: ruleDecision, rule }; } /* sw4 */'),
}


def main(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=True)
    done = {k: 0 for k in PATCHES}
    for f in sorted((dst / "bundle").glob("*.js")):
        s = t = f.read_text(encoding="utf-8")
        for k, (anchor, add) in PATCHES.items():
            n = s.count(anchor)
            if n > 1:
                sys.exit(f"patch_cli: {f.name} has the {k} anchor {n} times")
            if n:
                s = s.replace(anchor, anchor + add); done[k] += 1
        if s != t:
            f.write_text(s, encoding="utf-8")
    if not all(done.values()):
        sys.exit(f"patch_cli: anchor not found (a new Gemini CLI?) {done}")
    conseca = dst / "bundle" / "policies" / "conseca.toml"
    if conseca.exists():
        conseca.unlink()
    print(f"patch_cli: patched chunks {done}", file=sys.stderr)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
