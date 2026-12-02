"""python -m scenewright.proxy serve | server | finalize [args]"""

import sys


def main() -> None:
    cmd, argv = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if cmd == "serve":
        from scenewright.proxy.serve import main as run
    elif cmd == "server":
        from scenewright.proxy.server import main as run
    elif cmd == "finalize":
        from scenewright.proxy.serve import finalize as run
    else:
        sys.exit(f"usage: python -m scenewright.proxy serve|server|finalize [args] (got {cmd!r})")
    run(argv)


main()
