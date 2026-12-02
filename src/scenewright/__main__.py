"""python -m scenewright run TASK --harness H --model M --gpu G     one agent run (see README)
python -m scenewright network [ensure | status | remove]           the egress network of the runs"""

import importlib
import sys

COMMANDS = {"run": "scenewright.runner", "network": "scenewright.network"}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(__doc__)
    importlib.import_module(COMMANDS[sys.argv[1]]).main(sys.argv[2:])


main()
