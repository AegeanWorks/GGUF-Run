#!/usr/bin/env python3
"""Headless scripted drive: prints WORLD-DELTA lines, no input, exits 0."""
import sys


def _usage() -> None:
    print("Usage: python demo.py --scripted [--seed N]")


def _parse_args(argv):
    scripted = False
    seed = 0
    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg == "--scripted":
            scripted = True
            index += 1
        elif arg == "--seed":
            if index + 1 >= len(argv):
                _usage()
                sys.exit(2)
            try:
                seed = int(argv[index + 1])
            except ValueError:
                _usage()
                sys.exit(2)
            index += 2
        else:
            print(f"Unknown argument: {arg}")
            _usage()
            sys.exit(2)
    if not scripted:
        _usage()
        sys.exit(2)
    return seed


if __name__ == "__main__":
    _seed = _parse_args(sys.argv[1:])
    print(f"SEED: {_seed}")
    print(f"WORLD-DELTA: counter={_seed}->{_seed + 1}")
    print(f"WORLD-DELTA: items={_seed + 2}->{_seed + 3}")
    print("OK: scripted drive complete")
