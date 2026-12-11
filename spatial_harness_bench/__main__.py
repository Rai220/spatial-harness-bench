"""Common entry point for the existing Spatial Harness Bench runners."""

from __future__ import annotations

import argparse
from runpy import run_module
import sys
from collections.abc import Sequence

_FAMILIES = (
    "adnd_expedition",
    "adnd_memory",
    "adnd_route",
    "arcade_clips",
    "ascii_recall",
    "building",
    "engineering_geometry",
    "maze",
    "measurement",
    "paperfold",
    "print3d",
    "svg_recall",
    "svg_scenes",
    "time_sense",
)
_PACKAGE = "spatial_harness_bench"


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog=f"python -m {_PACKAGE}",
        usage="%(prog)s {run|FAMILY} [ARGS ...]",
        description=__doc__,
        epilog="Use run --help for suite options. Families: " + ", ".join(_FAMILIES) + ". Use FAMILY --help for runner options.",
    )
    if not args or args[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    family, *tail = args
    if family == "run":
        from . import suite
        return suite.main(tail)
    if family not in _FAMILIES:
        parser.error(f"unknown benchmark family: {family!r}")

    module = f"{_PACKAGE}.{family}"
    original_argv = sys.argv
    sys.argv = [module, *tail]
    try:
        # Preserve the family's own argparse handling and SystemExit status,
        # including anything it receives after an argument separator.
        run_module(module, run_name="__main__", alter_sys=True)
    finally:
        sys.argv = original_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
