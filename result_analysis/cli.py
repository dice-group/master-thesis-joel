"""Small shared argument contract for independently runnable CPU analyses."""
import argparse
import json
from pathlib import Path

from .evidence import Evidence


def module_main(run, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--inputs", type=Path, required=True, help="prepared, hash-bound evidence directory")
    parser.add_argument("--output", type=Path, required=True, help="fresh output directory; never overwritten")
    args = parser.parse_args()
    result = run(Evidence(args.inputs), args.output)
    print(json.dumps(result, indent=2, allow_nan=False))
