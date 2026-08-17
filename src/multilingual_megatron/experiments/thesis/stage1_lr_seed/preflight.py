"""Fail-closed loader for the recovered Stage-1 A100 preflight controller.

The readable controller source was lost during a confirmed login-node Lustre
write failure on 2026-08-15. Its original CPython 3.12 bytecode was retained
locally, copied beside this loader, and verified before execution. This shim
does not recreate or alter the frozen scientific design; it preserves the
already-exercised controller until a source-level recovery is available.

The Torch DCP flag only activates an opt-in validation wrapper in the local
Bridge runner. It is never consulted by a training path.
"""

from __future__ import annotations

import hashlib
import os
import sys
from importlib.machinery import SourcelessFileLoader
from pathlib import Path

_IMPLEMENTATION = Path(__file__).with_name("_preflight_impl.cpython-312.pyc")
_IMPLEMENTATION_SHA256 = "3958b052e3ea06f05b2fb3d79e0c1c4462db7dd6162707920b75830a43de3281"

if not _IMPLEMENTATION.is_file():
    raise RuntimeError(f"recovered preflight implementation is missing: {_IMPLEMENTATION}")
if hashlib.sha256(_IMPLEMENTATION.read_bytes()).hexdigest() != _IMPLEMENTATION_SHA256:
    raise RuntimeError("recovered preflight implementation checksum mismatch")

# The runner installs the wrapper only for --per-language-validation-spec.
os.environ.setdefault("PROOF_ENABLE_TORCH_DCP_NO_DIST_COMPAT", "1")
_EXECUTED_AS_MAIN = __name__ == "__main__"
_CANONICAL_MODULE_NAME = (
    "multilingual_megatron.experiments.thesis.stage1_lr_seed.preflight"
)
_RUNTIME_MODULE = sys.modules[__name__]
if _EXECUTED_AS_MAIN:
    # The sourceless implementation has its own main-module branch.  Give it
    # the canonical import name so the adapter is installed before this loader
    # explicitly enters the controller CLI.
    _RUNTIME_MODULE.__name__ = _CANONICAL_MODULE_NAME
    sys.modules[_CANONICAL_MODULE_NAME] = _RUNTIME_MODULE
SourcelessFileLoader(
    _CANONICAL_MODULE_NAME if _EXECUTED_AS_MAIN else __name__,
    str(_IMPLEMENTATION),
).exec_module(_RUNTIME_MODULE)

# The adapter is inert for the original one-rank runtime. The explicit
# two-rank contract is used only for the authorized 40 GB A100 TP=2 route.
from multilingual_megatron.experiments.thesis.stage1_lr_seed.a100_tp2 import (
    install_preflight_adapter,
)

install_preflight_adapter(_RUNTIME_MODULE)

if _EXECUTED_AS_MAIN:
    raise SystemExit(main())
