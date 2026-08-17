"""Keep real pre-0.6 NVRx usable with current Megatron Core imports."""

from __future__ import annotations

import importlib
import importlib.metadata
import sys
from typing import Any

from packaging.version import Version


_ASYNC_CHECKPOINT_MODULES = (
    "nvidia_resiliency_ext.checkpointing.async_ckpt.core",
    "nvidia_resiliency_ext.checkpointing.async_ckpt.cached_metadata_filesystem_reader",
    "nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async",
    "nvidia_resiliency_ext.checkpointing.async_ckpt.state_dict_saver",
)


def prepare_nvrx_synchronous_checkpoint_compatibility() -> dict[str, Any]:
    """Expose installed NVRx metadata and disable only unsupported async saves.

    Noctua2's glibc baseline requires the real source-built NVRx 0.4 release.
    Current Megatron Core expects the package version attribute during import;
    it can still use NVRx in-process APIs while selecting its normal
    synchronous checkpoint path when the incompatible async modules are hidden.
    """

    nvrx = importlib.import_module("nvidia_resiliency_ext")
    if not hasattr(nvrx, "__version__"):
        try:
            nvrx.__version__ = importlib.metadata.version("nvidia-resiliency-ext")
        except importlib.metadata.PackageNotFoundError:
            nvrx.__version__ = importlib.metadata.version("nvidia_resiliency_ext")
    version = str(nvrx.__version__)
    inprocess = importlib.import_module("nvidia_resiliency_ext.inprocess")
    async_checkpointing_disabled = Version(version) < Version("0.6.0")
    if async_checkpointing_disabled:
        for module_name in _ASYNC_CHECKPOINT_MODULES:
            sys.modules[module_name] = None
    return {
        "version": version,
        "inprocess_import": str(getattr(inprocess, "__file__", "")),
        "async_checkpointing_disabled": async_checkpointing_disabled,
    }
