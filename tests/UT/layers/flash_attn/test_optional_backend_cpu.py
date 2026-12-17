"""Optional Triton import fallback must fail clearly without touching a device."""

import importlib
from unittest.mock import patch

import pytest


class _WarningRecorder:
    def __init__(self):
        self.messages = []

    def warning(self, msg, *args, **kwargs):
        self.messages.append(msg % args if args else msg)


def test_missing_triton_exposes_actionable_public_fallback():
    package = importlib.import_module("mindiesd.layers.flash_attn")
    triton_utils = importlib.import_module("mindiesd.layers.triton_utils")
    logs = importlib.import_module("mindiesd.utils.logs.logging")
    recorder = _WarningRecorder()
    triton_patch = patch.object(triton_utils, "_HAS_TRITON", False)
    logger_patch = patch.object(logs, "logger", recorder)
    try:
        with triton_patch, logger_patch:
            importlib.reload(package)
            messages = recorder.messages
            assert any("Triton-Ascend" in message for message in messages), messages
            with pytest.raises(RuntimeError, match="requires Triton-Ascend"):
                package.SparseLinearAttention()
    finally:
        importlib.reload(package)
