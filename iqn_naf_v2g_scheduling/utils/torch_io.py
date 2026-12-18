"""torch.save / torch.load wrappers that survive non-ASCII paths on Windows.

`torch.save(obj, path)` hands the path string to a C++ zip writer that opens a
narrow-character `std::ofstream`. On Windows a path containing CJK characters
(e.g. anything under `D:\\永久文件\\...`) then fails with the misleading

    RuntimeError: Parent directory ... does not exist.

Passing an already-opened Python file object instead routes the write through
the standard library, which handles Unicode paths natively. All agents must
use these helpers rather than calling `torch.save` directly.
"""
from __future__ import annotations

import os


def save_torch(obj, path: str) -> None:
    import torch
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fh:
        torch.save(obj, fh)


def load_torch(path: str, map_location=None, weights_only: bool = False):
    import torch
    with open(path, "rb") as fh:
        return torch.load(fh, map_location=map_location, weights_only=weights_only)
