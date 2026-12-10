# Copyright (c) 2025 Materials Modelling Lab, The University of Tokyo
# SPDX-License-Identifier: Apache-2.0

import ctypes
import sys
from collections.abc import Iterator
from ctypes.util import find_library
from importlib import import_module, metadata
from itertools import chain

from . import arbol_kd as _core


def _pip_libraries(name: str) -> Iterator[str]:
    try:
        distribution = metadata.distribution("tbb")
    except metadata.PackageNotFoundError:
        return
    for file in distribution.files or ():
        if file.name == name:
            yield str(distribution.locate_file(file))


def _load_tbb() -> ctypes.CDLL | None:
    minimum = getattr(_core, "_tbb_interface", None)
    if minimum is None:
        return None

    name = "libtbb.12.dylib" if sys.platform == "darwin" else "libtbb.so.12"
    # Probe locally so an incompatible library does not enter the global namespace.
    for path in chain((name, find_library("tbb")), _pip_libraries(name)):
        if path is None:
            continue
        try:
            library = ctypes.CDLL(path)
            version = library.TBB_runtime_interface_version
            version.argtypes = []
            version.restype = ctypes.c_int
            if version() < minimum:
                continue
            library = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            backend = import_module("._tbb_backend", __package__)
        except (AttributeError, ImportError, OSError):
            continue
        _core._set_tbb_backend(backend.executor)
        return library
    return None


_tbb_library = _load_tbb()


def is_available() -> bool:
    """Return whether the oneTBB backend is active in this process."""
    return _tbb_library is not None
