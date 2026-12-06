"""Windows Conda 环境动态链接库路径自适应引导（兼容未执行 conda activate 直接调用 python.exe 的场景）."""

from __future__ import annotations

import os
from pathlib import Path
import sys

_DLL_HANDLES = []
_INITIALIZED = False


def ensure_windows_conda_dlls() -> None:
    """在 Windows 下将当前 Python 环境的 Library\\bin 等目录注入 PATH 与 DLL 搜索目录，消除 BLAS/GDAL 0xc06d007f 异常."""
    global _INITIALIZED
    if _INITIALIZED or sys.platform != "win32":
        return
    _INITIALIZED = True

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    prefix = Path(sys.prefix)
    candidate_dirs = [
        prefix / "Library" / "bin",
        prefix / "Library" / "mingw-w64" / "bin",
        prefix / "Library" / "usr" / "bin",
        prefix / "Scripts",
        prefix / "bin",
    ]
    existing_path = os.environ.get("PATH", "")
    path_lower = existing_path.lower()
    prepend_parts = []

    for d in candidate_dirs:
        if d.is_dir():
            d_str = str(d)
            if d_str.lower() not in path_lower:
                prepend_parts.append(d_str)
            if hasattr(os, "add_dll_directory"):
                try:
                    _DLL_HANDLES.append(os.add_dll_directory(d_str))
                except OSError:
                    pass

    if prepend_parts:
        os.environ["PATH"] = os.pathsep.join(prepend_parts + ([existing_path] if existing_path else []))
