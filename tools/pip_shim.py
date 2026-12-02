"""Run pip with a sandbox-friendly temporary-directory implementation.

The DSH Windows sandbox denies writes inside directories created by
``tempfile.mkdtemp`` but allows directories created with a plain ``os.mkdir``.
pip unpacks wheels into ``mkdtemp`` directories, so installation fails with
``PermissionError`` even though the workspace itself is writable.

This shim patches ``tempfile.mkdtemp`` before pip starts. Usage:

    python pip_shim.py install --target <dir> <package>
"""

from __future__ import annotations

import os
import sys
import tempfile
import uuid


def _mkdtemp(suffix: str | None = None, prefix: str | None = None, dir: str | None = None) -> str:
    base = dir or tempfile.gettempdir()
    while True:
        name = (prefix or "tmp") + uuid.uuid4().hex[:12] + (suffix or "")
        path = os.path.join(base, name)
        try:
            os.mkdir(path)
        except FileExistsError:
            continue
        return path


tempfile.mkdtemp = _mkdtemp  # type: ignore[assignment]

from pip._internal.cli.main import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
