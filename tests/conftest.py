import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))


@pytest.fixture(scope="session")
def rmsn():
    import os

    if os.environ.get("RMSNORM_BACKEND") == "local":  # ./build made by kernel-builder
        from kernels import get_local_kernel

        return get_local_kernel(ROOT)
    import build_local

    return build_local.load_kernel()
