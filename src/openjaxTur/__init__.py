"""openjaxTur: JAX finite-difference solver for compressible Navier-Stokes.

Conservative variables, numerical schemes, spatial discretisation and time stepping.
"""

import os
from importlib.metadata import PackageNotFoundError, version as _distribution_version

# 默认显存设置（必须在导入 jax / 首次创建设备之前设置，jaxlib 在初始化 GPU 时读这些环境变量）：
#   XLA_PYTHON_CLIENT_PREALLOCATE=false  按需分配，不启动就预占一大块（README 推荐值）；
#   XLA_PYTHON_CLIENT_MEM_FRACTION=0.95  BFC 池上限放到可用显存的 95%（默认 75% 会先于真实需求
#                                        撞池上限，10.14M 单块/17.56M 四块在 75% 下 OOM，95% 可跑）。
# 两者一起设：只把 FRACTION 调高而保留预分配时，JAX 启动会按 0.95 一次性预留（12 GiB 卡上直接
# 申请 11.34 GiB 失败）。用户显式设了任一变量就按用户的来；设了新名 XLA_CLIENT_MEM_FRACTION 时
# 不再写旧名（两者同时出现 jaxlib 会报错）。
if not os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"):
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
if (not os.environ.get("XLA_CLIENT_MEM_FRACTION")
        and not os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION")):
    os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.95"

from . import config, fields, schemes, solver

try:
    __version__ = _distribution_version("openjaxTur")
except PackageNotFoundError:      # running from a source tree that is not installed
    __version__ = "1.1.5"

__all__ = ["config", "fields", "schemes", "solver", "__version__"]
