"""转发存根（forwarding shim）—— 真正的实现位于仓库根目录的 helper.py。

存在意义：让本 Lab 目录可独立运行。无论 Jupyter 从仓库根目录还是从本目录
启动，`import helper` 与 `from helper import xxx` 都能拿到同一份实现，
从而避免在多个目录里维护重复代码。

请勿在本文件中添加业务逻辑；要修改工具函数，请编辑仓库根目录的 helper.py。
"""

import importlib.util as _importlib_util
import sys as _sys
from pathlib import Path as _Path

# 本文件位于 <repo>/<Lab>/helper.py，故根目录是上一级
_REPO_ROOT = _Path(__file__).resolve().parent.parent
_IMPL_PATH = _REPO_ROOT / "helper.py"

if not _IMPL_PATH.is_file():
    raise ImportError(
        f"未找到 helper 实现：{_IMPL_PATH}。"
        "请确认仓库结构完整（本文件应位于 <repo>/<Lab>/helper.py）。"
    )

# 便于 notebook 中导入其他根级模块
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

# 用显式文件路径加载：根实现同样叫 helper.py，直接 `import helper`
# 会在 sys.modules 中命中本存根自身，导致循环导入。
_spec = _importlib_util.spec_from_file_location("_doc_ai_helper_impl", _IMPL_PATH)
_impl = _importlib_util.module_from_spec(_spec)
_sys.modules[_spec.name] = _impl
_spec.loader.exec_module(_impl)

# 显式重新导出公开接口，使 `from helper import xxx` 正常工作
CHUNK_TYPE_COLORS = _impl.CHUNK_TYPE_COLORS
print_document = _impl.print_document
draw_bounding_boxes = _impl.draw_bounding_boxes
draw_bounding_boxes_2 = _impl.draw_bounding_boxes_2
create_cropped_chunk_images = _impl.create_cropped_chunk_images
get_pdf_page_cached = _impl.get_pdf_page_cached
extract_chunk_image = _impl.extract_chunk_image

__all__ = list(_impl.__all__)


def __getattr__(name):
    """兜底透传：让上面未显式列出的属性也能通过本存根访问（PEP 562）。"""
    try:
        return getattr(_impl, name)
    except AttributeError as exc:
        raise AttributeError(f"module 'helper' has no attribute {name!r}") from exc


def __dir__():
    return sorted(set(__all__) | set(dir(_impl)))
