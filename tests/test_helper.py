"""helper 模块的回归测试。

覆盖三类保障：
  1. 转发存根（L8/L9/L11 下的 helper.py）与根实现指向同一份代码；
  2. 两种导入风格都可用：`import helper` 与 `from helper import xxx`；
  3. 已修复缺陷不再复现（多页 PDF 逐页标注、str 路径可用、无 fitz 弃用警告）。

运行方式（在仓库根目录）：
    python -m pytest tests/ -v
或不装 pytest 直接运行：
    python tests/test_helper.py
"""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import helper  # noqa: E402  （需先设置 sys.path）

LAB_DIRS = ("L8", "L9", "L11")
PUBLIC_API = (
    "print_document",
    "draw_bounding_boxes",
    "draw_bounding_boxes_2",
    "create_cropped_chunk_images",
    "get_pdf_page_cached",
    "extract_chunk_image",
    "CHUNK_TYPE_COLORS",
)


# ---------------------------------------------------------------- 测试替身

def make_grounding(page: int, left, top, right, bottom, chunk_type="chunkText"):
    """构造最小 grounding 对象，模拟 ADE 返回结构。"""
    return SimpleNamespace(
        page=page,
        type=chunk_type,
        box=SimpleNamespace(left=left, top=top, right=right, bottom=bottom),
    )


def make_pdf(path: Path, pages: int) -> Path:
    """生成一个指定页数的临时 PDF。"""
    import pymupdf

    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 72), f"PAGE {i + 1}")
    doc.save(str(path))
    doc.close()
    return path


def image_digest(image) -> str:
    import hashlib

    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return hashlib.md5(buffer.getvalue()).hexdigest()


def capture_displayed(module, fn, *args, **kwargs):
    """拦截模块内的 display 调用，返回被展示的对象列表。"""
    captured = []
    original = module.display
    module.display = captured.append
    try:
        fn(*args, **kwargs)
    finally:
        module.display = original
    return captured


# ---------------------------------------------------- 1. 单一实现与存根一致

def test_single_source_of_truth():
    """各 Lab 下的 helper.py 应是转发存根，而非实现副本。"""
    root_size = (REPO_ROOT / "helper.py").stat().st_size

    for lab in LAB_DIRS:
        shim = REPO_ROOT / lab / "helper.py"
        assert shim.is_file(), f"{lab}/helper.py 不存在"

        text = shim.read_text(encoding="utf-8")
        # 存根不应包含实现细节
        assert "def draw_bounding_boxes" not in text, (
            f"{lab}/helper.py 含实现代码，应改为转发存根"
        )
        assert shim.stat().st_size < root_size / 2, (
            f"{lab}/helper.py 体积异常，疑似实现副本"
        )


def test_shim_reexports_full_api():
    """存根须重新导出全部公开接口，且与根实现是同一对象。"""
    import importlib.util

    for lab in LAB_DIRS:
        spec = importlib.util.spec_from_file_location(
            f"_shim_{lab}", REPO_ROOT / lab / "helper.py"
        )
        shim = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(shim)

        for name in PUBLIC_API:
            assert hasattr(shim, name), f"{lab}/helper.py 缺少接口 {name}"

        # 函数体应来自同一份源码文件
        assert (
            shim.draw_bounding_boxes.__code__.co_filename
            == helper.draw_bounding_boxes.__code__.co_filename
        ), f"{lab} 的实现来源与根实现不一致"


def test_lab_dir_import_works(tmp_path=None):
    """从 Lab 目录内启动时，两种导入风格都应可用。"""
    for lab in LAB_DIRS:
        code = (
            "import helper; "
            "from helper import print_document, draw_bounding_boxes_2; "
            "assert callable(helper.print_document); "
            "assert callable(draw_bounding_boxes_2); "
            "print('ok')"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=REPO_ROOT / lab,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, (
            f"{lab} 目录内导入失败：\n{result.stderr}"
        )
        assert "ok" in result.stdout


# -------------------------------------------------------- 2. 缺陷回归

def test_str_path_accepted(tmp_path):
    """回归：draw_bounding_boxes_2 接受 str 路径（曾抛 AttributeError）。"""
    pdf = make_pdf(tmp_path / "one.pdf", 1)
    grounding = {"c1": make_grounding(0, 0.1, 0.1, 0.5, 0.2)}

    result = helper.draw_bounding_boxes_2(
        grounding, str(pdf), base_path=str(tmp_path)
    )

    assert result is not None
    assert (tmp_path / "page_1_annotated.png").is_file()


def test_multipage_pdf_shows_every_grounded_page(tmp_path):
    """回归：多页 PDF 应逐页展示（曾只展示最后一页的未标注原图）。"""
    pdf = make_pdf(tmp_path / "three.pdf", 3)

    # grounding 落在第 1 页与第 3 页
    grounding = {
        "a": make_grounding(0, 0.1, 0.1, 0.6, 0.2),
        "c": make_grounding(2, 0.2, 0.5, 0.8, 0.6, "chunkTable"),
    }
    parse_response = SimpleNamespace(grounding=grounding)

    shown = capture_displayed(
        helper, helper.draw_bounding_boxes, parse_response, pdf
    )
    assert len(shown) == 2, f"期望展示 2 页，实际 {len(shown)} 页"

    # 每张都应带标注框，即与原始页面像素不同
    import pymupdf

    raw_digests = set()
    with pymupdf.open(pdf) as doc:
        from PIL import Image

        for page_num in range(len(doc)):
            pix = doc[page_num].get_pixmap(matrix=pymupdf.Matrix(2, 2))
            raw_digests.add(
                image_digest(
                    Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                )
            )

    for index, image in enumerate(shown):
        assert image_digest(image) not in raw_digests, (
            f"第 {index + 1} 张是未标注的原图，标注框丢失"
        )


def test_no_deprecated_fitz_import():
    """回归：不得再导入已弃用的 fitz（应统一用 pymupdf）。"""
    source = (REPO_ROOT / "helper.py").read_text(encoding="utf-8")
    assert "import fitz" not in source, "helper.py 仍导入已弃用的 fitz"

    result = subprocess.run(
        [sys.executable, "-c", "import helper"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert "fitz" not in result.stderr.lower(), (
        f"导入 helper 触发 fitz 弃用警告：{result.stderr}"
    )


def test_pages_without_grounding_are_skipped(tmp_path):
    """无 grounding 的页面不应产出标注图。"""
    pdf = make_pdf(tmp_path / "three.pdf", 3)
    grounding = {"only": make_grounding(1, 0.1, 0.1, 0.5, 0.3)}  # 仅第 2 页

    helper.draw_bounding_boxes_2(grounding, pdf, base_path=str(tmp_path))

    produced = sorted(p.name for p in tmp_path.glob("page_*_annotated.png"))
    assert produced == ["page_2_annotated.png"], f"实际产出 {produced}"


# -------------------------------------------------------- 3. 核心行为

def test_extract_chunk_image_returns_png(tmp_path):
    """extract_chunk_image 应返回合法 PNG，且裁剪图小于整页图。"""
    pdf = make_pdf(tmp_path / "one.pdf", 1)

    full = helper.extract_chunk_image(pdf, 0)
    crop = helper.extract_chunk_image(pdf, 0, bbox=[0.1, 0.1, 0.4, 0.3])

    assert full[:8] == b"\x89PNG\r\n\x1a\n", "整页结果不是 PNG"
    assert crop[:8] == b"\x89PNG\r\n\x1a\n", "裁剪结果不是 PNG"

    from PIL import Image

    assert Image.open(io.BytesIO(crop)).size < Image.open(io.BytesIO(full)).size


def test_invalid_bbox_falls_back_to_full_page(tmp_path):
    """bbox 非法（长度不为 4）时应回退为整页。"""
    pdf = make_pdf(tmp_path / "one.pdf", 1)

    full = helper.extract_chunk_image(pdf, 0)
    assert helper.extract_chunk_image(pdf, 0, bbox=[0.1, 0.2]) == full
    assert helper.extract_chunk_image(pdf, 0, bbox=[]) == full


def test_print_document_handles_missing_and_unsupported(capsys, tmp_path):
    """缺失文件与不支持的类型都应给出提示而非抛异常。"""
    helper.print_document(tmp_path / "nope.pdf")
    assert "File not found" in capsys.readouterr().out

    odd = tmp_path / "data.xyz"
    odd.write_text("x", encoding="utf-8")
    helper.print_document(odd)
    assert "Unsupported file type" in capsys.readouterr().out


def test_create_cropped_chunk_images_filters_by_page(tmp_path):
    """只应处理落在目标页、且 references 非空的字段。"""
    pdf = make_pdf(tmp_path / "two.pdf", 2)
    parse_result = SimpleNamespace(
        grounding={
            "on_page_0": make_grounding(0, 0.1, 0.1, 0.5, 0.2),
            "on_page_1": make_grounding(1, 0.1, 0.1, 0.5, 0.2),
        }
    )
    metadata = {
        "kept": {"references": ["on_page_0"]},
        "other_page": {"references": ["on_page_1"]},
        "empty_refs": {"references": []},
        "unknown_chunk": {"references": ["does_not_exist"]},
    }

    result = helper.create_cropped_chunk_images(
        parse_result, metadata, pdf, 0, "two"
    )

    assert sorted(result) == ["kept"]
    assert {"crop", "outlined"} == set(result["kept"])


def test_chunk_type_colors_are_valid_rgb():
    """配色表应为合法 RGB 三元组。"""
    for chunk_type, color in helper.CHUNK_TYPE_COLORS.items():
        assert len(color) == 3, f"{chunk_type} 颜色格式错误"
        assert all(0 <= channel <= 255 for channel in color), (
            f"{chunk_type} 颜色越界：{color}"
        )


# -------------------------------------------------------- 独立运行入口

def _run_standalone() -> int:
    """无 pytest 时的极简执行器（支持 tmp_path / capsys 替身）。"""
    import inspect
    import tempfile
    import traceback

    class _Capsys:
        """极简 capsys 替身。"""

        def __init__(self):
            self._buffer = io.StringIO()
            self._original = sys.stdout
            sys.stdout = self._buffer

        def readouterr(self):
            text = self._buffer.getvalue()
            self._buffer.truncate(0)
            self._buffer.seek(0)
            return SimpleNamespace(out=text, err="")

        def close(self):
            sys.stdout = self._original

    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]

    passed, failed = 0, []
    for name, fn in tests:
        params = inspect.signature(fn).parameters
        kwargs, capsys = {}, None
        tmpdir = None

        if "tmp_path" in params:
            tmpdir = tempfile.TemporaryDirectory()
            kwargs["tmp_path"] = Path(tmpdir.name)
        if "capsys" in params:
            capsys = _Capsys()
            kwargs["capsys"] = capsys

        try:
            fn(**kwargs)
            if capsys:
                capsys.close()
            print(f"  PASS  {name}")
            passed += 1
        except Exception:
            if capsys:
                capsys.close()
            print(f"  FAIL  {name}")
            traceback.print_exc()
            failed.append(name)
        finally:
            if tmpdir:
                tmpdir.cleanup()

    total = passed + len(failed)
    print(f"\n{passed}/{total} 通过")
    if failed:
        print("失败：" + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_run_standalone())
