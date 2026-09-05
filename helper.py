"""文档可视化工具集 —— 全仓库唯一实现。

各 Lab 目录（L8/L9/L11）下的 helper.py 是转发存根（forwarding shim），
仅负责把本模块的公开接口重新导出，因此无论从仓库根目录还是从某个 Lab
目录启动 Jupyter，`import helper` 与 `from helper import xxx` 都能工作，
而实现只存在于本文件一处。

公开接口
    print_document                在 notebook 中内联展示 PDF / 图片
    draw_bounding_boxes           展示带 grounding 标注框的页面
    draw_bounding_boxes_2         同上，并把标注图落盘
    create_cropped_chunk_images   按抽取字段裁剪 chunk 区域
    get_pdf_page_cached           带缓存的 PDF 页面渲染
    extract_chunk_image           按归一化 bbox 裁剪并返回 PNG 字节
    CHUNK_TYPE_COLORS             chunk 类型 → RGB 配色表

坐标约定
    grounding.box 的 left/top/right/bottom 均为 **归一化坐标**（0–1），
    本模块负责换算为像素；extract_chunk_image 的 bbox 参数同样是归一化值。

代码来源
    边界框可视化改编自 LandingAI 官方示例：
    - https://docs.landing.ai/ade/ade-python#visualize-parsed-chunks:-draw-bounding-boxes
    - https://github.com/landing-ai/ade-helper-scripts
"""

from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pymupdf
from IPython.display import IFrame, display
from IPython.display import Image as DisplayImage
from PIL import Image as PILImage
from PIL import ImageDraw

__all__ = [
    "CHUNK_TYPE_COLORS",
    "print_document",
    "draw_bounding_boxes",
    "draw_bounding_boxes_2",
    "create_cropped_chunk_images",
    "get_pdf_page_cached",
    "extract_chunk_image",
]

# --------------------------------------------------------------------------
# 常量
# --------------------------------------------------------------------------

#: chunk 类型 → RGB 描边颜色。未知类型回退为灰色。
CHUNK_TYPE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "chunkText": (40, 167, 69),         # 绿
    "chunkTable": (0, 123, 255),        # 蓝
    "chunkMarginalia": (111, 66, 193),  # 紫
    "chunkFigure": (255, 0, 255),       # 洋红
    "chunkLogo": (144, 238, 144),       # 浅绿
    "chunkCard": (255, 165, 0),         # 橙
    "chunkAttestation": (0, 255, 255),  # 青
    "chunkScanCode": (255, 193, 7),     # 黄
    "chunkForm": (220, 20, 60),         # 红
    "tableCell": (173, 216, 230),       # 浅蓝
    "table": (70, 130, 180),            # 钢蓝
}

_DEFAULT_COLOR: Tuple[int, int, int] = (128, 128, 128)
_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})
_PDF_RENDER_SCALE = 2  # PDF 转位图的放大倍数

PathLike = Union[str, Path]


# --------------------------------------------------------------------------
# 内部工具
# --------------------------------------------------------------------------

def _render_pdf_page(pdf: "pymupdf.Document", page_num: int) -> PILImage.Image:
    """把 PDF 的指定页渲染为 PIL 图像（放大 _PDF_RENDER_SCALE 倍）。"""
    page = pdf[page_num]
    pix = page.get_pixmap(matrix=pymupdf.Matrix(_PDF_RENDER_SCALE, _PDF_RENDER_SCALE))
    return PILImage.frombytes("RGB", [pix.width, pix.height], pix.samples)


def _load_image(path: Path) -> PILImage.Image:
    """加载图片文件并统一为 RGB 模式。"""
    img = PILImage.open(path)
    return img if img.mode == "RGB" else img.convert("RGB")


def _to_pixels(box: Any, width: int, height: int) -> Tuple[int, int, int, int]:
    """归一化 box（0–1）→ 像素坐标 (x1, y1, x2, y2)。"""
    return (
        int(box.left * width),
        int(box.top * height),
        int(box.right * width),
        int(box.bottom * height),
    )


def _draw_labeled_box(
    draw: "ImageDraw.ImageDraw",
    xy: Tuple[int, int, int, int],
    label: str,
    color: Tuple[int, int, int],
    *,
    outline_width: int = 3,
    char_width: int = 8,
    label_height: int = 20,
    text_pad: int = 2,
) -> None:
    """绘制一个带文字标签的矩形框（标签贴在框的左上角外侧）。"""
    x1, y1, x2, y2 = xy
    draw.rectangle([x1, y1, x2, y2], outline=color, width=outline_width)

    label_y = max(0, y1 - label_height)
    draw.rectangle([x1, label_y, x1 + len(label) * char_width, y1], fill=color)
    draw.text((x1 + text_pad, label_y + text_pad), label, fill=(255, 255, 255))


def _annotate_groundings(
    image: PILImage.Image,
    groundings: Dict[str, Any],
    page_num: int = 0,
) -> Tuple[PILImage.Image, int]:
    """在图像副本上绘制属于 page_num 的所有 grounding 框。

    Returns:
        (标注后的图像, 实际绘制的框数)
    """
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    width, height = annotated.size

    drawn = 0
    for gid, grounding in groundings.items():
        if grounding.page != page_num:
            continue
        drawn += 1
        _draw_labeled_box(
            draw,
            _to_pixels(grounding.box, width, height),
            f"{grounding.type}:{gid}",
            CHUNK_TYPE_COLORS.get(grounding.type, _DEFAULT_COLOR),
        )
    return annotated, drawn


# --------------------------------------------------------------------------
# 公开接口
# --------------------------------------------------------------------------

def print_document(file_path: PathLike) -> None:
    """在 notebook 中内联展示 PDF 或图片。

    Args:
        file_path: 文档路径；支持 .pdf / .png / .jpg / .jpeg。
    """
    path = Path(file_path)

    if not path.exists():
        print(f"File not found: {file_path}")
        return

    suffix = path.suffix.lower()
    if suffix in _IMAGE_SUFFIXES:
        display(DisplayImage(filename=str(path)))
    elif suffix == ".pdf":
        display(IFrame(src=str(path), width=800, height=600))
    else:
        print(f"Unsupported file type: {path.suffix}")


def draw_bounding_boxes(parse_response: Any, document_path: PathLike) -> None:
    """展示带 grounding 标注框的文档页面（不落盘）。

    多页 PDF 会逐页展示所有含 grounding 的页面。

    Args:
        parse_response: ADE ParseResponse，需含 `.grounding`。
        document_path: 原始 PDF 或图片路径。
    """
    path = Path(document_path)
    groundings = parse_response.grounding

    if path.suffix.lower() == ".pdf":
        with pymupdf.open(path) as pdf:
            for page_num in range(len(pdf)):
                annotated, drawn = _annotate_groundings(
                    _render_pdf_page(pdf, page_num), groundings, page_num
                )
                if drawn:
                    display(annotated)
    else:
        annotated, _ = _annotate_groundings(_load_image(path), groundings)
        display(annotated)


def draw_bounding_boxes_2(
    groundings: Dict[str, Any],
    document_path: PathLike,
    base_path: PathLike = ".",
) -> Optional[PILImage.Image]:
    """绘制 grounding 标注框并把结果保存到 base_path。

    仅保存含至少一个 grounding 的页面，文件名为 ``page_<n>_annotated.png``
    （单张图片输入时为 ``page_annotated.png``）。

    Args:
        groundings: chunk_id → grounding 对象。
        document_path: 原始 PDF 或图片路径。
        base_path: 标注图输出目录，需已存在。

    Returns:
        最后一张被保存的标注图；没有任何 grounding 命中时返回 None。
    """
    path = Path(document_path)
    out_dir = Path(base_path)
    last: Optional[PILImage.Image] = None

    if path.suffix.lower() == ".pdf":
        with pymupdf.open(path) as pdf:
            for page_num in range(len(pdf)):
                annotated, drawn = _annotate_groundings(
                    _render_pdf_page(pdf, page_num), groundings, page_num
                )
                if not drawn:
                    continue
                out_file = out_dir / f"page_{page_num + 1}_annotated.png"
                annotated.save(out_file)
                print(f"Annotated image saved to: {out_file}")
                last = annotated
    else:
        annotated, _ = _annotate_groundings(_load_image(path), groundings)
        out_file = out_dir / "page_annotated.png"
        annotated.save(out_file)
        print(f"Annotated image saved to: {out_file}")
        last = annotated

    return last


def create_cropped_chunk_images(
    parse_result: Any,
    extraction_metadata: Dict[str, Any],
    document_path: PathLike,
    first_page: int,
    doc_name: str,
) -> Dict[str, Dict[str, PILImage.Image]]:
    """为每个抽取字段生成「区域裁剪图」与「整页高亮图」。

    用于人工复核界面：裁剪图给出字段特写，高亮图给出该字段在整页中的位置。

    Args:
        parse_result: ADE ParseResponse，需含 `.grounding`。
        extraction_metadata: 字段名 → {"references": [chunk_id, ...]}。
        document_path: 原始 PDF 路径。
        first_page: 目标页码（0 起）；仅处理落在该页的字段。
        doc_name: 保留参数，当前未参与计算（维持向后兼容）。

    Returns:
        字段名 → {"crop": 裁剪图, "outlined": 整页高亮图}。
    """
    padding = 10
    highlight_color = (231, 76, 60)  # 红

    with pymupdf.open(Path(document_path)) as pdf:
        full_page = _render_pdf_page(pdf, first_page)

    width, height = full_page.size
    field_images: Dict[str, Dict[str, PILImage.Image]] = {}

    for field_name, metadata in extraction_metadata.items():
        references = metadata.get("references") or []
        if not references:
            continue

        chunk_id = references[0]
        grounding = parse_result.grounding.get(chunk_id)
        if grounding is None or grounding.page != first_page:
            continue

        x1, y1, x2, y2 = _to_pixels(grounding.box, width, height)

        # 裁剪图：向外扩一点边距，便于看清上下文
        crop = full_page.crop((
            max(0, x1 - padding),
            max(0, y1 - padding),
            min(width, x2 + padding),
            min(height, y2 + padding),
        ))

        # 整页高亮图：仅标出当前字段
        outlined = full_page.copy()
        _draw_labeled_box(
            ImageDraw.Draw(outlined),
            (x1, y1, x2, y2),
            field_name,
            highlight_color,
            outline_width=5,
            char_width=10,
            label_height=25,
            text_pad=5,
        )

        field_images[field_name] = {"crop": crop, "outlined": outlined}

    return field_images


@lru_cache(maxsize=20)
def get_pdf_page_cached(
    pdf_path_str: str,
    page_num: int,
    dpi: int = 150,
) -> Tuple[PILImage.Image, float, float]:
    """渲染 PDF 页面并缓存结果，避免重复读取同一页。

    Args:
        pdf_path_str: PDF 路径字符串（必须可哈希，故不接受 Path）。
        page_num: 页码（0 起）。
        dpi: 渲染分辨率。

    Returns:
        (页面图像, PDF 页宽, PDF 页高)；后两者单位为 PDF point。
    """
    with pymupdf.open(pdf_path_str) as pdf:
        page = pdf[page_num]
        pix = page.get_pixmap(dpi=dpi)
        img = PILImage.frombytes("RGB", [pix.width, pix.height], pix.samples)
        return img, page.rect.width, page.rect.height


def extract_chunk_image(
    pdf_path: PathLike,
    page_num: int,
    bbox: Optional[List[float]] = None,
    highlight: bool = True,
    padding: int = 10,
) -> Optional[bytes]:
    """按归一化 bbox 裁剪 PDF 区域，返回 PNG 字节。

    Args:
        pdf_path: PDF 路径。
        page_num: 页码（0 起）。
        bbox: 归一化坐标 [x0, y0, x1, y1]（0–1）；为 None 或长度不为 4 时返回整页。
        highlight: 是否在裁剪图内缘描红框。
        padding: 裁剪时向外扩展的像素数。

    Returns:
        PNG 字节；页面渲染失败时返回 None。
    """
    img, page_width, page_height = get_pdf_page_cached(str(pdf_path), page_num)
    if img is None:
        return None

    if not bbox or len(bbox) != 4:
        return _to_png_bytes(img)

    # 归一化 → PDF point → 图像像素
    scale_x = img.width / page_width
    scale_y = img.height / page_height
    norm_x0, norm_y0, norm_x1, norm_y1 = bbox

    chunk = img.crop((
        max(0, int(norm_x0 * page_width * scale_x) - padding),
        max(0, int(norm_y0 * page_height * scale_y) - padding),
        min(img.width, int(norm_x1 * page_width * scale_x) + padding),
        min(img.height, int(norm_y1 * page_height * scale_y) + padding),
    ))

    if highlight:
        ImageDraw.Draw(chunk).rectangle(
            [padding, padding, chunk.width - padding - 1, chunk.height - padding - 1],
            outline="red",
            width=3,
        )

    return _to_png_bytes(chunk)


def _to_png_bytes(image: PILImage.Image) -> bytes:
    """PIL 图像 → PNG 字节。"""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
