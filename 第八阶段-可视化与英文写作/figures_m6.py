"""M6 阶段厨房优化前后检测框对比图生成与技术路线图提取脚本。

数据放置路径：
    - 80 张厨房实拍测试图像：`<项目根目录>/数据集/厨房四类_训练就绪版/images/test/`
    - 原版与优化版 YOLOv10n 厨房终测预测记录：
      `<项目根目录>/第七阶段-优化与失败归因/kitchen/yolov10n/predictions.json`
      `<项目根目录>/第七阶段-优化与失败归因/kitchen/scale075/predictions.json`
    - 第二阶段双图备份文档：
      `<项目根目录>/第二阶段-文献阅读与技术路线/双图终审前备份_20261127_145634.docx`

结果输出路径：
    - 优化前后同图检测框对比图：`<本脚本目录>/figures/kitchen_before_after.png`
    - 第二阶段内嵌原图提取：`<本脚本目录>/figures/stage2_image1.png`、`stage2_image2.png`

参考说明：
    - 配色与防遮挡标签排版逻辑沿用本仓库 `第七阶段-优化与失败归因/figures_m5.py`；
    - 本脚本仅读取已归档的终测 JSON，不调用任何模型推理或重新训练。
"""

import json
import zipfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"d:\大三上内容\机器学习实验\期末项目")
DATA = ROOT / "数据集" / "厨房四类_训练就绪版"
S2 = ROOT / "第二阶段-文献阅读与技术路线"
S7 = ROOT / "第七阶段-优化与失败归因"
OUT_DIR = Path(__file__).resolve().parent / "figures"

CLS_SHORT = ["蜈蚣", "蟑螂", "鼠", "蛇"]


def read_json(path: Path) -> list[dict]:
    """读取 UTF-8 编码的 JSON 预测结果文件。

    参数:
        path: JSON 文件路径。
    返回:
        解析后的列表数据，每条记录包含 id、hw、gt 与 pred 字段。
    """
    return json.loads(path.read_text(encoding="utf-8"))


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """加载 Windows 微软雅黑字体用于中文标注。

    参数:
        size: 字号（像素）。
        bold: 是否优先加载粗体。
    返回:
        PIL FreeTypeFont 对象。
    """
    names = ("msyhbd.ttc", "msyh.ttc") if bold else ("msyh.ttc",)
    for name in names:
        font_path = Path("C:/Windows/Fonts") / name
        if font_path.exists():
            return ImageFont.truetype(str(font_path), size)
    return ImageFont.load_default()


def draw_single_image(img_path: Path, row: dict, thresh: float, cell_w: int, cell_h: int) -> Image.Image:
    """在单张缩放后的图像上叠加真值绿框与过阈值预测橙框。

    参数:
        img_path: 原始厨房实拍图像路径。
        row: 单张图像的预测记录字典，包含 gt 与 pred 列表。
        thresh: 锁定置信度阈值（本项目 YOLOv10n 为 0.30）。
        cell_w: 单元格最大宽度（像素）。
        cell_h: 单元格最大高度（像素）。
    返回:
        绘制完成的 RGB 图像对象。
    """
    im = Image.open(img_path).convert("RGB")
    scale = min((cell_w - 20) / im.width, (cell_h - 14) / im.height)
    nw, nh = round(im.width * scale), round(im.height * scale)
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    dr = ImageDraw.Draw(im)
    f_tag = load_font(15, bold=True)

    # 先绘真实标注绿框
    for g in row["gt"]:
        x1, y1, x2, y2 = [v * scale for v in g[:4]]
        dr.rectangle([x1, y1, x2, y2], outline="#16A34A", width=3)

    # 再绘过阈值橙色预测框与类别置信度标签
    preds = sorted([p for p in row["pred"] if p[5] >= thresh], key=lambda item: -item[5])
    used_boxes = []
    for p in preds:
        x1, y1, x2, y2 = [v * scale for v in p[:4]]
        cls_id = int(round(p[4]))
        conf = p[5]
        dr.rectangle([x1, y1, x2, y2], outline="#EA580C", width=3)
        tag = f"{CLS_SHORT[cls_id]} {conf:.2f}"
        bbox = dr.textbbox((0, 0), tag, font=f_tag)
        tw, th = bbox[2] - bbox[0] + 10, bbox[3] - bbox[1] + 6
        tx = max(2, min(x1, nw - tw - 2))
        ty = y1 - th - 2 if y1 - th - 2 >= 2 else y1 + 3
        while any(not (tx + tw <= ux1 or tx >= ux2 or ty + th <= uy1 or ty >= uy2) for ux1, uy1, ux2, uy2 in used_boxes):
            ty += th + 3
            if ty + th > nh - 2:
                ty = max(2, y1 + 3)
                tx = min(nw - tw - 2, tx + tw + 4)
                break
        used_boxes.append((tx, ty, tx + tw, ty + th))
        dr.rectangle([tx, ty, tx + tw, ty + th], fill="#EA580C")
        dr.text((tx + 5, ty + 2), tag, fill="white", font=f_tag)

    return im


def plot_kitchen_before_after(out_path: Path) -> None:
    """绘制 2 行 3 列的厨房实拍优化前后检测框对比图。

    上排展示原版 YOLOv10n (scale=0.50, t=0.30) 在三张典型厨房测试图上的输出，
    下排展示优化版 YOLOv10n (scale=0.75, t=0.30) 在同一批图像上的输出。

    参数:
        out_path: 输出 PNG 图片路径。
    返回:
        None（结果直接写入 out_path）。
    """
    base_preds = {r["id"]: r for r in read_json(S7 / "kitchen" / "yolov10n" / "predictions.json")}
    opt_preds = {r["id"]: r for r in read_json(S7 / "kitchen" / "scale075" / "predictions.json")}

    samples = [
        ("001296.jpg", "001296 · 鼠类（原版漏检 → 优化命中）"),
        ("001295.jpg", "001295 · 鼠类（原版误判蟑螂 → 优化纠偏）"),
        ("001276.jpg", "001276 · 蛇类（原版双误报 → 单框命中）"),
    ]
    thresh = 0.30

    left_w = 110
    cell_w, cell_h = 500, 340
    top_h, mid_gap, bot_h = 46, 12, 46
    total_w = left_w + cell_w * 3
    total_h = top_h + cell_h * 2 + mid_gap + bot_h

    canvas = Image.new("RGB", (total_w, total_h), "white")
    dr = ImageDraw.Draw(canvas)
    f_col = load_font(19, bold=True)
    f_row = load_font(18, bold=True)
    f_leg = load_font(17, bold=False)

    # 列标题
    for col_idx, (_, title) in enumerate(samples):
        cx = left_w + col_idx * cell_w + cell_w // 2
        dr.text((cx, top_h // 2), title, fill="#111827", font=f_col, anchor="mm")

    # 行标题与图像排布
    row_specs = [
        ("原版\nYOLOv10n\n(scale=0.50)", base_preds, top_h),
        ("优化版\nYOLOv10n\n(scale=0.75)", opt_preds, top_h + cell_h + mid_gap),
    ]
    for row_label, pred_map, y0 in row_specs:
        dr.multiline_text(
            (left_w // 2, y0 + cell_h // 2),
            row_label,
            fill="#1E3A8A" if "0.75" in row_label else "#374151",
            font=f_row,
            anchor="mm",
            align="center",
            spacing=6,
        )
        for col_idx, (img_id, _) in enumerate(samples):
            im = draw_single_image(DATA / "images" / "test" / img_id, pred_map[img_id], thresh, cell_w, cell_h)
            ox = left_w + col_idx * cell_w + (cell_w - im.width) // 2
            oy = y0 + (cell_h - im.height) // 2
            canvas.paste(im, (ox, oy))

    # 行间分隔线与底部统一图例条
    sep_y = top_h + cell_h + mid_gap // 2
    dr.line([(16, sep_y), (total_w - 16, sep_y)], fill="#E5E7EB", width=2)
    leg_line_y = total_h - bot_h
    dr.line([(16, leg_line_y), (total_w - 16, leg_line_y)], fill="#E5E7EB", width=2)

    ly = leg_line_y + bot_h // 2
    cx = total_w // 2
    dr.rectangle([cx - 320, ly - 8, cx - 298, ly + 8], outline="#16A34A", width=3)
    dr.text((cx - 290, ly), "绿色框：真实标注框", fill="#1F2937", font=f_leg, anchor="lm")
    dr.rectangle([cx - 60, ly - 8, cx - 38, ly + 8], outline="#EA580C", width=3)
    dr.text((cx - 30, ly), "橙色框：端到端预测框（锁定阈值 conf≥0.30）", fill="#1F2937", font=f_leg, anchor="lm")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, dpi=(240, 240))


def extract_stage2_diagrams(out_dir: Path) -> list[Path]:
    """从第二阶段双图完成版定稿 docx 中提取原图以便 M6 复用。

    参数:
        out_dir: 提取后的输出目录。
    返回:
        提取出的图像路径列表。
    """
    src_docx = S2 / "双图完成版" / "人工智能2411-241003660702-沈亦博-文献与技术路线.docx"
    saved = []
    if not src_docx.exists():
        return saved
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src_docx) as z:
        for name in sorted(z.namelist()):
            if name.startswith("word/media/"):
                out_file = out_dir / f"stage2_{Path(name).name}"
                out_file.write_bytes(z.read(name))
                saved.append(out_file)
    return saved


def main() -> None:
    """脚本入口：生成优化前后厨房对比图并提取第二阶段双图。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_cmp = OUT_DIR / "kitchen_before_after.png"
    plot_kitchen_before_after(out_cmp)
    extracted = extract_stage2_diagrams(OUT_DIR)
    print(f"OK: 已生成 {out_cmp}")
    for p in extracted:
        im = Image.open(p)
        print(f"OK: 已提取 {p} ({im.width}x{im.height})")


if __name__ == "__main__":
    main()
