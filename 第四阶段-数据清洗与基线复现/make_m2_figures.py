"""M2 报告规范图表自动绘制脚本。

依赖文件（由 clean_and_verify.py 与 train_baseline.py 生成）：
    - outputs/cleaning_summary.json
    - outputs/cleaning_before_after.csv
    - outputs/baseline_results.json
    - outputs/val_predictions_conf025.json
    - outputs/baseline_training/yolov10n_m2_baseline/results.csv
输出图表（写入 outputs/figures/）：
    - 图1-1.png：清洗前后各划分及四类样本量与框数对比图
    - 图2-1.jpg：统一预处理（640×640 Letterbox）与训练数据增强效果对照图
    - 图3-1.png：YOLOv10n 基线 100 轮训练损失与验证 mAP 收敛曲线
    - 图4-1.png：通用验证集四类目标 AP@0.5 与 AP@0.5:0.95 对比图
    - 图4-2.jpg：通用验证集典型失败案例诊断图（绿框=真值，红框=预测）
"""

from pathlib import Path
import csv
import json
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path("D:/大三上内容/机器学习实验/期末项目/数据集/厨房四类_训练就绪版")
OUT_DIR = ROOT_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASS_ZH = ["蜈蚣", "蟑螂", "鼠类", "蛇"]


def load_font(size: int) -> ImageFont.FreeTypeFont:
    """加载微软雅黑字体用于图像拼接与标注绘制。"""
    return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)


def plot_fig1_1_cleaning_comparison(clean_summary: dict) -> None:
    """绘制图 1-1：清洗前后四类总图数/框数及三个划分总图数对比双子图。"""
    before = clean_summary["before_totals"]
    after = clean_summary["after_totals"]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), dpi=220)
    width = 0.34

    # 左子图：按四类比较清洗前后图像数
    ax0 = axes[0]
    x0 = list(range(4))
    b_cls = [before["by_class_images"][c] for c in CLASS_ZH]
    a_cls = [after["by_class_images"][c] for c in CLASS_ZH]
    bars_b = ax0.bar([i - width / 2 for i in x0], b_cls, width=width, label="清洗前（1389图）", color="#94A3B8")
    bars_a = ax0.bar([i + width / 2 for i in x0], a_cls, width=width, label="清洗后（1384图）", color="#2B6CB0")
    for bars in (bars_b, bars_a):
        for bar in bars:
            v = int(bar.get_height())
            ax0.text(bar.get_x() + bar.get_width() / 2, v + 3, str(v), ha="center", va="bottom", fontsize=8.8)
    ax0.set_title("(a) 四类目标清洗前后图像数对比", fontsize=10.5, pad=8)
    ax0.set_xticks(x0)
    ax0.set_xticklabels(CLASS_ZH, fontsize=10)
    ax0.set_ylabel("图像数（张）", fontsize=10)
    ax0.set_ylim(0, 445)
    ax0.grid(axis="y", linestyle="--", alpha=0.35, color="#9CA3AF")
    ax0.set_axisbelow(True)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # 右子图：按划分比较清洗前后框数
    ax1 = axes[1]
    splits = ["train", "val", "test"]
    split_names = ["通用训练", "通用验证", "厨房测试"]
    x1 = list(range(3))
    b_sp = [before["by_split_boxes"][s] for s in splits]
    a_sp = [after["by_split_boxes"][s] for s in splits]
    bars_b1 = ax1.bar([i - width / 2 for i in x1], b_sp, width=width, label="清洗前（1419框）", color="#94A3B8")
    bars_a1 = ax1.bar([i + width / 2 for i in x1], a_sp, width=width, label="清洗后（1416框）", color="#4C9A70")
    for bars in (bars_b1, bars_a1):
        for bar in bars:
            v = int(bar.get_height())
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 14, str(v), ha="center", va="bottom", fontsize=8.8)
    ax1.set_title("(b) 各划分清洗前后标注框数对比", fontsize=10.5, pad=8)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(split_names, fontsize=10)
    ax1.set_ylabel("目标框数（个）", fontsize=10)
    ax1.set_ylim(0, 1450)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color="#9CA3AF")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax0.legend(frameon=False, loc="upper center", ncol=2, fontsize=8.8)
    ax1.legend(frameon=False, loc="upper right", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "图1-1.png", dpi=220)
    plt.close(fig)


def letterbox_image(im: Image.Image, target_size: int = 320, pad_color=(114, 114, 114)):
    """执行等比例缩放并补灰边（模拟 YOLO 640×640 Letterbox 预处理）。"""
    w, h = im.size
    scale = target_size / max(w, h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), pad_color)
    ox, oy = (target_size - nw) // 2, (target_size - nh) // 2
    canvas.paste(resized, (ox, oy))
    return canvas, scale, ox, oy


def plot_fig2_1_preprocess_aug() -> None:
    """绘制图 2-1：真实训练样本的原始图、640 Letterbox 补边、几何+光照扰动与 Mosaic 拼接四联图。"""
    train_imgs = sorted((DATA_DIR / "images" / "train").iterdir())
    # 选取 4 张覆盖四类的清晰训练图构造真实增强示例
    picked = []
    seen_cls = set()
    for p in train_imgs:
        lbl = DATA_DIR / "labels" / "train" / f"{p.stem}.txt"
        lines = [ln.split() for ln in lbl.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
        c = int(lines[0][0])
        if c not in seen_cls and len(lines) == 1:
            seen_cls.add(c)
            picked.append((p, lines))
        if len(picked) == 4:
            break

    # 选取横屏非正方形的单图样本作为演示，直观呈现 Letterbox 上下灰边
    base_p, base_lines = next(
        ((p, lns) for p, lns in picked if Image.open(p).size[0] / Image.open(p).size[1] >= 1.3),
        picked[0],
    )
    base_im = Image.open(base_p).convert("RGB")
    bw_img, bh_img = base_im.size

    tile = 320
    # 面板 1：原图 + 标注框
    p1, s1, ox1, oy1 = letterbox_image(base_im, tile, pad_color=(245, 245, 245))
    d1 = ImageDraw.Draw(p1)
    for parts in base_lines:
        xc, yc, bw, bh = map(float, parts[1:])
        x1 = ox1 + (xc - bw / 2) * bw_img * s1
        y1 = oy1 + (yc - bh / 2) * bh_img * s1
        x2 = ox1 + (xc + bw / 2) * bw_img * s1
        y2 = oy1 + (yc + bh / 2) * bh_img * s1
        d1.rectangle((x1, y1, x2, y2), outline="#22C55E", width=3)

    # 面板 2：标准 640 Letterbox 灰边填充（pad=114）
    p2, s2, ox2, oy2 = letterbox_image(base_im, tile, pad_color=(114, 114, 114))
    d2 = ImageDraw.Draw(p2)
    for parts in base_lines:
        xc, yc, bw, bh = map(float, parts[1:])
        x1 = ox2 + (xc - bw / 2) * bw_img * s2
        y1 = oy2 + (yc - bh / 2) * bh_img * s2
        x2 = ox2 + (xc + bw / 2) * bw_img * s2
        y2 = oy2 + (yc + bh / 2) * bh_img * s2
        d2.rectangle((x1, y1, x2, y2), outline="#FACC15", width=3)

    # 面板 3：水平翻转 + 缩小尺度(0.65) + 低亮度暗光扰动（模拟厨房暗光小占比）
    flipped = ImageOps.mirror(base_im)
    darkened = ImageEnhance.Brightness(flipped).enhance(0.68)
    darkened = ImageEnhance.Color(darkened).enhance(0.85)
    small_w, small_h = int(tile * 0.65), int(tile * 0.65 * bh_img / bw_img)
    if small_h > int(tile * 0.65):
        small_h = int(tile * 0.65)
        small_w = int(small_h * bw_img / bh_img)
    small_im = darkened.resize((small_w, small_h), Image.Resampling.BILINEAR)
    p3 = Image.new("RGB", (tile, tile), (114, 114, 114))
    ox3, oy3 = (tile - small_w) // 2 + 24, (tile - small_h) // 2 - 16
    p3.paste(small_im, (ox3, oy3))
    d3 = ImageDraw.Draw(p3)
    for parts in base_lines:
        xc, yc, bw, bh = map(float, parts[1:])
        xc_f = 1.0 - xc
        x1 = ox3 + (xc_f - bw / 2) * small_w
        y1 = oy3 + (yc - bh / 2) * small_h
        x2 = ox3 + (xc_f + bw / 2) * small_w
        y2 = oy3 + (yc + bh / 2) * small_h
        d3.rectangle((x1, y1, x2, y2), outline="#FACC15", width=3)

    # 面板 4：真实 4 图 Mosaic 拼接（缩小单目标占比，模拟多尺度背景）
    p4 = Image.new("RGB", (tile, tile), (114, 114, 114))
    d4 = ImageDraw.Draw(p4)
    half = tile // 2
    offsets = [(0, 0), (half, 0), (0, half), (half, half)]
    for (im_p, lns), (qx, qy) in zip(picked, offsets):
        sub_im = Image.open(im_p).convert("RGB")
        sw, sh = sub_im.size
        lb, sc, lox, loy = letterbox_image(sub_im, half, pad_color=(114, 114, 114))
        p4.paste(lb, (qx, qy))
        for parts in lns:
            xc, yc, bw, bh = map(float, parts[1:])
            x1 = qx + lox + (xc - bw / 2) * sw * sc
            y1 = qy + loy + (yc - bh / 2) * sh * sc
            x2 = qx + lox + (xc + bw / 2) * sw * sc
            y2 = qy + loy + (yc + bh / 2) * sh * sc
            d4.rectangle((x1, y1, x2, y2), outline="#FACC15", width=2)

    # 拼装 1×4 展示画布
    pad = 18
    canvas_w = 4 * tile + 5 * pad
    canvas_h = tile + 66
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)
    titles = [
        f"(a) 原始训练图 ({base_p.name})",
        "(b) 640×640 Letterbox补边",
        "(c) 翻转 + 缩放 + 暗光扰动",
        "(d) 四图 Mosaic 拼接增强",
    ]
    for idx, (panel, title) in enumerate(zip([p1, p2, p3, p4], titles)):
        x = pad + idx * (tile + pad)
        canvas.paste(panel, (x, 12))
        draw.rectangle((x, 12, x + tile, 12 + tile), outline="#CBD5E1", width=1)
        draw.text((x + 4, tile + 22), title, font=load_font(17), fill="#1F2937")

    canvas.save(FIG_DIR / "图2-1.jpg", quality=94)


def plot_fig3_1_training_curves(results_csv: Path, best_epoch: int) -> None:
    """绘制图 3-1：100 轮训练总损失与通用验证集 mAP@0.5 / mAP@0.5:0.95 曲线。"""
    epochs, train_box, train_cls, map50, map95 = [], [], [], [], []
    with results_csv.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            row = {k.strip(): v.strip() for k, v in r.items()}
            epochs.append(int(float(row["epoch"])))
            train_box.append(float(row["train/box_loss"]))
            train_cls.append(float(row["train/cls_loss"]))
            map50.append(float(row["metrics/mAP50(B)"]) * 100)
            map95.append(float(row["metrics/mAP50-95(B)"]) * 100)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), dpi=220)

    ax0 = axes[0]
    ax0.plot(epochs, train_box, label="边界框损失 (box_loss)", color="#2B6CB0", linewidth=1.8)
    ax0.plot(epochs, train_cls, label="分类损失 (cls_loss)", color="#DD8452", linewidth=1.8)
    ax0.axvline(90, color="#6B7280", linestyle=":", linewidth=1.2, label="第90轮关闭Mosaic")
    ax0.set_title("(a) 训练集核心损失收敛曲线", fontsize=10.5, pad=8)
    ax0.set_xlabel("训练轮次 (Epoch)", fontsize=10)
    ax0.set_ylabel("损失值", fontsize=10)
    ax0.grid(linestyle="--", alpha=0.35, color="#9CA3AF")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.legend(frameon=False, loc="upper right", fontsize=8.5)

    ax1 = axes[1]
    ax1.plot(epochs, map50, label="验证 mAP@0.5 (%)", color="#2B6CB0", linewidth=1.8)
    ax1.plot(epochs, map95, label="验证 mAP@0.5:0.95 (%)", color="#4C9A70", linewidth=1.8)
    ax1.axvline(best_epoch, color="#DC2626", linestyle="--", linewidth=1.2, label=f"最佳权重（第{best_epoch}轮）")
    ax1.set_title("(b) 通用验证集 mAP 收敛曲线", fontsize=10.5, pad=8)
    ax1.set_xlabel("训练轮次 (Epoch)", fontsize=10)
    ax1.set_ylabel("检测精度 (%)", fontsize=10)
    ax1.set_ylim(0, 102)
    ax1.grid(linestyle="--", alpha=0.35, color="#9CA3AF")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "图3-1.png", dpi=220)
    plt.close(fig)


def plot_fig4_1_class_ap(baseline_res: dict) -> None:
    """绘制图 4-1：YOLOv10n 基线在通用验证集四类目标上的 AP@0.5 与 AP@0.5:0.95 对比图。"""
    per_cls = baseline_res["val_per_class"]
    names = [r["class_zh"] for r in per_cls]
    ap50 = [r["ap50"] * 100 for r in per_cls]
    ap95 = [r["ap50_95"] * 100 for r in per_cls]

    fig, ax = plt.subplots(figsize=(8.0, 4.1), dpi=220)
    x = list(range(len(names)))
    width = 0.32
    b1 = ax.bar([i - width / 2 for i in x], ap50, width=width, label="AP@0.5 (%)", color="#2B6CB0")
    b2 = ax.bar([i + width / 2 for i in x], ap95, width=width, label="AP@0.5:0.95 (%)", color="#4C9A70")

    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.2)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylabel("平均精度 AP（%）", fontsize=10.5)
    ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#9CA3AF")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=9.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "图4-1.png", dpi=220)
    plt.close(fig)


def plot_fig4_2_failure_cases(baseline_res: dict, preds_map: dict) -> list[dict]:
    """绘制图 4-2：挑选验证集最多 4 张最具代表性的失败案例（绿框=真值，红框=预测）。"""
    cases = baseline_res["failure_diagnosis_conf025"]["failure_cases"]
    # 尽量覆盖不同类别与不同错误类型（漏检、错类、误报）
    selected = []
    used_files = set()
    for case in cases:
        if len(selected) >= 4:
            break
        if case["file"] not in used_files:
            selected.append(case)
            used_files.add(case["file"])

    if not selected:
        return []

    n = len(selected)
    cols = 2
    rows = (n + 1) // 2
    tile_w, tile_h = 480, 310
    pad_x, pad_y = 22, 62
    canvas = Image.new("RGB", (cols * tile_w + (cols + 1) * pad_x, rows * (tile_h + pad_y) + 24), "white")
    draw = ImageDraw.Draw(canvas)

    for idx, case in enumerate(selected):
        fname = case["file"]
        im = Image.open(DATA_DIR / "images" / "val" / fname).convert("RGB")
        ow, oh = im.size
        im.thumbnail((tile_w, tile_h))
        iw, ih = im.size
        sx, sy = iw / ow, ih / oh
        im_draw = ImageDraw.Draw(im)

        entry = preds_map[fname]
        # 绿色绘制真值框
        for gt in entry["gts"]:
            x1, y1, x2, y2 = gt["xyxy"]
            im_draw.rectangle((x1 * sx, y1 * sy, x2 * sx, y2 * sy), outline="#22C55E", width=4)
            im_draw.text((x1 * sx + 3, max(2, y1 * sy + 2)), f"GT:{CLASS_ZH[gt['cls']]}", font=load_font(15), fill="#22C55E")
        # 红色绘制预测框
        for pr in entry["preds"]:
            x1, y1, x2, y2 = pr["xyxy"]
            im_draw.rectangle((x1 * sx, y1 * sy, x2 * sx, y2 * sy), outline="#EF4444", width=3)
            im_draw.text(
                (x1 * sx + 3, min(ih - 20, y2 * sy - 18)),
                f"Pred:{CLASS_ZH[pr['cls']]} {pr['conf']:.2f}",
                font=load_font(15),
                fill="#EF4444",
            )

        r, c = divmod(idx, cols)
        ox = pad_x + c * (tile_w + pad_x)
        oy = 14 + r * (tile_h + pad_y)
        draw.rectangle((ox, oy, ox + tile_w, oy + tile_h), fill="#F3F4F6", outline="#D1D5DB", width=1)
        canvas.paste(im, (ox + (tile_w - iw) // 2, oy + (tile_h - ih) // 2))

        err_tags = []
        if case["miscls"]:
            err_tags.append(case["miscls"][0])
        elif case["fn"] > 0:
            err_tags.append(f"漏检{case['fn']}个")
        if case["fp"] > 0 and not case["miscls"]:
            err_tags.append(f"误报{case['fp']}个")
        tag_str = "，".join(err_tags) if err_tags else "定位偏差"
        caption = f"{fname} | 真实:{'/'.join(case['gt_classes'])} | {tag_str}"
        draw.text((ox + 4, oy + tile_h + 10), caption, font=load_font(18), fill="#1F2937")

    canvas.save(FIG_DIR / "图4-2.jpg", quality=94)
    return selected


def main() -> None:
    """读取清洗与基线结果，生成 M2 报告全部 5 幅规范图表。"""
    clean_summary = json.loads((OUT_DIR / "cleaning_summary.json").read_text(encoding="utf-8"))
    baseline_res = json.loads((OUT_DIR / "baseline_results.json").read_text(encoding="utf-8"))
    preds_map = json.loads((OUT_DIR / "val_predictions_conf025.json").read_text(encoding="utf-8"))
    results_csv = OUT_DIR / "baseline_training" / "yolov10n_m2_baseline" / "results.csv"

    plot_fig1_1_cleaning_comparison(clean_summary)
    plot_fig2_1_preprocess_aug()
    plot_fig3_1_training_curves(results_csv, baseline_res["timing"]["best_epoch"])
    plot_fig4_1_class_ap(baseline_res)
    selected_failures = plot_fig4_2_failure_cases(baseline_res, preds_map)

    print("M2 全部图表已生成至:", FIG_DIR)
    print("图4-2展示的失败案例:", [c["file"] for c in selected_failures])


if __name__ == "__main__":
    main()
