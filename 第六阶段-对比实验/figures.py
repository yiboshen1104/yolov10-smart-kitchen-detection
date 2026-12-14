"""M4 与 M5 全套高颜值中文科研图表重绘脚本。

严格从第六、第七阶段本地实测 JSON（metrics.json / predictions.json）读取数据，
不改动任何实验结果，生成以下 6 张 240–300 DPI 高清中文图：
  M4（第六阶段-对比实验/）:
    - compare.png   : 图5-1 三模型总体指标与四类分项 AP@0.5:0.95 双联柱状图
    - threshold.png : 图5-2 8 档置信度 F1 变化曲线与调参前后 F1/误报对照双联图
    - mice.png      : 图4-1 验证图 000511.jpg 多鼠遮挡三模型预测对比图（带图例与标签）
  M5（第七阶段-优化与失败归因/）:
    - ablation.png        : 图3-1 通用验证集单因素消融（总体指标 + 四类 AP）双联图
    - kitchen_compare.png : 图3-2 80 张厨房实拍终测四模型对比双联图
    - cases.png           : 图4-1 厨房典型失败案例诊断图（带图例、错因与类别置信度）
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(r"d:\大三上内容\机器学习实验\期末项目")
DATA = ROOT / "数据集" / "厨房四类_训练就绪版"
S6 = ROOT / "第六阶段-对比实验"
S7 = ROOT / "第七阶段-优化与失败归因"

CLS_ZH = ["蜈蚣", "蟑螂", "鼠类", "蛇"]
CLS_SHORT = ["蜈蚣", "蟑螂", "鼠", "蛇"]

# 统一高雅科研配色（与 M1—M3 保持一脉相承）
C_BLUE = "#2B6CB0"
C_ORANGE = "#D97706"
C_GREEN = "#2F855A"
C_SLATE = "#64748B"
C_RED = "#C53030"
C_PURPLE = "#6B46C1"


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def load_font(size: int):
    return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)


def load_font_bold(size: int):
    for name in ("msyhbd.ttc", "msyh.ttc"):
        p = Path("C:/Windows/Fonts") / name
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def style_ax(ax):
    ax.grid(axis="y", linestyle="--", alpha=0.32, color="#9CA3AF")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ======================== M4 图表 ========================

def plot_m4_compare():
    models = ["yolov10n", "yolov8n", "yolov5nu"]
    labels = ["YOLOv10n（端到端）", "YOLOv8n（常规 NMS）", "YOLOv5nu（常规 NMS）"]
    colors = [C_BLUE, C_ORANGE, C_GREEN]
    data = [read_json(S6 / "validation" / m / "metrics.json") for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=240)

    # 左图：四项总体指标
    ax0 = axes[0]
    m_names = ["Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"]
    x0 = np.arange(len(m_names))
    w = 0.25
    for i, (lb, d, c) in enumerate(zip(labels, data, colors)):
        vals = [v * 100 for v in d["metrics"]]
        bars = ax0.bar(x0 + (i - 1) * w, vals, width=w * 0.92, label=lb, color=c)
        ax0.bar_label(bars, fmt="%.2f", padding=2.5, fontsize=7.6)
    ax0.set_title("(a) 通用验证集总体检测指标对比", fontsize=10.8, pad=9, fontweight="bold")
    ax0.set_xticks(x0)
    ax0.set_xticklabels(m_names, fontsize=9.5)
    ax0.set_ylabel("指标值 (%)", fontsize=10)
    ax0.set_ylim(0, 108)
    style_ax(ax0)

    # 右图：四类 AP@0.5:0.95
    ax1 = axes[1]
    x1 = np.arange(4)
    for i, (lb, d, c) in enumerate(zip(labels, data, colors)):
        vals = [v * 100 for v in d["ap"]]
        bars = ax1.bar(x1 + (i - 1) * w, vals, width=w * 0.92, label=lb, color=c)
        ax1.bar_label(bars, fmt="%.2f", padding=2.5, fontsize=7.6)
    ax1.set_title("(b) 通用验证集四类目标 AP@0.5:0.95 对比", fontsize=10.8, pad=9, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(CLS_ZH, fontsize=10)
    ax1.set_ylabel("AP@0.5:0.95 (%)", fontsize=10)
    ax1.set_ylim(0, 84)
    style_ax(ax1)

    handles, lbs = ax0.get_legend_handles_labels()
    fig.legend(handles, lbs, loc="upper center", ncol=3, frameon=False, fontsize=9.6, bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(S6 / "compare.png", dpi=240)
    plt.close(fig)


def plot_m4_threshold():
    models = ["yolov10n", "yolov8n", "yolov5nu"]
    labels = ["YOLOv10n", "YOLOv8n", "YOLOv5nu"]
    colors = [C_BLUE, C_ORANGE, C_GREEN]
    markers = ["o", "s", "^"]
    data = [read_json(S6 / "validation" / m / "metrics.json") for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), dpi=240)

    # 左图：8 档置信度阈值 F1 变化折线
    ax0 = axes[0]
    ts = [row["t"] for row in data[0]["scan"]]
    for lb, d, c, mk in zip(labels, data, colors, markers):
        f1s = [row["f"] * 100 for row in d["scan"]]
        ax0.plot(ts, f1s, marker=mk, markersize=4.8, linewidth=1.9, color=c, label=lb)
        opt_t = d["opt"]["t"]
        opt_f = d["opt"]["f"] * 100
        ax0.scatter([opt_t], [opt_f], s=85, color=c, edgecolor="white", linewidth=1.2, zorder=5)
    ax0.axvline(0.25, color="#64748B", linestyle=":", linewidth=1.2, label="默认阈值 (0.25)")
    ax0.set_title("(a) 8 档置信度阈值下的验证集 F1 趋势", fontsize=10.6, pad=9, fontweight="bold")
    ax0.set_xlabel("置信度阈值 (conf)", fontsize=9.8)
    ax0.set_ylabel("微平均 F1 (%)", fontsize=9.8)
    ax0.set_xticks(ts)
    ax0.set_ylim(75, 90)
    ax0.legend(frameon=False, loc="lower center", ncol=2, fontsize=8.8)
    style_ax(ax0)

    # 右图：调参前后 F1 与误报减少量对照
    ax1 = axes[1]
    x = np.arange(3)
    w = 0.32
    f_before = [d["scan"][3]["f"] * 100 for d in data]  # 0.25
    f_after = [d["opt"]["f"] * 100 for d in data]
    fp_diff = [d["opt"]["fp"] - d["scan"][3]["fp"] for d in data]
    opt_ts = [d["opt"]["t"] for d in data]

    b1 = ax1.bar(x - w / 2, f_before, width=w, label="调参前 (conf=0.25)", color="#94A3B8")
    b2 = ax1.bar(x + w / 2, f_after, width=w, label="调参后 (最优阈值)", color=C_BLUE)
    ax1.bar_label(b1, fmt="%.2f%%", padding=2.5, fontsize=8.4)
    for bar, val, dfp, ot in zip(b2, f_after, fp_diff, opt_ts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.35,
            f"{val:.2f}%\n(t={ot:.2f}, 误报{dfp})",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#1E3A8A",
            fontweight="bold",
        )
    ax1.set_title("(b) 阈值调参前后 F1 提升与误报变化", fontsize=10.6, pad=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.8)
    ax1.set_ylabel("微平均 F1 (%)", fontsize=9.8)
    ax1.set_ylim(76, 91.5)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.8)
    style_ax(ax1)

    fig.tight_layout()
    fig.savefig(S6 / "threshold.png", dpi=240)
    plt.close(fig)


def draw_detection_panel(split: str, rows: list[dict], thresh_list: list[float], headers: list[str], out_path: Path, legend_text: str):
    """绘制带清晰标题、类别+置信度标签及底部统一图例条的检测对比图。"""
    n = len(rows)
    cell_w, cell_h = 540, 390
    top_h, bot_h = 52, 46
    canvas = Image.new("RGB", (cell_w * n, top_h + cell_h + bot_h), "white")
    draw_all = ImageDraw.Draw(canvas)
    f_title = load_font_bold(22)
    f_tag = load_font_bold(15)
    f_leg = load_font(18)

    for i, (r, t, hd) in enumerate(zip(rows, thresh_list, headers)):
        im = Image.open(DATA / "images" / split / r["id"]).convert("RGB")
        scale = min((cell_w - 20) / im.width, (cell_h - 14) / im.height)
        nw, nh = round(im.width * scale), round(im.height * scale)
        im = im.resize((nw, nh), Image.Resampling.LANCZOS)
        dr = ImageDraw.Draw(im)

        # 先画真值绿框
        for g in r["gt"]:
            x1, y1, x2, y2 = [v * scale for v in g[:4]]
            dr.rectangle([x1, y1, x2, y2], outline="#16A34A", width=3)

        # 再画过阈值橙色预测框与类别+置信度标签（防重叠排布）
        preds = sorted([p for p in r["pred"] if p[5] >= t], key=lambda item: -item[5])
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

        ox = i * cell_w + (cell_w - nw) // 2
        oy = top_h + (cell_h - nh) // 2
        canvas.paste(im, (ox, oy))
        draw_all.text((i * cell_w + cell_w // 2, top_h // 2), hd, fill="#111827", font=f_title, anchor="mm")

    # 底部统一图例条
    ly = top_h + cell_h + bot_h // 2
    cx = (cell_w * n) // 2
    draw_all.line([(30, top_h + cell_h + 4), (cell_w * n - 30, top_h + cell_h + 4)], fill="#E5E7EB", width=2)
    # 绿色方块 + 橙色方块 + 说明
    draw_all.rectangle([cx - 300, ly - 8, cx - 278, ly + 8], outline="#16A34A", width=3)
    draw_all.text((cx - 270, ly), "绿色框：真实标注", fill="#1F2937", font=f_leg, anchor="lm")
    draw_all.rectangle([cx - 65, ly - 8, cx - 43, ly + 8], outline="#EA580C", width=3)
    draw_all.text((cx - 35, ly), legend_text, fill="#1F2937", font=f_leg, anchor="lm")

    canvas.save(out_path)


def plot_m4_mice():
    models = ["yolov10n", "yolov8n", "yolov5nu"]
    headers = ["YOLOv10n（命中 0/4）", "YOLOv8n（命中 1/4）", "YOLOv5nu（命中 3/4）"]
    rows = [
        next(r for r in read_json(S6 / "validation" / m / "predictions.json") if r["id"] == "000511.jpg")
        for m in models
    ]
    draw_detection_panel("val", rows, [0.25, 0.25, 0.25], headers, S6 / "mice.png", "橙色框：模型预测（conf≥0.25）")


# ======================== M5 图表 ========================

def plot_m5_ablation():
    d0 = read_json(S6 / "validation" / "yolov10n" / "metrics.json")
    d768 = read_json(S7 / "validation" / "size768" / "metrics.json")
    d075 = read_json(S7 / "validation" / "scale075" / "metrics.json")
    data = [d0, d768, d075]
    labels = ["原版 YOLOv10n (640, scale=0.50)", "分辨率组 (768, scale=0.50)", "尺度增强组 (640, scale=0.75)"]
    colors = [C_SLATE, C_ORANGE, C_BLUE]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=240)
    w = 0.25

    ax0 = axes[0]
    m_names = ["Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"]
    x0 = np.arange(len(m_names))
    for i, (lb, d, c) in enumerate(zip(labels, data, colors)):
        vals = [v * 100 for v in d["metrics"]]
        bars = ax0.bar(x0 + (i - 1) * w, vals, width=w * 0.92, label=lb, color=c)
        ax0.bar_label(bars, fmt="%.2f", padding=2.5, fontsize=7.6)
    ax0.set_title("(a) 通用验证集单因素消融总体指标", fontsize=10.8, pad=9, fontweight="bold")
    ax0.set_xticks(x0)
    ax0.set_xticklabels(m_names, fontsize=9.5)
    ax0.set_ylabel("指标值 (%)", fontsize=10)
    ax0.set_ylim(0, 105)
    style_ax(ax0)

    ax1 = axes[1]
    x1 = np.arange(4)
    for i, (lb, d, c) in enumerate(zip(labels, data, colors)):
        vals = [v * 100 for v in d["ap"]]
        bars = ax1.bar(x1 + (i - 1) * w, vals, width=w * 0.92, label=lb, color=c)
        ax1.bar_label(bars, fmt="%.2f", padding=2.5, fontsize=7.6)
    ax1.set_title("(b) 通用验证集四类 AP@0.5:0.95 消融对比", fontsize=10.8, pad=9, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(CLS_ZH, fontsize=10)
    ax1.set_ylabel("AP@0.5:0.95 (%)", fontsize=10)
    ax1.set_ylim(0, 88)
    style_ax(ax1)

    handles, lbs = ax0.get_legend_handles_labels()
    fig.legend(handles, lbs, loc="upper center", ncol=3, frameon=False, fontsize=9.2, bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(S7 / "ablation.png", dpi=240)
    plt.close(fig)


def plot_m5_kitchen_compare():
    names = ["yolov10n", "yolov8n", "yolov5nu", "scale075"]
    labels = ["原版 YOLOv10n", "YOLOv8n", "YOLOv5nu", "优化 YOLOv10n (scale=0.75)"]
    colors = [C_SLATE, C_ORANGE, C_GREEN, C_BLUE]
    data = [read_json(S7 / "kitchen" / n / "metrics.json") for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5), dpi=240)
    w = 0.20

    # 左图：mAP@0.5, mAP@0.5:0.95, 锁定阈值 F1
    ax0 = axes[0]
    m_names = ["mAP@0.5", "mAP@0.5:0.95", "锁定阈值 F1"]
    x0 = np.arange(len(m_names))
    for i, (lb, d, c) in enumerate(zip(labels, data, colors)):
        vals = [d["metrics"][2] * 100, d["metrics"][3] * 100, d["opt"]["f"] * 100]
        bars = ax0.bar(x0 + (i - 1.5) * w, vals, width=w * 0.9, label=lb, color=c)
        ax0.bar_label(bars, fmt="%.2f", padding=2.5, fontsize=7.3)
    ax0.set_title("(a) 80 张厨房实拍测试集综合指标对比", fontsize=10.6, pad=9, fontweight="bold")
    ax0.set_xticks(x0)
    ax0.set_xticklabels(m_names, fontsize=9.8)
    ax0.set_ylabel("指标值 (%)", fontsize=10)
    ax0.set_ylim(0, 92)
    style_ax(ax0)

    # 右图：四类厨房实拍 AP@0.5:0.95
    ax1 = axes[1]
    x1 = np.arange(4)
    for i, (lb, d, c) in enumerate(zip(labels, data, colors)):
        vals = [v * 100 for v in d["ap"]]
        bars = ax1.bar(x1 + (i - 1.5) * w, vals, width=w * 0.9, label=lb, color=c)
        ax1.bar_label(bars, fmt="%.1f", padding=2.5, fontsize=7.0)
    ax1.set_title("(b) 厨房实拍四类目标 AP@0.5:0.95 对比", fontsize=10.6, pad=9, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(CLS_ZH, fontsize=10)
    ax1.set_ylabel("AP@0.5:0.95 (%)", fontsize=10)
    ax1.set_ylim(0, 90)
    style_ax(ax1)

    handles, lbs = ax0.get_legend_handles_labels()
    fig.legend(handles, lbs, loc="upper center", ncol=4, frameon=False, fontsize=9.0, bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(S7 / "kitchen_compare.png", dpi=240)
    plt.close(fig)


def plot_m5_cases():
    preds = read_json(S7 / "kitchen" / "scale075" / "predictions.json")
    ids = ["001294.jpg", "001191.jpg", "001269.jpg"]
    headers = [
        "001294 · 暗角鼠类低分漏检",
        "001191 · 细长蛇身局部框偏",
        "001269 · 墙角纹理误报蟑螂",
    ]
    rows = [next(r for r in preds if r["id"] == s) for s in ids]
    draw_detection_panel("test", rows, [0.30, 0.30, 0.30], headers, S7 / "cases.png", "橙色框：优化模型预测（conf≥0.30）")


def panel(split, rows, ts, names, file):
    """兼容旧版 cases.py 调用接口：在原图上叠加绿色真值框与橙色预测框。"""
    canvas = Image.new("RGB", (520 * len(rows), 425), "white")
    for i, (r, t, name) in enumerate(zip(rows, ts, names)):
        im = Image.open(DATA / "images" / split / r["id"]).convert("RGB")
        assert im.size == tuple(r["hw"][::-1])
        f = min(510 / im.width, 370 / im.height)
        im = im.resize((round(im.width * f), round(im.height * f)))
        dr = ImageDraw.Draw(im)
        for boxes, c in [(r["gt"], "#12FF61"), ([p for p in r["pred"] if p[5] >= t], "#FF6900")]:
            for p in boxes:
                dr.rectangle([v * f for v in p[:4]], outline=c, width=3)
        canvas.paste(im, (i * 520 + (520 - im.width) // 2, 40 + (370 - im.height) // 2))
        ImageDraw.Draw(canvas).text(
            (260 + i * 520, 19), name, fill="black",
            font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 26), anchor="mm"
        )
    canvas.save(file)


if __name__ == "__main__":
    plot_m4_compare()
    plot_m4_threshold()
    plot_m4_mice()
    plot_m5_ablation()
    plot_m5_kitchen_compare()
    plot_m5_cases()
    print("OK: 全部 6 张高颜值中文科研图已生成！")
