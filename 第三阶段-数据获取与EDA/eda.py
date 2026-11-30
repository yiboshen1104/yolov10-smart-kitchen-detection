"""逐文件核验图像与 YOLO 标签，输出统计表、核验摘要与 4 幅规范 EDA 图表。"""

from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from statistics import median
import csv
import json
import math
import platform
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont, __version__ as pillow_version

# 配置中文字体与负号显示
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path("D:/大三上内容/机器学习实验/期末项目/数据集/厨房四类_训练就绪版")
)
OUT_DIR = ROOT_DIR / "统计与图表"
OUT_DIR.mkdir(exist_ok=True)

SPLITS = ["train", "val", "test"]
CLASS_ZH = ["蜈蚣", "蟑螂", "鼠类", "蛇"]
CLASS_EN = ["Centipede", "Cockroach", "mouse", "Snake"]
HANDHELD_TEST_FILES = {"gqa_2374093.jpg", "n01729322_4964.JPEG"}


def read_csv(filename: str) -> list[dict[str, str]]:
    """读取 UTF-8-SIG 编码的 CSV 文件并返回字典列表。"""
    with (DATA_DIR / filename).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(filename: str, headers: list[str], rows: list[list]) -> None:
    """将统计结果写出为 UTF-8-SIG 编码的 CSV 文件。"""
    with (OUT_DIR / filename).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def require(ok: bool, info) -> None:
    """断言数据完整性，不满足条件时立即抛出异常并定位问题项。"""
    if not ok:
        raise ValueError(info)


def load_font(size: int) -> ImageFont.FreeTypeFont:
    """加载 Windows 微软雅黑字体用于样本拼图文字标注。"""
    return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)


def plot_class_distribution(cls_img_cnt: Counter) -> None:
    """绘制图 4-1：三个划分下四类动物的图像数量分组柱状图。"""
    fig, ax = plt.subplots(figsize=(8.2, 4.3), dpi=220)
    x = list(range(len(CLASS_ZH)))
    width = 0.25
    colors = ["#2B6CB0", "#DD8452", "#4C9A70"]
    labels = ["通用训练集 (1196张)", "通用验证集 (108张)", "厨房测试集 (80张)"]

    for j, (split, color, label) in enumerate(zip(SPLITS, colors, labels)):
        vals = [cls_img_cnt[split, c] for c in range(4)]
        positions = [xi + (j - 1) * width for xi in x]
        bars = ax.bar(positions, vals, width=width, label=label, color=color, edgecolor="none")
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 4,
                str(val),
                ha="center",
                va="bottom",
                fontsize=9.5,
                color="#1F2937",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_ZH, fontsize=11)
    ax.set_ylabel("含该类目标的图像数（张）", fontsize=10.5)
    ax.set_ylim(0, 345)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#9CA3AF")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right", ncol=3, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "图4-1.png", dpi=220)
    plt.close(fig)


def plot_sample_comparison(img_records: dict, area_ratio: dict) -> list[dict]:
    """绘制图 4-2：上排为通用验证集、下排为厨房测试集（中位占比附近自然场景）的 2×4 带框对比图。"""
    val_selected = []
    test_selected = []

    for c in range(4):
        # 验证集取每类排序靠前的首个样本，保持与原始核查记录一致
        v_key = next(
            (s, name)
            for s, name in img_records
            if s == "val" and img_records[s, name][2][0][0] == c
        )
        val_selected.append(v_key)

        # 厨房测试集排除手持场景后，按最接近该类目标面积占比中位数的规则选取代表样本
        med_ar = median(area_ratio["test", c])
        cands = []
        for (s, name), (_, _, bs) in img_records.items():
            if s == "test" and name not in HANDHELD_TEST_FILES and len(bs) == 1 and bs[0][0] == c:
                ar = float(bs[0][3]) * float(bs[0][4])
                cands.append((abs(ar - med_ar), name, ar))
        cands.sort(key=lambda item: (item[0], item[1]))
        test_selected.append(("test", cands[0][1]))

    tile_w, tile_h = 330, 260
    pad_x, pad_y = 20, 56
    left_margin = 52
    canvas_w = left_margin + 4 * tile_w + 5 * pad_x
    canvas_h = 2 * (tile_h + pad_y) + 28
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)

    row_specs = [
        ("通用验证", val_selected),
        ("厨房测试", test_selected),
    ]
    picked_meta = []

    for r_idx, (row_tag, keys) in enumerate(row_specs):
        y_top = 18 + r_idx * (tile_h + pad_y)
        # 左侧竖向行标签
        for ch_idx, ch in enumerate(row_tag):
            draw.text((14, y_top + 65 + ch_idx * 30), ch, font=load_font(22), fill="#1F2937")

        for c_idx, key in enumerate(keys):
            split, name = key
            x_left = left_margin + pad_x + c_idx * (tile_w + pad_x)
            im = Image.open(DATA_DIR / "images" / split / name).convert("RGB")
            im.thumbnail((tile_w, tile_h))
            iw, ih = im.size
            im_draw = ImageDraw.Draw(im)
            boxes = img_records[key][2]
            for _, xc, yc, bw, bh in boxes:
                xc, yc, bw, bh = map(float, (xc, yc, bw, bh))
                im_draw.rectangle(
                    (
                        (xc - bw / 2) * iw,
                        (yc - bh / 2) * ih,
                        (xc + bw / 2) * iw,
                        (yc + bh / 2) * ih,
                    ),
                    outline="#FACC15",
                    width=4,
                )
            ar_pct = round(float(boxes[0][3]) * float(boxes[0][4]) * 100, 1)
            # 浅灰背景框承托不同宽高比图像
            draw.rectangle(
                (x_left, y_top, x_left + tile_w, y_top + tile_h),
                fill="#F3F4F6",
                outline="#D1D5DB",
                width=1,
            )
            canvas.paste(im, (x_left + (tile_w - iw) // 2, y_top + (tile_h - ih) // 2))
            caption = f"{CLASS_ZH[c_idx]} | {name}（占比{ar_pct}%）"
            draw.text((x_left + 4, y_top + tile_h + 8), caption, font=load_font(17), fill="#1F2937")
            picked_meta.append(
                {"split": split, "class": CLASS_ZH[c_idx], "file": name, "area_pct": ar_pct}
            )

    canvas.save(OUT_DIR / "图4-2.jpg", quality=94)
    return picked_meta


def plot_quality_review(actions: Counter) -> None:
    """绘制图 4-3：23 条历史疑点图的人工复核处理结果。"""
    labels = [
        "保留原框\n（复核确认无误）",
        "修正或补标框\n（去投影/去笼条/补多目标）",
        "排除样本\n（4张近重复 + 1张物种不明）",
    ]
    keys = ["保留", "修框", "排除"]
    vals = [actions[k] for k in keys]
    total = sum(vals)
    colors = ["#4C9A70", "#2B6CB0", "#D97706"]

    fig, ax = plt.subplots(figsize=(8.0, 3.3), dpi=220)
    y = list(range(len(keys)))
    bars = ax.barh(y, vals, height=0.52, color=colors)
    ax.invert_yaxis()

    for bar, val in zip(bars, vals):
        pct = val / total * 100
        ax.text(
            val + 0.25,
            bar.get_y() + bar.get_height() / 2,
            f"{val} 张（{pct:.1f}%）",
            va="center",
            ha="left",
            fontsize=10,
            color="#1F2937",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.8)
    ax.set_xlabel("疑点复核样本数（张）", fontsize=10.5)
    ax.set_xlim(0, max(vals) + 3.2)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#9CA3AF")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "图4-3.png", dpi=220)
    plt.close(fig)


def plot_scale_shift(short_side_640: dict, area_ratio: dict) -> None:
    """绘制图 4-4：三划分下四类目标面积占比中位数与 640 输入短边中位数对比双子图。"""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), dpi=220)
    x = list(range(4))
    width = 0.25
    colors = ["#2B6CB0", "#DD8452", "#4C9A70"]
    labels = ["通用训练", "通用验证", "厨房测试"]

    # 左图：目标框占原图面积比例中位数（%）
    ax0 = axes[0]
    for j, (split, color, label) in enumerate(zip(SPLITS, colors, labels)):
        vals = [round(median(area_ratio[split, c]) * 100, 1) for c in range(4)]
        pos = [xi + (j - 1) * width for xi in x]
        bars = ax0.bar(pos, vals, width=width, label=label, color=color)
        for bar, val in zip(bars, vals):
            ax0.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.0,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="#1F2937",
            )
    ax0.set_title("(a) 目标框面积占比中位数（%）", fontsize=10.5, pad=8)
    ax0.set_xticks(x)
    ax0.set_xticklabels(CLASS_ZH, fontsize=10)
    ax0.set_ylabel("占比（%）", fontsize=10)
    ax0.set_ylim(0, 68)
    ax0.grid(axis="y", linestyle="--", alpha=0.35, color="#9CA3AF")
    ax0.set_axisbelow(True)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # 右图：折算至 640×640 输入后的目标框短边中位数（px）
    ax1 = axes[1]
    for j, (split, color, label) in enumerate(zip(SPLITS, colors, labels)):
        vals = [round(median(short_side_640[split, c]), 1) for c in range(4)]
        pos = [xi + (j - 1) * width for xi in x]
        bars = ax1.bar(pos, vals, width=width, label=label, color=color)
        for bar, val in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val + 6,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="#1F2937",
            )
    ax1.set_title("(b) 640输入下目标短边中位数（像素）", fontsize=10.5, pad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(CLASS_ZH, fontsize=10)
    ax1.set_ylabel("短边长度（px）", fontsize=10)
    ax1.set_ylim(0, 410)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color="#9CA3AF")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    handles, legend_labels = ax0.get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=9.8,
        bbox_to_anchor=(0.5, 1.01),
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "图4-4.png", dpi=220)
    plt.close(fig)


def main() -> None:
    """执行逐图核验、分布统计、几何特征分析并导出报告所需图表与汇总文件。"""
    manifest = read_csv("样本清单.csv")
    review_log = read_csv("修改记录.csv")

    cls_img_cnt = Counter()
    cls_box_cnt = Counter()
    source_cnt = Counter()
    split_source_cnt = defaultdict(Counter)
    groups = defaultdict(set)
    hashes = set()
    all_boxes = []
    short_side_640 = defaultdict(list)
    area_ratio = defaultdict(list)
    box_aspect = defaultdict(list)
    img_widths = defaultdict(list)
    img_heights = defaultdict(list)
    img_aspects = defaultdict(list)
    img_records = {}
    multi_obj_cnt = Counter()

    # 1. 检查三个划分目录下的图像与标签是否与样本清单严格一一对应
    for split in SPLITS:
        split_rows = [r for r in manifest if r["划分"] == split]
        for subdir, field_name in [("images", "图片"), ("labels", "标签")]:
            actual_files = {
                p.name
                for p in (DATA_DIR / subdir / split).iterdir()
                if p.is_file() and p.suffix.lower() != ".cache"
            }
            expected_files = {r[field_name] for r in split_rows}
            require(
                actual_files == expected_files and len(actual_files) == len(split_rows),
                (split, field_name),
            )

    # 2. 逐图解码核验像素哈希、来源组隔离及逐行 YOLO 标签几何合法性
    for row in manifest:
        split = row["划分"]
        img_path = DATA_DIR / "images" / split / row["图片"]
        lbl_path = DATA_DIR / "labels" / split / row["标签"]
        require(img_path.stem == lbl_path.stem, img_path)

        with Image.open(img_path) as raw:
            im = raw.convert("RGB")
            im.load()
            w_img, h_img = im.size
            pixel_hash = sha256(str(im.size).encode() + im.tobytes()).hexdigest()

        require(pixel_hash == row["解码像素SHA256"] and pixel_hash not in hashes, img_path)
        hashes.add(pixel_hash)

        img_widths[split].append(w_img)
        img_heights[split].append(h_img)
        img_aspects[split].append(w_img / h_img)

        src_prefix = row["来源组"].split(":")[0]
        groups[row["来源组"].casefold()].add(split)
        source_cnt[src_prefix] += 1
        split_source_cnt[split][src_prefix] += 1

        boxes_in_img = []
        scale_640 = 640.0 / max(w_img, h_img)
        for line in lbl_path.read_text(encoding="utf-8-sig").splitlines():
            parts = line.split()
            require(len(parts) == 5, lbl_path)
            cls_id = int(parts[0])
            dec_vals = tuple(map(Decimal, parts[1:]))
            xc, yc, bw, bh = map(float, dec_vals)
            require(
                cls_id in range(4)
                and all(map(math.isfinite, (xc, yc, bw, bh)))
                and min(bw, bh) > 0
                and min(xc - bw / 2, yc - bh / 2) >= -1e-8
                and max(xc + bw / 2, yc + bh / 2) <= 1 + 1e-8,
                lbl_path,
            )
            boxes_in_img.append((cls_id, *dec_vals))
            all_boxes.append((cls_id, *dec_vals))
            cls_box_cnt[split, cls_id] += 1

            px_w = bw * w_img * scale_640
            px_h = bh * h_img * scale_640
            short_side_640[split, cls_id].append(min(px_w, px_h))
            area_ratio[split, cls_id].append(bw * bh)
            box_aspect[split, cls_id].append(max(px_w, px_h) / max(min(px_w, px_h), 1e-6))

        present_classes = sorted({b[0] for b in boxes_in_img})
        require(
            boxes_in_img
            and len(boxes_in_img) == len(set(boxes_in_img)) == int(row["框数"])
            and ",".join(CLASS_EN[c] for c in present_classes) == row["图片中的类别"],
            lbl_path,
        )
        for c in present_classes:
            cls_img_cnt[split, c] += 1
        if len(boxes_in_img) > 1:
            multi_obj_cnt[split] += 1
        img_records[split, img_path.name] = (w_img, h_img, boxes_in_img)

    require(all(len(v) == 1 for v in groups.values()), "跨划分来源组")

    # 3. 导出分布表、数据字典与尺度构图统计表
    count_rows = [
        [
            split,
            sum(r["划分"] == split for r in manifest),
            *[cls_img_cnt[split, c] for c in range(4)],
            *[cls_box_cnt[split, c] for c in range(4)],
            multi_obj_cnt[split],
        ]
        for split in SPLITS
    ]
    save_csv(
        "分布.csv",
        ["划分", "图数", *[n + "图" for n in CLASS_ZH], *[n + "框" for n in CLASS_ZH], "多目标图"],
        count_rows,
    )

    dictionary_rows = []

    def add_field(name, typ, desc, domain, values, note):
        missing = sum(v is None or v == "" for v in values)
        unique = len({v for v in values if v is not None and v != ""})
        dictionary_rows.append(
            [name, typ, desc, domain, f"{missing / len(values):.2%}", unique, note]
        )

    for name, desc, domain in [
        ("划分", "样本用途", "train/val/test"),
        ("图片", "原图文件名", "含扩展名"),
        ("标签", "配套标签文件名", "TXT"),
        ("来源组", "来源内的样本组标识", "来源前缀及组号"),
        ("来源", "原图获取线索", "网址、档案路径或本地路径"),
        ("图片中的类别", "同图出现的类别组合", "四类的非空组合"),
        ("框数", "该图目标实例数", f"1–{max(int(r['框数']) for r in manifest)}"),
        ("解码像素SHA256", "图像大小及RGB像素摘要", "64位十六进制串"),
    ]:
        add_field(
            name,
            "整数" if name == "框数" else "文本",
            desc,
            domain,
            [r[name] for r in manifest],
            "每张图一条",
        )

    for idx, (name, desc, domain) in enumerate(
        [
            ("class_id", "目标的类别编号", "0–3"),
            ("x_center", "框中心横坐标", "[0,1]"),
            ("y_center", "框中心纵坐标", "[0,1]"),
            ("width", "框宽占图宽比例", "(0,1]"),
            ("height", "框高占图高比例", "(0,1]"),
        ]
    ):
        add_field(
            name,
            "整数" if idx == 0 else "小数",
            desc,
            domain,
            [b[idx] for b in all_boxes],
            "每个框一条",
        )
    save_csv(
        "数据字典.csv",
        ["字段名", "数据类型", "含义", "取值范围", "缺失率", "唯一值数", "备注"],
        dictionary_rows,
    )

    scale_rows = []
    for c in range(4):
        row_data = [CLASS_ZH[c]]
        for split in SPLITS:
            s640 = short_side_640[split, c]
            ar = area_ratio[split, c]
            asp = box_aspect[split, c]
            row_data.extend(
                [
                    round(median(s640), 1),
                    round(median(ar) * 100, 1),
                    round(median(asp), 2),
                    sum(v < 64 for v in s640),
                ]
            )
        scale_rows.append(row_data)

    save_csv(
        "尺度与构图统计.csv",
        [
            "类别",
            "训练短边中位数(px)",
            "训练面积占比中位数(%)",
            "训练长短边比中位数",
            "训练短边<64px数",
            "验证短边中位数(px)",
            "验证面积占比中位数(%)",
            "验证长短边比中位数",
            "验证短边<64px数",
            "测试短边中位数(px)",
            "测试面积占比中位数(%)",
            "测试长短边比中位数",
            "测试短边<64px数",
        ],
        scale_rows,
    )

    split_frame_stats = {
        split: {
            "width_median": int(round(median(img_widths[split]))),
            "height_median": int(round(median(img_heights[split]))),
            "aspect_median": round(median(img_aspects[split]), 2),
            "portrait_count": sum(h > w for w, h in zip(img_widths[split], img_heights[split])),
            "portrait_pct": round(
                sum(h > w for w, h in zip(img_widths[split], img_heights[split]))
                / len(img_widths[split])
                * 100,
                1,
            ),
            "sources": dict(split_source_cnt[split]),
        }
        for split in SPLITS
    }

    # 4. 绘制 4 幅规范图表
    actions = Counter(r["处理"] for r in review_log)
    plot_class_distribution(cls_img_cnt)
    picked_samples = plot_sample_comparison(img_records, area_ratio)
    plot_quality_review(actions)
    plot_scale_shift(short_side_640, area_ratio)

    # 5. 输出完整复核摘要 JSON
    summary = {
        "images": len(manifest),
        "boxes": len(all_boxes),
        "counts": count_rows,
        "sources": dict(source_cnt),
        "split_frames": split_frame_stats,
        "actions": dict(actions),
        "scale_comparison": scale_rows,
        "sample_figure_files": picked_samples,
        "groups": len(groups),
        "python": platform.python_version(),
        "pillow": pillow_version,
        "matplotlib": matplotlib.__version__,
        "missing_pairs": 0,
        "invalid_boxes": 0,
        "duplicate_pixels": 0,
        "duplicate_box_rows": 0,
        "cross_split_groups": 0,
        "manifest_hash": sha256((DATA_DIR / "样本清单.csv").read_bytes()).hexdigest(),
    }
    (OUT_DIR / "复核结果.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
