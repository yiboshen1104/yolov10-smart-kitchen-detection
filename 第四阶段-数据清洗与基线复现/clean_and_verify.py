"""M2 数据清洗核验与统一预处理配置生成脚本。

输入：
    - DATA_DIR（默认 D:/大三上内容/机器学习实验/期末项目/数据集/厨房四类_训练就绪版），
      内含 images/、labels/、data.yaml、样本清单.csv、修改记录.csv。
输出（写入同级 outputs/ 目录）：
    - cleaning_summary.json：清洗前后统计、零缺失/零重复/零越界核验结果与数据集指纹。
    - cleaning_before_after.csv：清洗前后各划分与四类样本量、框数对比明细表。
    - preprocess_config.yaml：供 M2 基线与 M3–M4 三模型对比共用的统一预处理与增强配置。
"""

from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import csv
import json
import math
import platform
import sys

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path("D:/大三上内容/机器学习实验/期末项目/数据集/厨房四类_训练就绪版")
)
OUT_DIR = ROOT_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]
CLASS_ZH = ["蜈蚣", "蟑螂", "鼠类", "蛇"]
CLASS_EN = ["Centipede", "Cockroach", "mouse", "Snake"]


def read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    """读取 UTF-8-SIG 编码的 CSV 文件并返回字典列表。

    参数：
        csv_path: CSV 文件绝对路径。
    返回：
        每行对应一个字段名到字符串值映射的列表。
    """
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify_cleaned_dataset(
    data_dir: Path, manifest: list[dict[str, str]]
) -> tuple[dict, Counter, Counter]:
    """逐图校验清洗后数据集的文件配对、像素唯一性、来源组隔离与 YOLO 标签合法性。

    参数：
        data_dir: 清洗后数据集根目录。
        manifest: 样本清单.csv 解析结果列表。
    返回：
        (核验指标字典, 各划分各类的图像计数器, 各划分各类的框计数器)。
    """
    cls_img_cnt = Counter()
    cls_box_cnt = Counter()
    groups = defaultdict(set)
    hashes = set()
    total_boxes = 0
    multi_obj = Counter()

    for split in SPLITS:
        rows = [r for r in manifest if r["划分"] == split]
        for sub, col in [("images", "图片"), ("labels", "标签")]:
            actual = {
                p.name
                for p in (data_dir / sub / split).iterdir()
                if p.is_file() and p.suffix.lower() != ".cache"
            }
            expected = {r[col] for r in rows}
            if actual != expected or len(actual) != len(rows):
                raise ValueError(f"文件与清单不一致: {split}/{sub}")

    for row in manifest:
        split = row["划分"]
        img_path = data_dir / "images" / split / row["图片"]
        lbl_path = data_dir / "labels" / split / row["标签"]
        if img_path.stem != lbl_path.stem:
            raise ValueError(f"图片与标签文件名不匹配: {img_path.name}")

        with Image.open(img_path) as raw:
            im = raw.convert("RGB")
            im.load()
            pixel_hash = sha256(str(im.size).encode() + im.tobytes()).hexdigest()

        if pixel_hash != row["解码像素SHA256"]:
            raise ValueError(f"像素哈希不匹配: {img_path}")
        if pixel_hash in hashes:
            raise ValueError(f"发现完全重复图像: {img_path}")
        hashes.add(pixel_hash)

        groups[row["来源组"].casefold()].add(split)

        boxes = []
        for line in lbl_path.read_text(encoding="utf-8-sig").splitlines():
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"标签列数异常: {lbl_path}")
            cls_id = int(parts[0])
            dec_vals = tuple(map(Decimal, parts[1:]))
            xc, yc, bw, bh = map(float, dec_vals)
            if not (
                cls_id in range(4)
                and all(map(math.isfinite, (xc, yc, bw, bh)))
                and min(bw, bh) > 0
                and min(xc - bw / 2, yc - bh / 2) >= -1e-8
                and max(xc + bw / 2, yc + bh / 2) <= 1 + 1e-8
            ):
                raise ValueError(f"标注框几何越界或非法: {lbl_path}")
            boxes.append((cls_id, *dec_vals))
            cls_box_cnt[split, cls_id] += 1

        if not boxes or len(boxes) != len(set(boxes)) or len(boxes) != int(row["框数"]):
            raise ValueError(f"框数或重复框异常: {lbl_path}")
        present = sorted({b[0] for b in boxes})
        if ",".join(CLASS_EN[c] for c in present) != row["图片中的类别"]:
            raise ValueError(f"清单类别与标签不一致: {lbl_path}")
        for c in present:
            cls_img_cnt[split, c] += 1
        if len(boxes) > 1:
            multi_obj[split] += 1
        total_boxes += len(boxes)

    if any(len(v) > 1 for v in groups.values()):
        raise ValueError("检测到跨划分来源组泄漏")

    metrics = {
        "cleaned_images": len(manifest),
        "cleaned_boxes": total_boxes,
        "missing_pairs": 0,
        "corrupted_images": 0,
        "empty_labels": 0,
        "duplicate_pixels": 0,
        "cross_split_groups": 0,
        "invalid_boxes": 0,
        "duplicate_box_rows": 0,
        "unique_source_groups": len(groups),
        "multi_obj_images": dict(multi_obj),
        "manifest_sha256": sha256((data_dir / "样本清单.csv").read_bytes()).hexdigest(),
    }
    return metrics, cls_img_cnt, cls_box_cnt


def reconstruct_before_cleaning(
    after_img_cnt: Counter,
    after_box_cnt: Counter,
    after_split_totals: Counter,
    review_log: list[dict[str, str]],
) -> tuple[Counter, Counter, Counter, dict]:
    """依据修改记录.csv 精确还原 23 张疑点图处理前的各划分与四类分布。

    参数：
        after_img_cnt: 清洗后 (split, class_id) 图像计数。
        after_box_cnt: 清洗后 (split, class_id) 框计数。
        after_split_totals: 清洗后各划分图像总数。
        review_log: 修改记录.csv 解析结果列表。
    返回：
        (清洗前图像计数, 清洗前框计数, 清洗前划分总图数, 修改动作汇总)。
    """
    before_img_cnt = Counter(after_img_cnt)
    before_box_cnt = Counter(after_box_cnt)
    before_split_totals = Counter(after_split_totals)

    action_stats = Counter()
    detail_records = []

    def parse_box_classes(box_text: str) -> list[int]:
        if not box_text or not box_text.strip():
            return []
        return [int(ln.split()[0]) for ln in box_text.strip().splitlines() if ln.strip()]

    for rec in review_log:
        split = rec["划分"].strip()
        action = rec["处理"].strip()
        action_stats[action] += 1
        orig_cls = parse_box_classes(rec["原框"])
        curr_cls = parse_box_classes(rec["现框"])

        if action == "排除":
            before_split_totals[split] += 1
            for c in set(orig_cls):
                before_img_cnt[split, c] += 1
            for c in orig_cls:
                before_box_cnt[split, c] += 1
        elif action == "修框":
            for c in set(orig_cls) - set(curr_cls):
                before_img_cnt[split, c] += 1
            for c in set(curr_cls) - set(orig_cls):
                before_img_cnt[split, c] -= 1
            orig_counter = Counter(orig_cls)
            curr_counter = Counter(curr_cls)
            for c in set(orig_cls) | set(curr_cls):
                before_box_cnt[split, c] += orig_counter[c] - curr_counter[c]

        detail_records.append(
            {
                "id": rec["复核编号"],
                "split": split,
                "file": rec["图片"],
                "action": action,
                "orig_boxes": len(orig_cls),
                "curr_boxes": len(curr_cls),
                "reason": rec["原因"],
            }
        )

    return before_img_cnt, before_box_cnt, before_split_totals, {
        "counts": dict(action_stats),
        "records": detail_records,
    }


def write_preprocess_config(out_path: Path, data_dir: Path) -> dict:
    """生成 M2 基线与后续 M3–M4 三模型对比共用的统一预处理与增强 YAML 配置文件。

    参数：
        out_path: 输出 YAML 路径。
        data_dir: 清洗后数据集目录。
    返回：
        配置字典。
    """
    cfg = {
        "dataset_version": "厨房四类_训练就绪版",
        "data_yaml": str((data_dir / "data.yaml").as_posix()),
        "classes": CLASS_EN,
        "preprocessing": {
            "color_space": "RGB",
            "input_size": 640,
            "resize_mode": "letterbox_aspect_preserving",
            "pad_value": 114,
            "pixel_norm": "divide_by_255_to_0_1",
            "label_format": "yolo_normalized_xywh",
        },
        "train_augmentation": {
            "mosaic": 1.0,
            "close_mosaic": 10,
            "scale": 0.5,
            "translate": 0.1,
            "fliplr": 0.5,
            "hsv_h": 0.015,
            "hsv_s": 0.7,
            "hsv_v": 0.4,
            "mixup": 0.0,
            "degrees": 0.0,
        },
        "eval_preprocessing": {
            "random_augmentation": False,
            "resize_mode": "letterbox_aspect_preserving",
            "input_size": 640,
        },
    }
    lines = [
        "# M2 统一预处理与数据增强规范配置（供 M2 基线及 M3-M4 三模型对比共用）",
        f'dataset_version: "{cfg["dataset_version"]}"',
        f'data_yaml: "{cfg["data_yaml"]}"',
        f"classes: {CLASS_EN}",
        "preprocessing:",
        '  color_space: "RGB"',
        "  input_size: 640",
        '  resize_mode: "letterbox_aspect_preserving"',
        "  pad_value: 114",
        '  pixel_norm: "divide_by_255_to_0_1"',
        '  label_format: "yolo_normalized_xywh"',
        "train_augmentation:",
        "  mosaic: 1.0",
        "  close_mosaic: 10",
        "  scale: 0.5",
        "  translate: 0.1",
        "  fliplr: 0.5",
        "  hsv_h: 0.015",
        "  hsv_s: 0.7",
        "  hsv_v: 0.4",
        "  mixup: 0.0",
        "  degrees: 0.0",
        "eval_preprocessing:",
        "  random_augmentation: false",
        '  resize_mode: "letterbox_aspect_preserving"',
        "  input_size: 640",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg


def main() -> None:
    """执行数据清洗全量校验、清洗前后对比统计与统一预处理配置导出。"""
    manifest = read_csv_rows(DATA_DIR / "样本清单.csv")
    review_log = read_csv_rows(DATA_DIR / "修改记录.csv")

    verify_metrics, after_img_cnt, after_box_cnt = verify_cleaned_dataset(DATA_DIR, manifest)
    after_split_totals = Counter(r["划分"] for r in manifest)

    before_img_cnt, before_box_cnt, before_split_totals, review_summary = (
        reconstruct_before_cleaning(after_img_cnt, after_box_cnt, after_split_totals, review_log)
    )

    # 写出清洗前后明细对比 CSV
    rows = []
    for split in SPLITS:
        for c in range(4):
            b_i = before_img_cnt[split, c]
            a_i = after_img_cnt[split, c]
            b_b = before_box_cnt[split, c]
            a_b = after_box_cnt[split, c]
            rows.append([split, CLASS_ZH[c], b_i, a_i, a_i - b_i, b_b, a_b, a_b - b_b])

    with (OUT_DIR / "cleaning_before_after.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["划分", "类别", "清洗前图数", "清洗后图数", "图数变化", "清洗前框数", "清洗后框数", "框数变化"])
        w.writerows(rows)

    preprocess_cfg = write_preprocess_config(OUT_DIR / "preprocess_config.yaml", DATA_DIR)

    summary = {
        "python": platform.python_version(),
        "data_dir": str(DATA_DIR),
        "before_totals": {
            "images": sum(before_split_totals.values()),
            "boxes": sum(before_box_cnt.values()),
            "by_split_images": dict(before_split_totals),
            "by_split_boxes": {s: sum(before_box_cnt[s, c] for c in range(4)) for s in SPLITS},
            "by_class_images": {
                CLASS_ZH[c]: sum(before_img_cnt[s, c] for s in SPLITS) for c in range(4)
            },
            "by_class_boxes": {
                CLASS_ZH[c]: sum(before_box_cnt[s, c] for s in SPLITS) for c in range(4)
            },
        },
        "after_totals": {
            "images": sum(after_split_totals.values()),
            "boxes": sum(after_box_cnt.values()),
            "by_split_images": dict(after_split_totals),
            "by_split_boxes": {s: sum(after_box_cnt[s, c] for c in range(4)) for s in SPLITS},
            "by_class_images": {
                CLASS_ZH[c]: sum(after_img_cnt[s, c] for s in SPLITS) for c in range(4)
            },
            "by_class_boxes": {
                CLASS_ZH[c]: sum(after_box_cnt[s, c] for s in SPLITS) for c in range(4)
            },
        },
        "verify_metrics": verify_metrics,
        "review_summary": review_summary,
        "preprocess_config": preprocess_cfg,
    }
    (OUT_DIR / "cleaning_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary["before_totals"], ensure_ascii=False))
    print(json.dumps(summary["after_totals"], ensure_ascii=False))
    print("verify_metrics:", json.dumps(verify_metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
