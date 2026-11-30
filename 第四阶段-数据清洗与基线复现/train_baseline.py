"""M2 YOLOv10n 基线训练与通用验证集评估脚本。

说明：
    - 参考教材《深度学习及其应用》实验一（YOLOv10 智能厨房四类目标检测，640输入、batch=16），
      迁移至本地 PyTorch/Ultralytics 8.4.219 GPU 环境复现 YOLOv10n 端到端基线。
    - 严格遵守 M2 阶段边界：仅使用 1196 张通用训练图训练、108 张通用验证图评估，
      不触碰 80 张厨房实拍测试集，也不开展三模型对比与优化调参。
    - 关键修正点：显式设置 cls_remap=False，避免 COCO 预训练权重中的“mouse（电脑鼠标）”
      被按类别名错误迁移至本项目的鼠类分类头。
输入：
    - 数据集：D:/大三上内容/机器学习实验/期末项目/数据集/厨房四类_训练就绪版/data.yaml
    - 预训练权重：D:/大三上内容/机器学习实验/期末项目/正式实验-三模型公平对照-20261127/weights/yolov10n.pt
输出（写入 outputs/）：
    - baseline_training/yolov10n_m2_baseline/：完整训练日志、results.csv、args.yaml、best.pt、last.pt
    - baseline_results.json：训练耗时、最佳轮次、验证集总体及四类 AP/P/R、推理速度与失败案例索引
"""

from hashlib import sha256
from pathlib import Path
import json
import platform
import time

import torch
import ultralytics
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent
DATA_YAML = Path("D:/大三上内容/机器学习实验/期末项目/数据集/厨房四类_训练就绪版/data.yaml")
DATA_DIR = DATA_YAML.parent
PRETRAINED_PT = Path(
    "D:/大三上内容/机器学习实验/期末项目/正式实验-三模型公平对照-20261127/weights/yolov10n.pt"
)
OUT_DIR = ROOT_DIR / "outputs"
TRAIN_PROJECT = OUT_DIR / "baseline_training"
RUN_NAME = "yolov10n_m2_baseline"

CLASS_ZH = ["蜈蚣", "蟑螂", "鼠类", "蛇"]
CLASS_EN = ["Centipede", "Cockroach", "mouse", "Snake"]


def compute_iou(box1: list[float], box2: list[float]) -> float:
    """计算两个 [x1, y1, x2, y2] 边界框的交并比（IoU）。"""
    ix1 = max(box1[0], box2[0])
    iy1 = max(box1[1], box2[1])
    ix2 = min(box1[2], box2[2])
    iy2 = min(box1[3], box2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def analyze_val_failures(best_pt: Path, conf_thresh: float = 0.25, iou_thresh: float = 0.50) -> dict:
    """在 108 张通用验证集上逐图统计检出、漏检（FN）、误报（FP）与定位偏差案例。

    参数：
        best_pt: 训练保存的最佳权重路径。
        conf_thresh: 诊断预测框的置信度阈值。
        iou_thresh: 判定检出命中的 IoU 阈值。
    返回：
        包含总体 TP/FP/FN、各类检出统计以及按严重度排序的失败案例明细字典。
    """
    model = YOLO(str(best_pt))
    val_img_dir = DATA_DIR / "images" / "val"
    val_lbl_dir = DATA_DIR / "labels" / "val"

    per_class = {c: {"gt": 0, "tp": 0, "fp": 0, "fn": 0} for c in range(4)}
    failure_cases = []
    all_predictions = {}

    img_files = sorted(p for p in val_img_dir.iterdir() if p.is_file())
    for img_path in img_files:
        res = model.predict(
            source=str(img_path),
            imgsz=640,
            conf=conf_thresh,
            device="0",
            verbose=False,
        )[0]
        h_img, w_img = res.orig_shape

        # 读取真实框
        lbl_path = val_lbl_dir / f"{img_path.stem}.txt"
        gts = []
        for ln in lbl_path.read_text(encoding="utf-8-sig").splitlines():
            parts = ln.split()
            c = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])
            x1 = (xc - bw / 2) * w_img
            y1 = (yc - bh / 2) * h_img
            x2 = (xc + bw / 2) * w_img
            y2 = (yc + bh / 2) * h_img
            gts.append({"cls": c, "xyxy": [x1, y1, x2, y2], "matched": False})
            per_class[c]["gt"] += 1

        # 读取预测框（按置信度降序）
        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy_list = res.boxes.xyxy.cpu().tolist()
            cls_list = res.boxes.cls.int().cpu().tolist()
            conf_list = res.boxes.conf.cpu().tolist()
            for xyxy, c, cf in sorted(
                zip(xyxy_list, cls_list, conf_list), key=lambda x: x[2], reverse=True
            ):
                preds.append({"cls": int(c), "conf": float(cf), "xyxy": xyxy, "matched": False})

        # 同类一对一贪心匹配
        tp_cnt = 0
        low_iou_hits = []
        for pr in preds:
            best_iou = 0.0
            best_gt = None
            for gt in gts:
                if not gt["matched"] and gt["cls"] == pr["cls"]:
                    iou = compute_iou(pr["xyxy"], gt["xyxy"])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt = gt
            if best_gt is not None and best_iou >= iou_thresh:
                best_gt["matched"] = True
                pr["matched"] = True
                per_class[pr["cls"]]["tp"] += 1
                tp_cnt += 1
                if best_iou < 0.70:
                    low_iou_hits.append(round(best_iou, 3))

        fp_list = [pr for pr in preds if not pr["matched"]]
        fn_list = [gt for gt in gts if not gt["matched"]]
        for pr in fp_list:
            per_class[pr["cls"]]["fp"] += 1
        for gt in fn_list:
            per_class[gt["cls"]]["fn"] += 1

        all_predictions[img_path.name] = {
            "gts": [{"cls": g["cls"], "xyxy": [round(v, 1) for v in g["xyxy"]]} for g in gts],
            "preds": [
                {
                    "cls": p["cls"],
                    "conf": round(p["conf"], 4),
                    "xyxy": [round(v, 1) for v in p["xyxy"]],
                    "matched": p["matched"],
                }
                for p in preds
            ],
        }

        if fp_list or fn_list:
            # 判断是否有错类（预测框与未命中真值框 IoU>=0.5 但类别不同）
            miscls = []
            for pr in fp_list:
                for gt in fn_list:
                    if compute_iou(pr["xyxy"], gt["xyxy"]) >= 0.50:
                        miscls.append(f"{CLASS_ZH[gt['cls']]}误判为{CLASS_ZH[pr['cls']]}")
            failure_cases.append(
                {
                    "file": img_path.name,
                    "gt_classes": sorted({CLASS_ZH[g["cls"]] for g in gts}),
                    "gt_count": len(gts),
                    "tp": tp_cnt,
                    "fp": len(fp_list),
                    "fn": len(fn_list),
                    "miscls": miscls,
                    "low_iou_hits": low_iou_hits,
                    "max_fp_conf": round(max((p["conf"] for p in fp_list), default=0.0), 4),
                }
            )

    failure_cases.sort(key=lambda x: (x["fn"], x["fp"], x["max_fp_conf"]), reverse=True)
    return {
        "conf_thresh": conf_thresh,
        "iou_thresh": iou_thresh,
        "per_class": {CLASS_ZH[c]: per_class[c] for c in range(4)},
        "total_gt": sum(v["gt"] for v in per_class.values()),
        "total_tp": sum(v["tp"] for v in per_class.values()),
        "total_fp": sum(v["fp"] for v in per_class.values()),
        "total_fn": sum(v["fn"] for v in per_class.values()),
        "failure_image_count": len(failure_cases),
        "failure_cases": failure_cases,
        "predictions": all_predictions,
    }


def main() -> None:
    """运行 YOLOv10n 100 轮基线训练、验证集指标评测与失败案例初查。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU，请检查 PyTorch CUDA 环境。")

    train_args = {
        "data": str(DATA_YAML),
        "epochs": 100,
        "batch": 16,
        "imgsz": 640,
        "device": "0",
        "workers": 0,
        "optimizer": "SGD",
        "lr0": 0.01,
        "lrf": 0.01,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        "seed": 20261130,
        "deterministic": True,
        "cls_remap": False,
        "amp": True,
        "patience": 0,
        "mosaic": 1.0,
        "close_mosaic": 10,
        "scale": 0.5,
        "translate": 0.1,
        "fliplr": 0.5,
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "project": str(TRAIN_PROJECT),
        "name": RUN_NAME,
        "exist_ok": True,
        "verbose": False,
    }

    print("开始 YOLOv10n M2 基线训练，参数:", json.dumps(train_args, ensure_ascii=False))
    model = YOLO(str(PRETRAINED_PT))
    t0 = time.perf_counter()
    model.train(**train_args)
    train_seconds = time.perf_counter() - t0

    run_dir = TRAIN_PROJECT / RUN_NAME
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"未找到训练输出权重: {best_pt}")

    # 独立在 108 张通用验证集上复测最终 best.pt
    best_model = YOLO(str(best_pt))
    val_res = best_model.val(
        data=str(DATA_YAML),
        split="val",
        imgsz=640,
        batch=16,
        device="0",
        workers=0,
        verbose=False,
    )

    # 读取 results.csv 确定最佳轮次与末轮表现
    import csv

    csv_rows = []
    with (run_dir / "results.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            csv_rows.append({k.strip(): v.strip() for k, v in r.items()})

    best_row = max(csv_rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    best_epoch = int(float(best_row["epoch"]))

    # 统计模型参数量与失败案例
    n_params = sum(p.numel() for p in best_model.model.parameters())
    failure_info = analyze_val_failures(best_pt, conf_thresh=0.25, iou_thresh=0.50)

    class_metrics = []
    for c in range(4):
        p_c, r_c, ap50_c, ap95_c = val_res.box.class_result(c)
        class_metrics.append(
            {
                "class_id": c,
                "class_zh": CLASS_ZH[c],
                "class_en": CLASS_EN[c],
                "precision": round(float(p_c), 4),
                "recall": round(float(r_c), 4),
                "ap50": round(float(ap50_c), 4),
                "ap50_95": round(float(ap95_c), 4),
            }
        )

    results = {
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0),
            "ultralytics": ultralytics.__version__,
        },
        "model": {
            "name": "YOLOv10n",
            "pretrained_weight": str(PRETRAINED_PT),
            "pretrained_sha256": sha256(PRETRAINED_PT.read_bytes()).hexdigest(),
            "best_weight": str(best_pt),
            "best_sha256": sha256(best_pt.read_bytes()).hexdigest(),
            "params": n_params,
            "params_m": round(n_params / 1e6, 3),
            "end2end": bool(getattr(best_model.model, "end2end", True)),
        },
        "train_config": train_args,
        "timing": {
            "train_seconds": round(train_seconds, 2),
            "train_minutes": round(train_seconds / 60.0, 2),
            "best_epoch": best_epoch,
            "total_epochs": len(csv_rows),
            "val_speed_ms": {k: round(float(v), 3) for k, v in val_res.speed.items()},
        },
        "val_overall": {
            "images": 108,
            "boxes": 115,
            "precision": round(float(val_res.box.mp), 4),
            "recall": round(float(val_res.box.mr), 4),
            "map50": round(float(val_res.box.map50), 4),
            "map50_95": round(float(val_res.box.map), 4),
        },
        "val_per_class": class_metrics,
        "failure_diagnosis_conf025": {
            k: v for k, v in failure_info.items() if k != "predictions"
        },
    }

    (OUT_DIR / "baseline_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "val_predictions_conf025.json").write_text(
        json.dumps(failure_info["predictions"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("基线训练与验证全部完成！")
    print(json.dumps(results["val_overall"], ensure_ascii=False))
    print(json.dumps(results["val_per_class"], ensure_ascii=False))
    print("训练耗时(分钟):", results["timing"]["train_minutes"], "最佳轮次:", best_epoch)


if __name__ == "__main__":
    main()
