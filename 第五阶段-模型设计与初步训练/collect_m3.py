"""M3 初步训练数据核验与规范中文图表生成脚本。

读取 M2 基线日志（前 10 轮）及 M3 阶段 YOLOv8n、YOLOv5nu 实跑日志，
逐项校验数据清单哈希、统一训练超参数、逐轮学习率与显存记录，
导出 records/epochs.csv、records/sources.json 以及全中文配图
records/loss.png（图 4-1）与 records/metrics.png（图 4-2）。
"""

from pathlib import Path
import csv
import hashlib
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from ultralytics.utils import YAML as _ULTRA_YAML
except Exception:
    _ULTRA_YAML = None

# 与 M1/M2 图表保持一致的中文字体与排版规范
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

STAGE = Path(__file__).resolve().parent
M2 = STAGE.parent / "第四阶段-数据清洗与基线复现" / "outputs"
NAMES = ["yolov10n", "yolov8n", "yolov5nu"]
LABELS = ["YOLOv10n", "YOLOv8n", "YOLOv5nu"]


def load_yaml_config(path: Path) -> dict:
    """读取 Ultralytics 输出的 args.yaml 配置文件。

    参数:
        path (Path): args.yaml 文件路径。
    返回:
        dict: 解析后的超参数键值对字典。
    """
    if _ULTRA_YAML is not None:
        return _ULTRA_YAML.load(path)

    data = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        val = val.strip()
        if val in ("null", "None", "~", ""):
            parsed = None
        elif val in ("true", "True"):
            parsed = True
        elif val in ("false", "False"):
            parsed = False
        elif (val.startswith("'") and val.endswith("'")) or (val.startswith('"') and val.endswith('"')):
            parsed = val[1:-1]
        else:
            try:
                parsed = int(val)
            except ValueError:
                try:
                    parsed = float(val)
                except ValueError:
                    parsed = val
        data[key] = parsed
    return data


def read_rows(path: Path) -> list[dict]:
    """读取 UTF-8 CSV 数值表，返回保留字段名的逐轮字典列表。

    参数:
        path (Path): results.csv 或 resources.csv 路径。
    返回:
        list[dict]: 每行转换后的浮点字典列表。
    """
    with path.open(encoding="utf-8-sig", newline="") as file:
        return [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(file)]


def digest(path: Path) -> str:
    """计算指定文件的 SHA-256 十六进制摘要。

    参数:
        path (Path): 待核验文件路径。
    返回:
        str: 64 位小写 SHA-256 字符串。
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plot_loss_figure(data: list[list[dict]], out_path: Path) -> None:
    """绘制图 4-1：三种候选模型前 10 轮训练集与验证集损失曲线对比图。

    参数:
        data (list[list[dict]]): 按 NAMES 顺序排列的逐轮指标列表。
        out_path (Path): 输出 PNG 路径。
    """
    colors = ["#2B6CB0", "#D97706", "#2F855A"]
    markers = ["o", "s", "^"]
    epochs = list(range(1, 11))

    columns = [
        "train/box_loss", "train/cls_loss", "train/dfl_loss",
        "val/box_loss", "val/cls_loss", "val/dfl_loss",
    ]
    titles = [
        "(a) 训练集边界框损失 (box_loss)",
        "(b) 训练集分类损失 (cls_loss)",
        "(c) 训练集分布焦点损失 (dfl_loss)",
        "(d) 验证集边界框损失 (val/box_loss)",
        "(e) 验证集分类损失 (val/cls_loss)",
        "(f) 验证集分布焦点损失 (val/dfl_loss)",
    ]

    fig, axes = plt.subplots(2, 3, figsize=(10.6, 5.4), dpi=220, sharex=True)
    for idx, (ax, col, title) in enumerate(zip(axes.flat, columns, titles)):
        for label, rows, color, mk in zip(LABELS, data, colors, markers):
            ax.plot(
                epochs,
                [r[col] for r in rows],
                marker=mk,
                markersize=4.0,
                linewidth=1.8,
                color=color,
                label=label,
            )
        ax.axvline(3, color="#64748B", linestyle=":", linewidth=1.1, alpha=0.85, label="预热结束 (第3轮)")
        ax.set_title(title, fontsize=10.2, pad=7)
        ax.set_xticks(epochs)
        if idx % 3 == 0:
            ax.set_ylabel("损失值", fontsize=9.8)
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#9CA3AF")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9.6, bbox_to_anchor=(0.5, 0.99))
    fig.supxlabel("训练轮次 (Epoch)", fontsize=10.2, y=0.02)
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.92])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_metrics_figure(data: list[list[dict]], out_path: Path) -> None:
    """绘制图 4-2：三种候选模型前 10 轮通用验证集核心指标变化曲线。

    参数:
        data (list[list[dict]]): 按 NAMES 顺序排列的逐轮指标列表。
        out_path (Path): 输出 PNG 路径。
    """
    colors = ["#2B6CB0", "#D97706", "#2F855A"]
    markers = ["o", "s", "^"]
    epochs = list(range(1, 11))

    specs = [
        ("metrics/precision(B)", "(a) 通用验证集精确率 Precision", (0, 75)),
        ("metrics/recall(B)", "(b) 通用验证集召回率 Recall", (0, 75)),
        ("metrics/mAP50(B)", "(c) 通用验证集 mAP@0.5", (0, 70)),
        ("metrics/mAP50-95(B)", "(d) 通用验证集 mAP@0.5:0.95", (0, 42)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 5.4), dpi=220, sharex=True)
    for idx, (ax, (col, title, ylim)) in enumerate(zip(axes.flat, specs)):
        for label, rows, color, mk in zip(LABELS, data, colors, markers):
            ax.plot(
                epochs,
                [r[col] * 100.0 for r in rows],
                marker=mk,
                markersize=4.2,
                linewidth=1.8,
                color=color,
                label=label,
            )
        ax.axvline(3, color="#64748B", linestyle=":", linewidth=1.1, alpha=0.85, label="预热结束 (第3轮)")
        ax.set_title(title, fontsize=10.4, pad=7)
        ax.set_xticks(epochs)
        ax.set_ylim(*ylim)
        if idx % 2 == 0:
            ax.set_ylabel("指标值 (%)", fontsize=9.8)
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#9CA3AF")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9.6, bbox_to_anchor=(0.5, 0.99))
    fig.supxlabel("训练轮次 (Epoch)", fontsize=10.2, y=0.02)
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.92])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    """核对数据版本、超参数一致性、学习率曲线与显存记录，导出汇总数据与两幅中文图。"""
    target = STAGE / "records"
    target.mkdir(exist_ok=True)
    dirs = [
        M2 / "baseline_training" / "yolov10n_m2_baseline",
        STAGE / "runs" / "yolov8n",
        STAGE / "continued" / "yolov5nu",
    ]
    configs = [load_yaml_config(d / "args.yaml") for d in dirs]
    data = []
    details = {}
    ignored = {"model", "project", "name", "exist_ok", "save_dir", "resume"}

    manifest = Path(configs[0]["data"]).parent / "样本清单.csv"
    if not digest(manifest).startswith("c33f1183ea085722"):
        raise ValueError("数据清单与 M2 定稿不同")

    for i, (name, directory, config) in enumerate(zip(NAMES, dirs, configs)):
        if any(config.get(k) != configs[0].get(k) for k in (config.keys() | configs[0].keys()) - ignored):
            raise ValueError(f"{name} 的训练参数与 M2 不一致")
        source = directory / "results.csv"
        full = read_rows(source)
        if len(full) != [100, 10, 10][i]:
            raise ValueError(f"{name} 轮数异常")
        rows = full[:10]
        assert [r["epoch"] for r in rows] == list(range(1, 11))
        assert all(math.isfinite(v) for row in rows for v in row.values())
        if i:
            assert all(r[k] == ref[k] for r, ref in zip(rows, data[0]) for k in ["lr/pg0", "lr/pg1", "lr/pg2"])
        data.append(rows)

        measured = STAGE / "runs" / name if i == 0 else directory
        actual_config = load_yaml_config(measured / "args.yaml")
        assert all(actual_config[k] == config[k] for k in config.keys() - ignored)
        memory = [r for r in read_rows(measured / "resources.csv") if r["epoch"] <= 10]
        assert [r["epoch"] for r in memory] == list(range(1, 11)) and all(r["batch"] == 16 for r in memory)
        init_config = load_yaml_config(STAGE / "runs" / name / "args.yaml")
        seconds = rows[-1]["time"]
        if i == 2:
            earlier = read_rows(STAGE / "runs" / name / "results.csv")
            assert earlier == rows[:2]
            seconds += earlier[-1]["time"]
        assert (directory / "weights" / "best.pt").is_file()

        details[name] = {
            "csv": str(source.relative_to(STAGE.parent)),
            "csv_sha256": digest(source),
            "pretrained_sha256": digest(Path(init_config["model"])),
            "peak_gib": max(r["peak_allocated_GiB"] for r in memory),
            "memory_epochs": len(memory),
            "seconds": seconds,
        }

    details["manifest_sha256"] = digest(manifest)
    (target / "sources.json").write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")
    with (target / "epochs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", *data[0][0]])
        writer.writeheader()
        for name, rows in zip(NAMES, data):
            writer.writerows(dict(model=name, **r) for r in rows)

    plot_loss_figure(data, target / "loss.png")
    plot_metrics_figure(data, target / "metrics.png")
    print("OK: 已完成数据核验并生成全中文图表 records/loss.png 与 records/metrics.png")


if __name__ == "__main__":
    main()
