"""读取 M2 与 M3 的本地 CSV，核对配置并导出两张图、逐轮表和来源摘要。"""
from pathlib import Path
import csv
import hashlib
import json
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

STAGE = Path(__file__).resolve().parent
M2 = STAGE.parent / "第四阶段-数据清洗与基线复现" / "outputs"
NAMES = ["yolov10n", "yolov8n", "yolov5nu"]
LABELS = ["YOLOv10n", "YOLOv8n", "YOLOv5nu"]


def read_rows(path):
    """从 UTF-8 CSV 读取数值，返回保留列名的逐轮字典列表。"""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(file)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    """核对非路径参数、学习率与三组实跑轮次；按各自原日志生成初训记录。"""
    target = STAGE / "records"
    target.mkdir(exist_ok=True)
    dirs = [M2 / "baseline_training" / "yolov10n_m2_baseline", STAGE / "runs/yolov8n", STAGE / "continued/yolov5nu"]
    configs = [yaml.safe_load((d / "args.yaml").read_text(encoding="utf-8")) for d in dirs]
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
            assert all(r[k] == ref[k] for r, ref in zip(rows, data[0]) for k in ["lr/pg0","lr/pg1","lr/pg2"])
        data.append(rows)
        measured = STAGE / "runs" / name if i == 0 else directory
        actual_config = yaml.safe_load((measured / "args.yaml").read_text(encoding="utf-8"))
        assert all(actual_config[k] == config[k] for k in config.keys() - ignored)
        memory = [r for r in read_rows(measured / "resources.csv") if r["epoch"] <= 10]
        assert [r["epoch"] for r in memory] == list(range(1,11)) and all(r["batch"] == 16 for r in memory)
        init_config = yaml.safe_load((STAGE / "runs" / name / "args.yaml").read_text(encoding="utf-8"))
        seconds = rows[-1]["time"]
        if i == 2:
            earlier = read_rows(STAGE / "runs" / name / "results.csv")
            assert earlier == rows[:2]
            seconds += earlier[-1]["time"]
        assert (directory / "weights" / "best.pt").is_file()
        details[name] = {"csv": str(source.relative_to(STAGE.parent)), "csv_sha256": digest(source),
                         "pretrained_sha256": digest(Path(init_config["model"])), "peak_gib": max(r["peak_allocated_GiB"] for r in memory),
                         "memory_epochs": len(memory), "seconds": seconds}
    details["manifest_sha256"] = digest(manifest)
    (target / "sources.json").write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")
    with (target / "epochs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", *data[0][0]])
        w.writeheader()
        for name, rows in zip(NAMES, data):
            w.writerows(dict(model=name, **r) for r in rows)
    colors = ["#084e80", "#af5818", "#277358"]
    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False})
    for key, shape, columns, titles in [
        ("loss", (2,3), [f"{s}/{term}_loss" for s in ["train","val"] for term in ["box","cls","dfl"]],
         [f"{s} · {term}" for s in ["Training","Validation"] for term in ["Box","Classification","DFL"]]),
        ("metrics", (2,2), [f"metrics/{m}(B)" for m in ["precision","recall","mAP50","mAP50-95"]],
         ["Precision","Recall","mAP@0.50","mAP@0.50:0.95"])]:
        fig, axes = plt.subplots(*shape, figsize=(9,4.2), sharex=True)
        for ax, col, title in zip(axes.flat, columns, titles):
            for label, rows, color in zip(LABELS, data, colors):
                ax.plot(range(1,11), [r[col] for r in rows], marker="o", ms=3, lw=1.6, color=color, label=label)
            ax.set_title(title, fontsize=11)
            ax.set_xticks([1,3,5,7,10])
            ax.grid(axis="y", alpha=.2)
            if key == "metrics":
                ax.set_ylim(0,1)
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
        fig.supxlabel("Epoch", fontsize=10)
        fig.tight_layout(rect=[0,.04,1,.91])
        fig.savefig(target / (key + ".png"), dpi=210)
        plt.close(fig)


if __name__ == "__main__":
    main()
