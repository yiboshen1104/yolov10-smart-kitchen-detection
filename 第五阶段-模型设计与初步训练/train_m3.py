"""M3 初训入口。沿用 M2 的实跑参数，按 100 轮日程执行指定的前若干轮。"""
import argparse
import csv
import json
from pathlib import Path

import torch
from ultralytics import YOLO


def run(model_name, limit, output):
    """输入本地预训练模型名、截取轮数和新输出目录；写出权重、逐轮指标和显存表。"""
    stage = Path(__file__).resolve().parent
    project = stage.parent
    m2 = project / "第四阶段-数据清洗与基线复现" / "outputs" / "baseline_results.json"
    record = json.loads(m2.read_text(encoding="utf-8"))
    args = record["train_config"].copy()
    args.update(data=str(project / "数据集" / "厨房四类_训练就绪版" / "data.yaml"),
                project=str(output.resolve()), name=model_name, exist_ok=False)
    if (output / model_name).exists():
        raise FileExistsError("请选择新的输出目录，保留已有训练记录")
    weight = project / "正式实验-三模型公平对照-20261127" / "weights" / (model_name + ".pt")
    model = YOLO(str(weight))

    def reset_memory(trainer):
        """从本轮训练开始重置 CUDA 分配峰值计数。"""
        torch.cuda.reset_peak_memory_stats(trainer.device)

    def record_epoch(trainer):
        """验证完成后记录本轮显存与实际 batch；达到指定轮数时正常保存退出。"""
        epoch = trainer.epoch + 1
        path = trainer.save_dir / "resources.csv"
        # 最后框架会用最佳权重单独验证，此回调可能再次触发。
        if getattr(trainer, "_m3_recorded_epoch", 0) >= epoch:
            return
        trainer._m3_recorded_epoch = epoch
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if epoch == 1:
                writer.writerow(["epoch", "peak_allocated_GiB", "batch"])
            writer.writerow([epoch, torch.cuda.max_memory_allocated(trainer.device) / 2**30, trainer.batch_size])
        if epoch >= limit:
            trainer.stop = True

    model.add_callback("on_train_epoch_start", reset_memory)
    model.add_callback("on_fit_epoch_end", record_epoch)
    model.train(**args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["yolov10n", "yolov8n", "yolov5nu"])
    parser.add_argument("--limit", type=int, choices=range(1, 101), default=10)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "runs")
    opts = parser.parse_args()
    run(opts.model, opts.limit, opts.output)
