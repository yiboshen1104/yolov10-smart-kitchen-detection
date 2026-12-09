"""用第十轮 last.pt 在通用验证集评估，保存各模型的实际后处理路径与权重指纹。"""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from ultralytics import YOLO

STAGE = Path(__file__).resolve().parent
DATA = STAGE.parent / "数据集" / "厨房四类_训练就绪版" / "data.yaml"


def evaluate(name, run, output):
    """输入模型名、十轮训练目录与输出目录；逐批核对模式，输出验证 JSON。"""
    checkpoint = run / "weights" / "last.pt"
    with (run / "results.csv").open(encoding="utf-8-sig") as file:
        epochs = [int(row["epoch"]) for row in csv.DictReader(file)]
    assert epochs == list(range(1, 11))
    model = YOLO(str(checkpoint))
    assert model.names == {0:"Centipede", 1:"Cockroach", 2:"mouse", 3:"Snake"}
    assert list(model.ckpt["train_results"]["epoch"]) == epochs
    end_to_end = name == "yolov10n"
    modes = []
    counts = []

    def check_batch(validator):
        """在真实验证批次开始时核对模式，而非从配置文件推断。"""
        assert bool(validator.end2end) == end_to_end and validator.args.nms is (not end_to_end)
        modes.append(bool(validator.end2end))

    model.add_callback("on_val_batch_start", check_batch)
    model.add_callback("on_val_end", lambda v: counts.append(v.seen))
    if (output / name).exists():
        raise FileExistsError(output / name)
    result = model.val(data=str(DATA), split="val", imgsz=640, batch=16, workers=0,
                       device="0", nms=not end_to_end, project=str(output), name=name,
                       plots=False, verbose=False)
    assert counts == [108] and modes and result.nt_per_class.tolist() == [34, 22, 29, 30]
    assert sum(result.nt_per_image.tolist()) == 108
    metrics = dict(zip(("precision","recall","map50","map5095"),
                       map(float, result.mean_results())))
    assert all(math.isfinite(v) for v in metrics.values())
    report = dict(model=name, epoch=10, split="val", images=counts[0], boxes=int(sum(result.nt_per_class)),
                  checkpoint=str(checkpoint), sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                  nms=not end_to_end, end2end=modes[0], verified_batches=len(modes),
                  metrics=metrics, class_ap5095=result.box.maps.tolist())
    (output / name / "receipt.json").write_text(json.dumps(report,indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STAGE / "validation10")
    opts=parser.parse_args()
    for model_name in ("yolov10n","yolov8n","yolov5nu"):
        base = "continued" if model_name == "yolov5nu" else "runs"
        evaluate(model_name, STAGE / base / model_name, opts.output.resolve())
