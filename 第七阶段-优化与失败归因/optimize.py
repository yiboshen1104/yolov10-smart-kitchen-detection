"""按 M2 训练参数独立启动两组优化，使用同一预训练权重。"""
import sys,json,subprocess
from pathlib import Path
B=Path(__file__).resolve().parent
A=B.parent/'第六阶段-对比实验'
sys.path.insert(0,str(A))
from evaluate import read,base,save,models,digest,ref,D,YOLO,torch

def train(name):
    """输入单因素组名，输出 100 轮权重、训练曲线与峰值显存。"""
    cfg=base['train_config'].copy()
    change=read(B/'design.json')[name]
    assert len(change)==1 and not (B/'runs'/name).exists()
    cfg.update(change)
    cfg.update(project=str(B/'runs'),name=name,exist_ok=False)
    assert digest(D/'样本清单.csv')==ref['manifest_sha256']
    w=Path(base['model']['pretrained_weight'])
    assert digest(w)==ref['yolov10n']['pretrained_sha256']
    net=YOLO(str(w))
    def start(t):
        assert t.batch_size==16
        torch.cuda.reset_peak_memory_stats(t.device)
    seen=set()
    def finish(t):
        k=t.epoch+1
        if k in seen or k>100:return
        seen.add(k)
        with (t.save_dir/'resources.csv').open('a') as f:
            if k==1: print('epoch,peak_allocated_GiB,batch',file=f)
            print(k,torch.cuda.max_memory_allocated(t.device)/2**30,t.batch_size,sep=',',file=f)
    net.add_callback('on_train_epoch_start',start)
    net.add_callback('on_fit_epoch_end',finish)
    net.train(**cfg)
if __name__=='__main__':
    if len(sys.argv)>1: train(sys.argv[1])
    else:
        assert all((A/'validation'/m/'speed.json').exists() for m in models)
        design={'size768':{'imgsz':768},'scale075':{'scale':.75}}
        save(B/'design.json',design)
        for n in design:
            with (B/(n+'.log')).open('x') as f:
                subprocess.run([sys.executable,'-Bu',__file__,n],stdout=f,stderr=subprocess.STDOUT,check=True)
        subprocess.run([sys.executable,'-Bu',str(A/'evaluate.py'),*design],check=True)
