"""先用验证记录锁定四份权重及各自阈值，再做一次厨房终测。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'第六阶段-对比实验'))
from evaluate import *

def lock():
    """只读通用验证结果，选择两个改动中主指标较高的一组，保留原版。"""
    entries={}
    for n in models+list(read(B/'design.json')):
        path=(A if n in models else B)/'validation'/n
        r=read(path/'metrics.json')
        assert (path/'speed.json').exists() and r['split']=='val'
        info=traininfo(n)
        assert all(r[k]==v for k,v in info.items()) and r['batches']==[r['native']]*7
        entries[n]=dict(**info,threshold=r['opt']['t'],val_map=r['metrics'][3])
    candidate=max(read(B/'design.json'),key=lambda n:entries[n]['val_map'])
    group=[entries[n] for n in models+[candidate]]
    save(B/'locked.json',dict(time=datetime.now().isoformat(),manifest=ref['manifest_sha256'],models=group,
        best_v10=max([group[0],group[-1]],key=lambda x:x['val_map'])['name'],iou=.5,conf_floor=.001,nms_iou=.7))
def test():
    """每份权重仅一次前向遍历，阈值指标从本次预测中计算。"""
    locked=read(B/'locked.json')
    assert digest(D/'样本清单.csv')==locked['manifest']
    out=B/'kitchen'
    out.mkdir(exist_ok=False)
    for info in locked['models']:
        evaluate(info,'test',out)
    assert len({tuple(sorted(r['id'] for r in read(out/m['name']/'predictions.json'))) for m in locked['models']})==1
if __name__=='__main__':
    {'lock':lock,'test':test}[sys.argv[1]]()
