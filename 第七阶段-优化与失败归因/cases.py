"""从终测 JSON 提取逐图匹配明细并画图，不调用模型。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'第六阶段-对比实验'))
from figures import panel
from evaluate import *
def archive():
    """每份预测按已锁定阈值汇总，保留所有未匹配的框与低分候选。"""
    for m in read(B/'locked.json')['models']:
        path=B/'kitchen'/m['name'];t=m['threshold']
        rows=read(path/'predictions.json')
        assert score(rows,t)==read(path/'metrics.json')['opt']
        detail=[]
        for r in rows:
            hits,fp,fn=match(r,t)
            detail.append(dict(id=r['id'],hits=hits,fp=fp,fn=[r['gt'][j] for j in fn]))
        save(path/'matches.json',detail)
    ids=['001294','001191','001269']
    cases=[next(r for r in rows if r['id']==s+'.jpg') for s in ids]
    for r in cases:
        p=r['pred'][0];g=r['gt'][0]
        print(r['id'],r['hw'],g,p,iou(g,p))
    panel('test',cases,[t]*3,ids,B/'cases.png')
if __name__=='__main__':archive()
