"""从项目根目录运行。M4、M5 共用原生验证；终测只能由锁定清单驱动。"""
from pathlib import Path
from hashlib import sha256
from datetime import datetime
import csv,json,sys,time,statistics
import torch,cv2
from ultralytics.utils import YAML
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator

A=Path(__file__).resolve().parent
R=A.parent
B=R/'第七阶段-优化与失败归因'
D=R/'数据集/厨房四类_训练就绪版'
def read(p): return json.loads(p.read_text(encoding='utf8'))
def save(p,x):
    with p.open('x',encoding='utf8') as f: json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def digest(p): return sha256(p.read_bytes()).hexdigest()
base=read(R/'第四阶段-数据清洗与基线复现/outputs/baseline_results.json')
ref=read(R/'第五阶段-模型设计与初步训练/records/sources.json')
models=['yolov10n','yolov8n','yolov5nu']
grid=[.10,.15,.20,.25,.30,.35,.40,.50]
def iou(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]))
    h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    return w*h/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h)
def match(row,t):
    """输入单图原像素 xyxy、类别、置信度。高分优先，同类一对一匹配。"""
    g=row['gt']; left=set(range(len(g))); hits=[]; fp=[]
    for p in sorted(row['pred'],key=lambda x:-x[5]):
        if p[5]<t: break
        v,j=max(((iou(p,g[j]),j) for j in left if p[4]==g[j][4]),default=(0,-1))
        if v>=.5: hits.append((j,p,v));left.remove(j)
        else: fp.append(p)
    return hits,fp,sorted(left)
def score(rows,t):
    """汇总微平均指标和逐类 TP、FP、FN。"""
    counts=[[0,0,0] for _ in range(4)]
    for row in rows:
        hits,fp,fn=match(row,t)
        for j,p,v in hits: counts[int(p[4])][0]+=1
        for p in fp: counts[int(p[4])][1]+=1
        for j in fn: counts[int(row['gt'][j][4])][2]+=1
    a,b,c=map(sum,zip(*counts))
    return dict(t=t,tp=a,fp=b,fn=c,p=a/max(1,a+b),r=a/(a+c),f=2*a/(2*a+b+c),counts=counts)
def traininfo(name):
    """对照 M2 参数、权重指纹与 100 轮 CSV，返回实际最佳轮及显存记录。"""
    orig=name if name in models else 'yolov10n'
    run=Path(base['model']['best_weight']).parents[1] if name==models[0] else (A if name in models else B)/'runs'/name
    w=run/'weights/best.pt'
    if name==models[0]: assert digest(w)==base['model']['best_sha256']
    cfg=YAML.load(run/'args.yaml')
    change={} if name in models else read(B/'design.json')[name]
    assert len(change)==int(name not in models)
    for k,v in (base['train_config']|change).items():
        if k not in ('project','name','exist_ok','device'): assert cfg[k]==v,(name,k,cfg[k],v)
    assert digest(Path(cfg['model']))==ref[orig]['pretrained_sha256']
    assert digest(D/'样本清单.csv')==ref['manifest_sha256']
    rows=list(csv.DictReader((run/'results.csv').open(encoding='utf-8-sig')))
    assert [int(r['epoch']) for r in rows]==list(range(1,101))
    best=max(rows,key=lambda r:float(r['metrics/mAP50-95(B)']))
    peak=None
    if (run/'resources.csv').exists():
        mem=list(csv.DictReader((run/'resources.csv').open()))
        assert len(mem)==100 and all(int(r['batch'])==16 for r in mem)
        peak=max(float(r['peak_allocated_GiB']) for r in mem)
    return dict(name=name,weight=str(w),sha=digest(w),epoch=int(best['epoch']),size=cfg['imgsz'],native=orig=='yolov10n',
                train_map=float(best['metrics/mAP50-95(B)']),seconds=float(rows[-1]['time']),peak=peak,
                finished=datetime.fromtimestamp((run/'results.csv').stat().st_mtime).isoformat(timespec='seconds'))
def speed(info,rows):
    """验证图解码后逐张传入，预热 5 张，记录同步调用时延与框架三段耗时。"""
    m=YOLO(info['weight']); native=info['native']; modes=[]; times=[]
    def check(p):
        assert bool(p.model.end2end)==native and p.args.nms is (not native)
        modes.append(native)
    m.add_callback('on_predict_batch_start',check)
    for i,x in enumerate(rows[:5]+rows):
        im=cv2.imdecode(__import__('numpy').fromfile(D/'images/val'/x['id'],dtype='uint8'),1)
        assert im is not None
        torch.cuda.synchronize();tic=time.perf_counter()
        r=m.predict(im,device=0,batch=1,imgsz=info['size'],rect=False,nms=not native,conf=.25,iou=.7,verbose=False,save=False)[0]
        torch.cuda.synchronize();elapsed=(time.perf_counter()-tic)*1000
        if i>=5: times.append(dict(total=elapsed,**r.speed))
    assert len(modes)==113
    return {k:statistics.mean(x[k] for x in times) for k in times[0]},times
def evaluate(info,split,out):
    """同一次验证保留逐图预测和真值，验证集选阈值，测试集只读锁定值。"""
    assert split in ('val','test')
    test=split=='test'; name=info['name'];native=info['native']; rows=[]; modes=[]
    path=out/name
    assert not path.exists() and digest(Path(info['weight']))==info['sha']
    m=YOLO(info['weight'])
    assert m.names=={0:'Centipede',1:'Cockroach',2:'mouse',3:'Snake'}
    params=sum(p.numel() for p in m.model.parameters())
    class Capture(DetectionValidator):
        def update_metrics(self,preds,batch):
            super().update_metrics(preds,batch)
            for i,p in enumerate(preds):
                g=self._prepare_batch(i,batch); pred=self.scale_preds(p,g)
                boxes=self.scale_preds(g,g)['bboxes']
                gt=torch.cat([boxes,g['cls'][:,None]],1).cpu().tolist()
                pr=torch.cat([pred['bboxes'],p['cls'][:,None],p['conf'][:,None]],1).cpu().tolist()
                rows.append(dict(id=Path(g['im_file']).name,hw=g['ori_shape'],gt=gt,pred=pr))
    def check(v):
        assert bool(v.end2end)==native and v.args.nms is (not native)
        modes.append(native)
    m.add_callback('on_val_batch_start',check)
    res=m.val(validator=Capture,data=str(D/'data.yaml'),split=split,batch=16,workers=0,device='0',
        imgsz=info['size'],conf=.001,iou=.7,nms=not native,plots=False,verbose=False,project=str(out),name=name)
    save(path/'predictions.json',rows)
    assert len(rows)==len(set(x['id'] for x in rows))==(80 if test else 108) and len(modes)==(5 if test else 7)
    assert sum(len(x['gt']) for x in rows)==(81 if test else 115)
    if not test: assert res.nt_per_class.tolist()==[34,22,29,30]
    scans=[score(rows,t) for t in ([info['threshold']] if test else grid)]
    opt=max(scans,key=lambda x:(x['f'],x['r'],-abs(x['t']-.25)))
    record=dict(**info,split=split,params=params,batches=modes,metrics=list(map(float,res.mean_results())),
                ap=res.box.maps.tolist(),ap50=res.box.ap50.tolist(),speed16=res.speed,scan=scans,opt=opt,
                measured=datetime.now().isoformat(timespec='seconds'))
    save(path/'metrics.json',record)
    if not test:
        avg,times=speed(info,rows)
        save(path/'speed.json',dict(mean=avg,detail=times))
    print(name,record['metrics'],opt,flush=True)
if __name__=='__main__':
    for name in sys.argv[1:] or models:
        evaluate(traininfo(name),'val',(A if name in models else B)/'validation')

