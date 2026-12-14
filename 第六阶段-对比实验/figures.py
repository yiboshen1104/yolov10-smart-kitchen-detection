"""输入独立验证 JSON，生成对比图、阈值图与同图检测框。"""
from evaluate import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image,ImageDraw,ImageFont
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
colors=['#14587D','#D07830','#318667']
titles=['YOLOv10n','YOLOv8n','YOLOv5nu']
def draw(path,measures,series,labels,ylabel):
    fig,ax=plt.subplots(figsize=(8.5,3.3),layout='constrained')
    x=np.arange(len(measures));w=.78/len(series)
    for i,(label,values) in enumerate(zip(labels,series)):
        bars=ax.bar(x+(i-(len(series)-1)/2)*w,values,w*.94,label=label,color=colors[i])
        ax.bar_label(bars,fmt='%.2f',padding=2,fontsize=9)
    ax.set(ylim=(0,103),ylabel=ylabel,xticks=x,xticklabels=measures)
    ax.legend(ncol=len(labels),loc='lower center',bbox_to_anchor=(.5,.98),frameon=False)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.savefig(path,dpi=300);plt.close(fig)
def panel(split,rows,ts,names,file):
    """原图上绿色为标注，橙色为过阈值预测，保留整幅视野。"""
    canvas=Image.new('RGB',(520*len(rows),425),'white')
    for i,(r,t,name) in enumerate(zip(rows,ts,names)):
        im=Image.open(D/'images'/split/r['id']).convert('RGB')
        assert im.size==tuple(r['hw'][::-1])
        f=min(510/im.width,370/im.height)
        im=im.resize((round(im.width*f),round(im.height*f)))
        dr=ImageDraw.Draw(im)
        for boxes,c in [(r['gt'],'#12FF61'),([p for p in r['pred'] if p[5]>=t],'#FF6900')]:
            for p in boxes:dr.rectangle([v*f for v in p[:4]],outline=c,width=3)
        canvas.paste(im,(i*520+(520-im.width)//2,40+(370-im.height)//2))
        ImageDraw.Draw(canvas).text((260+i*520,19),name,fill='black',font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',26),anchor='mm')
    canvas.save(file)
if __name__=='__main__':
    data=[read(A/'validation'/m/'metrics.json') for m in models]
    draw(A/'compare.png',['精确率','召回率','平均精度均值（0.5）','平均精度均值（0.5至0.95）'],[[v*100 for v in x['metrics']] for x in data],titles,'指标值（%）')
    draw(A/'threshold.png',titles,[[x['scan'][3]['f']*100 for x in data],[x['opt']['f']*100 for x in data]],['调参前','调参后'],'精确率与召回率的调和平均（%）')
    rows=[next(r for r in read(A/'validation'/m/'predictions.json') if r['id']=='000511.jpg') for m in models]
    panel('val',rows,[.25]*3,titles,A/'mice.png')
    counts=[]
    for n in models:
        net=YOLO(traininfo(n)['weight']).model
        if n=='yolov10n':net.end2end=True
        net.fuse(verbose=False)
        counts.append(sum(p.numel() for p in net.parameters()))
    print(counts)
