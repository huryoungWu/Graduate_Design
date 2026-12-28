"""Reproduce empirical figures from the project's cleaned data and recorded runs."""
import json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from forecasting.data import integral_channel_indices,valid_window_starts
ROOT=Path(__file__).resolve().parent
F=ROOT/'forecasting'
OUT=ROOT/'h60_figures'
OUT.mkdir(exist_ok=True)
font=Path('C:/Windows/Fonts/msyh.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'font.size':11,'text.color':'#16324a','axes.edgecolor':'#acc0cc','xtick.color':'#405669','ytick.color':'#405669'})
blue,red,green='#2463a6','#c75124','#008074'
ds='mianyang psm swat wadi wuhan'.split()
labs=['绵阳','PSM','SWaT','WADI','武汉']
def data(d,split='train'):
    p=F/'cache_clean'/d
    return np.load(p/(split+'_X.npy'),mmap_mode='r'),json.loads((p/'meta.json').read_text(encoding='utf8'))
def finish(fig,name,title,note):
    fig.text(.045,.92,title,fontsize=17,weight='bold')
    fig.text(.045,.035,note,fontsize=10,color='#455d70')
    fig.savefig(OUT/(name+'.png'),dpi=165,facecolor='white')
    plt.close(fig)
def panels(n=2,h=4.6):
    f,a=plt.subplots(1,n,figsize=(13,h))
    f.subplots_adjust(left=.075,right=.97,top=.76,bottom=.23,wspace=.34)
    return f,a
def main():
    f,a=panels(5,4.3)
    stats=[]
    for ax,d,l in zip(a,ds,labs):
        x,m=data(d)
        z=x[np.linspace(0,len(x)-1,20000,dtype=int)].astype(float)
        with np.errstate(invalid='ignore'):
            r=np.corrcoef(z.T)
        v=abs(r[np.triu_indices(len(r),1)])
        im=ax.imshow(r,cmap='RdBu_r',vmin=-1,vmax=1,interpolation='nearest')
        ax.set_title(f'{l}  ·  {len(r)} 通道')
        ax.set_xlabel(f'强相关 {sum(v>=.8)} / {np.isfinite(v).sum()} 对')
        c=np.delete(np.arange(len(r)),integral_channel_indices(d,m['features']))
        y=z[:,c]*np.array(m['scaler_scale'])[c]+np.array(m['scaler_mean'])[c]
        span=np.ptp(np.quantile(y,[.01,.99],axis=0),axis=0)
        q=np.quantile(abs(z[:,c]-np.median(z[:,c],axis=0)),[.9,.999],axis=0)
        stats.append((span[span>0],q[1,q[0]>1e-6]/q[0,q[0]>1e-6]))
    f.colorbar(im,ax=a,shrink=.62,pad=.015,ticks=[-1,0,1])
    finish(f,'coupling','同一时刻，哪些变量同步变化？','来源  cache_clean 训练段等距 20,000 行。横纵轴为原列序号，颜色为 Pearson r，强相关取 |r| ≥ 0.8。常数列配对留白，计数去除对角和重复对。')
    f,a=panels()
    for j,ax in enumerate(a):
        for i,pair in enumerate(stats):
            v=pair[j]
            ax.scatter(v,np.full(len(v),i)+np.random.default_rng(i).uniform(-.15,.15,len(v)),alpha=.6,s=21,color=blue if not j else red)
            ax.scatter(np.median(v),i,marker='D',color='#102f43',s=42)
        ax.set_xscale('log')
        ax.set_yticks(range(5),labs)
        ax.invert_yaxis()
        ax.grid(axis='x',alpha=.2)
        ax.set_title(['还原原量纲后的 P99 − P1 跨度','偏离通道中位数的绝对值  ·  P99.9 / P90'][j])
        ax.set_xlabel(['记录值跨度（对数轴）','尾部放大倍数（对数轴）'][j])
    finish(f,'scale','同一数据集内，通道尺度与尾部幅度各不相同','来源  cache_clean 训练段等距 20,000 行。每点一个非累计通道，菱形为中位数。左图排除零跨度，右图排除标准化后 P90 ≤ 0.000001。')
    f,a=panels()
    x,m=data('swat','test')
    starts=valid_window_starts(len(x),61,m['gaps']['test'])+30
    ids=[i for i,n in enumerate(m['features']) if n.startswith(('AIT','FIT','LIT'))]
    left=x[starts][:,ids]-x[starts-1][:,ids]
    right=x[starts][:,ids]-x[starts+1][:,ids]
    score=np.where((left*right>0) & (abs(left-right)<.1*np.minimum(abs(left),abs(right))),np.minimum(abs(left),abs(right)),0)
    u,v=np.unravel_index(score.argmax(),score.shape)
    t,j=starts[u],ids[v]
    for ax,d in zip(a,['swat','mianyang']):
        x,m=data(d,'test')
        if d=='mianyang':
            j=m['features'].index('泵运行4')
            ix=valid_window_starts(len(x),61,m['gaps']['test'])+30
            t=ix[np.flatnonzero((x[ix,j]!=x[ix-1,j])&(x[ix+10,j]==x[ix,j])&(x[ix-10,j]==x[ix-1,j]))[0]]
        y=x[t-30:t+31,j]*m['scaler_scale'][j]+m['scaler_mean'][j]
        print(d,t,m['features'][j],y[29:32])
        ax.plot(np.arange(-30,31)*m['sampling_seconds'],y,c=blue,drawstyle='steps-post' if d=='mianyang' else 'default')
        ax.scatter(0,y[30],color=red,zorder=3)
        ax.set_title(f'{d}   {m["features"][j]}   ·   测试行 {t}')
        ax.set_xlabel('相对事件时间（秒）')
        ax.set_ylabel('还原记录值')
    finish(f,'events','短时反转和运行状态切换具有不同的持续时间','来源  cache_clean 测试段，行号从 0 开始，各取中心前后 30 步且不跨缺口。左侧选模拟量两侧近等幅的最大反转，右侧选泵运行状态切换。')
    rows=list(csv.DictReader((F/'drift_H60.csv').open(encoding='utf-8-sig')))
    f,a=panels()
    for ax,key,title in zip(a,['W1','clipped_pct'],['通道 W1 中位数（标准化单位）','训练边界之外的观测占比（%）']):
        for split,dy,col,label in [('val',-.18,blue,'验证'),('test',.18,red,'测试')]:
            v=[(np.median if key=='W1' else np.mean)([float(r[key]) for r in rows if r['dataset']==d and r['split']==split]) for d in ds]
            bars=ax.barh(np.arange(5)+dy,v,.32,color=col,label=label)
            ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
        ax.set_yticks(range(5),labs)
        ax.invert_yaxis()
        ax.set_xlim(0,ax.get_xlim()[1]*1.25)
        ax.set_title(title)
    a[1].legend(frameon=False,loc='lower right')
    finish(f,'shift','训练边界固定，验证段与测试段的偏移并不一致','来源  forecasting/drift_H60.csv。W1 对照训练段，每段至多 20,000 行。越界率用全量行，按训练 P0.1 / P99.9 统计。武汉剔除 16 个累计量。')


def engineering():
    f,a=panels()
    for model,label,color in [('itransformer_revin','RevIN',blue),('revin_dual_drift_recovery','Drift',red)]:
        r='revin_E20_es15' if label=='RevIN' else 'drift_compare_H60'
        results=[json.loads((F/f'results_{r}/direct/{model}/{d}/H60/metrics.json').read_text(encoding='utf8')) for d in ds]
        lat=[v['latency']['median_ms'] for v in results]
        change=[100*(v['metrics']['robustness']['missing_0.10']['mae']/v['metrics']['test']['mae']-1) for v in results]
        for ax,y in zip(a,[lat,change]):
            ax.scatter(y,range(5),s=64,c=color,label=label)
            ax.set_yticks(range(5),labs)
            ax.grid(axis='y',alpha=.22)
        print(label,change)
    a[0].legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.15))
    a[0].set_title('单窗口前向延迟中位数（ms）')
    a[1].set_title('随机置零 10% 后 MAE 相对自身变化（%）')
    a[1].axvline(0,color=green,lw=1)
    finish(f,'stress','同一预测任务，速度与输入缺失敏感度都需要测量','来源  results_revin_E20_es15 与 results_drift_compare_H60 的 metrics.json。direct，H=60。右图为扰动诊断，与表 B 的相对最优比值不同。')
if __name__=='__main__':
    main()
    engineering()

