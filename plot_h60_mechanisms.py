"""Mechanism panels. Run beside plot_h60_evidence.py."""
from plot_h60_evidence import data,finish,panels,blue,green,red,F,ds,labs,plt,np,csv,valid_window_starts
from matplotlib.patches import FancyBboxPatch

def signals():
    x,m=data('swat')
    y,_=data('swat','test')
    j=m['features'].index('AIT201')
    lo,hi=np.quantile(x[:,j],[.001,.999])
    z=y[:,j]
    i=valid_window_starts(len(y),60,m['gaps']['test'])
    i=i[len(i)//2]
    w=z[i:i+60]
    b=w.clip(lo,hi)
    offset=np.median((w-b)[-15:])
    print(i,lo,hi,offset)
    f,a=panels()
    for v,lab,c in [(x[:,j],'训练',blue),(z,'测试',red)]:
        v=np.sort(v)
        a[0].plot(v,np.linspace(0,1,len(v)),label=lab,c=c)
    a[0].axvspan(lo,hi,color=green,alpha=.13,label='训练裁剪区间')
    a[0].legend(frameon=False,fontsize=9)
    a[0].set_title('训练与测试的经验累积分布')
    a[0].set_xlabel('标准化记录值')
    a[1].plot(w,label='裁剪前',color=red)
    a[1].plot(b,label='裁剪后',color=blue)
    a[1].plot(b+offset,'--',label='边界加偏移（示意）',color=green)
    a[1].axvspan(45,59,color=red,alpha=.12)
    a[1].set_title(f'最近 15 步的越界中位数 = {offset:.3f}')
    a[1].set_xlabel('历史步（阴影为估计区间）')
    a[1].legend(frameon=False,fontsize=9,loc='center')
    finish(f,'clip','SWaT  AIT201   /   先限制输入，再补回持续越界量',f'来源  cache_clean，训练 P0.1 / P99.9，测试窗口起点 {i}。虚线展示偏移幅度，实际代码把偏移加在预测输出上。')
    x,m=data('mianyang')
    j=m['features'].index('总管压力1')
    z=x[:,j]
    lo,hi=np.quantile(z,[.001,.999])
    starts=valid_window_starts(len(x),60,m['gaps']['train'])[::60]
    w=z[starts[:,None]+np.arange(60)].clip(lo,hi)
    ok=w.std(1)>1e-5
    w=w[ok]
    order=w.mean(1).argsort()
    f,a=panels()
    for q,c in [(.1,blue),(.9,red)]:
        v=w[order[int(q*len(w))]]
        for ax,t in zip(a,[v,(v-v.mean())/v.std()]):
            ax.plot(t,c=c,label=f'窗口均值 P{int(q*100)}')
            ax.set_xlabel('窗口内时间步')
    a[0].legend(frameon=False)
    a[0].set_title('逐通道裁剪后，窗口水平不同')
    a[1].set_title('各自减均值、除标准差，保留时间顺序')
    finish(f,'revin','绵阳总管压力 1   /   RevIN 如何分离局部水平和波动','来源  cache_clean 训练段。有效起点每隔 60 个取一个，排除近常数窗，按窗口均值排序取第 10、90 百分位附近两窗。')
def flow(name,title,rows,note):
    f,ax=plt.subplots(figsize=(13,4.6))
    ax.set_position([.025,.115,.95,.72])
    ax.axis('off')
    for y,row,col in zip([.72,.25],rows,[blue,green]):
        for i,txt in enumerate(row):
            x=.012+i*.25
            ax.add_patch(FancyBboxPatch((x,y-.145),.22,.29,boxstyle='round,pad=0.008,rounding_size=.02',fc=col+'0e',ec=col,lw=1.4))
            ax.text(x+.11,y,txt,ha='center',va='center',color=col,linespacing=1.6,fontsize=12)
            if i<3:ax.annotate('',(x+.245,y),(x+.225,y),arrowprops=dict(arrowstyle='->',color=col))
    finish(f,name,title,note)
def main():
    signals()
    flow('token','相同的 60 步历史   /   注意力比较的对象发生变化',[
    ['Transformer\n每步 C 个值','C → 128\n加时间位置嵌入','时间之间的注意力\n60 × 60','取最后一个表示\n128 → 60C'],
    ['iTransformer\n每变量 60 个值','60 → 128\n加变量身份嵌入','变量之间的注意力\nC × C','每个变量共享预测头\n128 → 60']],
    '来源  forecasting/models.py。省略批维，单头注意力矩阵尺寸。两者均为 3 层、8 头，输出统一为 60 步 × C 个变量。')
    flow('heads','共享编码器输出 Z   /   两个参考水平与一个门控网络',[
    ['直接分支\nZ → 60 步','乘窗口标准差\n加窗口均值','分支输出 Yd\n乘通道权重 α','两项相加得到预测\nαYd + (1−α)Yr'],
    ['残差分支\nZ → 60 步','乘窗口标准差\n加历史末值','分支输出 Yr\n乘权重 1−α','两项相加得到预测\nαYd + (1−α)Yr']],
    '来源  run_itransformer_revin_opt_offline.py。门控将末值、均值、标准差拼接，经 3C → 64 → C 与 Sigmoid 得到 α，沿 60 步共享。')
    flow('protocol','同一批预测起点   /   从单次推理到跨数据集评价',[
    ['干净历史窗口\n输入 60 步','一次前向\n输出全部 60 步','还原物理量\n逐通道计算五项误差','相对最优比值\n泛化性及跨集波动'],
    ['同一历史加扰动\n噪声或随机置零','使用同一模型\n未来目标保持干净','四种条件分别计算\n扰动 MAE','同条件比较模型\n平均比值得鲁棒性']],
    '来源  forecasting/run.py、models.py、entropy_ranking.py。延迟单独用 batch=1 测量，预热 20 次、重复 200 次，取中位数。')
    rows=list(csv.DictReader((F/'results_clip_study_L60_H60_E5_seed42/summary.csv').open(encoding='utf-8-sig')))
    f,a=panels()
    for ax,key in zip(a,['MAE','P95-APE']):
        for k,(m,col,label) in enumerate([('hybrid_loss',blue,'A 硬裁剪'),('train_clip_only',green,'B 仅训练裁剪'),('no_clip','#8174ab','C 不裁剪'),('drift_recovery',red,'D 恢复')]):
            def val(d,s):
                return float(next(r[key] for r in rows if r['dataset']==d and r['model']=='revin_dual_'+s))
            v=[100*(1-val(d,m)/val(d,'train_clip_only')) for d in ds]
            if k>=2:ax.barh(np.arange(5)+(k-2)*.23,v,.21,color=col,label=label)
        ax.axvline(0,color=blue,lw=1)
        ax.set_yticks(range(5),labs)
        ax.invert_yaxis()
        ax.set_title(key+' 相对 B 的降幅（%）')
    a[1].legend(frameon=False,fontsize=9,loc='upper right')
    finish(f,'ablation','取消测试裁剪之后，恢复模块还有多少收益？','来源  results_clip_study_L60_H60_E5_seed42。B 为零线，正值更好。B、D 共用权重，C 另训。为避免大幅度压缩横轴，A 见正文。')
if __name__=='__main__':
    main()

