"""Clean-cache shift diagnostics, H60. Run from any directory."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
from scipy.stats import ks_2samp,wasserstein_distance
from forecasting.data import integral_channel_indices,valid_window_starts

root=Path(__file__).resolve().parent/'forecasting'
ds='mianyang psm swat wadi wuhan'.split()
def distances(x,y):
    return ks_2samp(x,y,method='asymp').statistic,wasserstein_distance(x,y)

def sample(x):
    return x[np.random.default_rng(42).choice(len(x),min(len(x),20000),replace=False)]

def dynamics(x,gaps,cols,lo,hi):
    starts=valid_window_starts(len(x),120,gaps)
    starts=starts[np.linspace(0,len(starts)-1,min(3000,len(starts))).astype(int)]
    w=x[starts[:,None]+np.arange(120)][:,:,cols]
    last=w[:,59:60]
    hard=np.clip(last,lo,hi)
    delta=w[:,45:60]-np.clip(w[:,45:60],lo,hi)
    offset=np.median(delta,axis=1,keepdims=True)
    return [np.abs(w[:,60:]-pred).mean(axis=(0,1),dtype=float)
            for pred in (last,hard,hard+offset)]

def main():
    for x,y,k,w in [([1,2,3],[1,2,3],0,0),([1,2,3],[2,3,4],1/3,1),
                     ([1,1,2,2],[1,2,2,3],.25,.5),([1,2,3],[2,3],1/3,.5)]:
        np.testing.assert_allclose(distances(x,y),(k,w))
    rows=[]
    for d in ds:
        p=root/'cache_clean'/d
        meta=json.loads((p/'meta.json').read_text(encoding='utf8'))
        names=meta['features']
        cols=np.delete(np.arange(len(names)),integral_channel_indices(d,names))
        tr=np.load(p/'train_X.npy',mmap_mode='r')
        ref=sample(tr)[:,cols]
        # Exact quantiles, in blocks to bound memory.
        lo,hi=np.concatenate([np.quantile(tr[:,c],[.001,.999],axis=0) for c in np.array_split(cols,8)],axis=1)
        base=dynamics(tr,meta['gaps']['train'],cols,lo,hi)[0]
        for split in ('val','test'):
            x=np.load(p/(split+'_X.npy'),mmap_mode='r')
            labels=np.load(p/(split+'_y.npy')).reshape(-1)
            assert len(labels)==len(x)
            dyn,hard,corrected=dynamics(x,meta['gaps'][split],cols,lo,hi)
            for name,z in [(split,x)]+([('test_y0',x[labels==0])] if split=='test' and labels.any() else []):
                v=sample(z)[:,cols]
                out=np.zeros(len(cols))
                for i in range(0,len(z),50000):
                    block=z[i:i+50000,cols]
                    out+=((block<lo)|(block>hi)).sum(0)
                for j,c in enumerate(cols):
                    k,w=distances(ref[:,j],v[:,j])
                    rows.append([d,name,names[c],len(z),len(v),k,w,float(v[:,j].mean()-ref[:,j].mean()),100*out[j]/len(z),base[j],*[u[j] if name==split else np.nan for u in (dyn,hard,corrected)]])
    a=pd.DataFrame(rows,columns='dataset split feature rows sample KS W1 mean_shift clipped_pct train_naive_mae split_naive_mae hard_mae corrected_mae'.split())
    a.to_csv(root/'drift_H60.csv',index=False,encoding='utf-8-sig')
    for (d,s),v in a.groupby(['dataset','split']):
        print(d,s,len(v),*[round(t,4) for t in (v.KS.median(),(v.KS>=.3).mean(),v.W1.median(),v.W1.quantile(.9),v.clipped_pct.mean(),v.split_naive_mae.mean()/v.train_naive_mae.mean())],v.nlargest(2,'W1').feature.tolist())
if __name__=='__main__':
    main()
