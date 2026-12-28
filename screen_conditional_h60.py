"""Exploratory conditional drift screen. No model fitting or test-time adaptation."""
from analyze_drift_h60 import root,ds,integral_channel_indices,valid_window_starts,np,pd,json

def windows(path,meta,split):
    x=np.load(path/(split+'_X.npy'),mmap_mode='r')
    pos=valid_window_starts(len(x),120,meta['gaps'][split])
    pos=pos[pos%120==0]
    if split=='test':
        y=np.load(path/'test_y.npy').reshape(-1)
        pos=pos[(y[pos[:,None]+np.arange(120)]==0).all(1)]
    # first and second chronological halves, split before label filtering
    idx=np.searchsorted(pos,len(x)//2)
    w=np.lib.stride_tricks.sliding_window_view(x,120,axis=0)
    return w,pos[:idx][pos[:idx]+120<=len(x)//2],pos[idx:]

def summary(w,pos,c):
    a=w[pos,c,:].astype(float)
    h=a[:,:60]
    return np.column_stack([h[:,-1],h.mean(1),h[:,40:].mean(1)-h[:,:20].mean(1),h.std(1),a[:,60:].mean(1)-h[:,-1]])

def main():
    rows=[]
    for d in ds:
        p=root/'cache_clean'/d
        m=json.loads((p/'meta.json').read_text(encoding='utf8'))
        tr,a,b=windows(p,m,'train')
        te,u,v=windows(p,m,'test')
        print(d,len(a),len(b),len(u),len(v))
        for c,name in enumerate(m['features']):
            if c in integral_channel_indices(d,m['features']):continue
            groups=[summary(w,pos,c) for w,pos in [(tr,a),(tr,b),(te,u),(te,v)]]
            # cap historical mismatch per feature in training-standardized units
            for width in [.2,.1]:
                stats=[]
                for z in groups:
                    key=np.floor(z[:,:4]/width+.5).astype(int)
                    t=pd.DataFrame(key)
                    t['response']=z[:,4]
                    s=t.groupby([0,1,2,3]).response.agg(['mean','size'])
                    stats.append(s[s['size']>=10])
                g=pd.concat(stats,axis=1,keys=list('abuv'),join='inner')
                if g.empty:continue
                n=g.xs('size',axis=1,level=1)
                weights=n.min(axis=1)
                def avg(z):return np.average(z,weights=weights)
                mu=g.xs('mean',axis=1,level=1)
                base=mu.a-mu.b
                x=mu.u-mu.b
                y=mu.v-mu.b
                rows.append([d,name,width,len(g),weights.sum(),min(n.u.sum()/len(u),n.v.sum()/len(v)),avg(abs(base)),avg(x),avg(y),avg(np.where(x*y>0,np.minimum(abs(x),abs(y)),0))])
    z=pd.DataFrame(rows,columns='dataset channel width bins matched coverage train_gap first second consistent'.split())
    z.to_csv(root/'conditional_screen.csv',index=False,encoding='utf-8-sig')
    for d,v in z.groupby('dataset'):
        t=v[(v.matched>=40)&(v.coverage>=.1)]
        t=t[t.duplicated('channel',keep=False)]
        print(d,len(t)//2)
        s=t.assign(excess=t.consistent-t.train_gap).groupby('channel').excess.min()
        print(t[t.channel.isin(s.nlargest(2).index)].round(4).to_string(index=False,header=False))
if __name__=='__main__':main()
