from studio.bt_probe import *
from mod_model import watershed
def sha(x):return hashlib.sha256(x.tobytes()).hexdigest()[:12]
def run():
    k='C2bis_AF555';m=cat[k];p=A/('sim2_'+k)
    st=np.load(p/'truth.npz')['stack']
    seed=int(pd.read_csv(p/'raw_5_1.csv').iloc[0].seed)
    b=noisy(st,m,5,seed)
    rows=[];keep=[];dx,s,r=sampling(m)
    for i in range(24):
        cc,op,v,route,t=region(b,m,mode='raw')
        dist=core_distance(cc>0,dx)
        ids,mk,n=split(cc,v,dx,r,s,'final')
        l=eligible(ids,dx,r)[0]
        g=cv2.magnitude(cv2.Sobel(v,-1,1,0),cv2.Sobel(v,-1,0,1))
        count=np.bincount(cc[mk>0],minlength=int(cc.max())+1)
        w=watershed(-dist,mk,mask=(count[cc]>1)&(cc>0))
        keep.append((v,dist,ids,g,w,mk,cc))
        rows.append(dict(repeat=i,threshold=t,count=len(np.unique(l))-1,raw=sha(b),region=sha(cc),v=sha(v),dist=sha(dist),markers=sha(mk),gradient=sha(g),grad_cut=core.threshold_otsu(g[::4,::4]),watershed=sha(w),split=sha(ids),measured=sha(l)))
    df=pd.DataFrame(rows);df.to_csv(B/'repeat.csv',index=False)
    print(df.nunique());print(df.groupby(['split','count']).size())
    for q in keep:
        if np.array_equal(q[2],keep[0][2]):continue
        print('differences',[np.count_nonzero(a!=b) for a,b in zip(keep[0],q)])
        diff=q[2]!=keep[0][2]
        print('maxdiff',np.max(abs(q[0]-keep[0][0])),np.max(abs(q[1]-keep[0][1])),np.unique(q[-1][diff]))
        png(B/'repeat.png',np.hstack([overlay(b[1],l[2]) for l in [keep[0],q]]))
        break
if __name__=='__main__':run()
