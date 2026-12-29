"""One locked challenge. Candidate masks separate from release labels."""
from studio.final_verify import *
from studio.refinement import evidence
from eval_metrics import compare_one,measure
import final_hold as sim
from matplotlib.figure import Figure
def challenge(st,m):
    dx,s,r=sampling(m)
    d=run0(st,m,mode='raw')
    old=d['measured'];out=old.copy()
    if m.key=='C3_AF555':
        # Keep all observed detections. Score a separate subset with bilateral Z support.
        support=[]
        for a in st[::2]:
            _,_,v,_,t=region(a[None],m,mode='raw')
            use=np.bincount(old[v<=t],minlength=int(old.max())+1)
            support.append(2*use>np.bincount(old.ravel()))
        out[~(support[0]&support[1])[old]]=0
        return old,out
    bright=m.key=='C1_Bright'
    lab=old if bright else evidence(st,m,d)[0]
    v=blur(st[0].astype('f'),s)*(-1 if bright else 1)
    pad=max(1,round(r/dx));v-=blur(v,4*pad)
    for i,sl in enumerate(nd.find_objects(lab),1):
        if not sl or (not bright and i<=old.max()):continue
        roi=tuple(slice(max(0,a.start-pad-2),min(h,a.stop+pad+2)) for a,h in zip(sl,v.shape))
        x=lab[roi]==i;u=v[roi];dist=nd.distance_transform_edt(~x)
        ring=(dist>0)&(dist<=pad);lo=np.median(u[x]);hi=np.median(u[ring])
        rim=core.surface(x)
        dy,dd=np.gradient(blur((dist-nd.distance_transform_edt(x)).astype('f'),s))
        y,b=np.where(rim);norm=np.maximum(.01,np.hypot(dy[y,b],dd[y,b]))
        h=np.array([-pad,pad])[:,None]
        w=nd.map_coordinates(u,[y+h*dy[y,b]/norm,b+h*dd[y,b]/norm],order=1,mode='nearest')
        ok=hi>lo and lo<0 and (w[1]>w[0]).mean()>=.75
        if bright:
            if not ok:out[roi][x]=0
        elif ok:
            # Limited growth to the local half-contrast level, without bridging neighbors.
            y=nd.binary_propagation(x,mask=x|(ring&(u<(hi+lo)/2)))
            if (nd.binary_dilation(y)&(out[roi]>0)).any():continue
            if nd.label(~x)[1]!=nd.label(~y)[1] or y[[0,-1]].any() or y[:,[0,-1]].any():continue
            out[roi][y]=i
    return old,eligible(out,dx,r)[0]
def run():
    seed0=68219531
    (V/'challenge_lock.json').write_text(json.dumps(dict(seed=seed0,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))
    sim.policy['seed']=seed0;rows=[]
    fig=Figure(figsize=(14,9),layout='constrained');axes=fig.subplots(2,3)
    for j in [0,1,4]:
        k=fields[j]['key'];m=cat[k]
        a,gt,*_=sim.simulate(j,1)
        np.savez_compressed(V/f'fresh_{k}.npz',raw=a,truth=gt)
        for rate in [0,10]:
            st=filtered(noisy(a,m,rate,671000+100*j+rate),m,'auto')
            for name,l in zip(['Modular','Challenge'],challenge(st,m)):
                row=compare_one(gt,l,measure(gt,m.dx),measure(l,m.dx),core.surface(l>0),core.surface(gt>0),m,dict(key=k,rate=rate,method=name),[])[0]
                rows.append(row)
        if j==4:continue
        a=np.load(D/k/'in0.npz')['clean']
        old,out=challenge(a[None],m)
        print(k,len(np.unique(old))-1,len(np.unique(out))-1,np.setdiff1d(out,old),flush=True)
        np.savez_compressed(V/f'challenge_{k}.npz',observed=old,trial=out)
        for ax,l,title in zip(axes[j],[old,out,out!=old],['Modular','Trial','Difference']):
            ax.imshow(a,cmap='gray',vmin=np.percentile(a,1),vmax=np.percentile(a,99.7))
            ax.contour(l>0,[.5],colors='cyan',linewidths=.6);ax.axis('off');ax.set_title(k+' '+title)
    fig.savefig(V/'challenge.png')
    t=pd.DataFrame(rows);t.to_csv(V/'challenge.csv',index=False)
    print(t[['key','rate','method','tp','fp','fn','f1','iou','boundary_f1']].to_string(index=False))
if __name__=='__main__':run()
