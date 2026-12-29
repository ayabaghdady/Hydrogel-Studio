"""Unranked controls. No model selection from evaluation fields."""
from v4_review import *
from v4_images import norm,plt
def controls(a,p,m,case):
    bright=p['key']=='C1_Bright'
    x=a.astype('f')
    if bright:
        # Signed local transmitted contrast at a four-width background scale.
        x-=nd.gaussian_filter(x,4*p['width_um']/p['dx'])
        if case=='negative':x=-x
        if case=='unsigned':x=abs(x)
    return segment(x,p,m,log=not bright and case!='linear',factor=1.,localize=case!='tails')
def main():
    rows=[]
    for m in cat:
        key=m.key;p=dict(params[key],key=key)
        cases=['positive','negative','unsigned'] if key=='C1_Bright' else ['linear','log','tails']
        fig,ax=plt.subplots(3,4,figsize=(12,9))
        for j in [0,1,2]:
            a,loc=sample(m,j)
            for i,case in enumerate(cases):
                for h,method in enumerate(methods):
                    r=controls(a,p,method,case)
                    d,ell=measure(r,p['dx'],True)
                    rows.append(dict(**loc,case=case,method=method,**d))
                    if j==1:
                        rgb=np.repeat(norm(a)[...,None],3,axis=-1)
                        for k,c in [('edge',[1,.4,0]),('region',[0,1,1])]:rgb[r[k]]=np.array(c)*.7+rgb[r[k]]*.3
                        ax[i,h].imshow(rgb)
                        ax[i,h].set_title(f"{case} {method}  {d['count']}")
                        ax[i,h].axis('off')
        fig.tight_layout();fig.savefig(R/(key+'_controls.png'));plt.close(fig)
        table('controls',rows)
        print(key)
if __name__=='__main__':main()
