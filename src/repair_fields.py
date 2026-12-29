from repair_model import *
native_jobs=[(k,z) for k,zs in zip(cat,depths) for z in zs]
def folder(k,z):return B0/f'{k}_z{z}'
def main(job):
    k,z=job;m=cat[k];st=stack(m,z)
    dest=folder(k,z);dest.mkdir(exist_ok=True)
    stats=[];audit=[];tests=[];mid=len(st)//2
    for context,a in [('full',st),('crop',st[:,(m.Y-512)//2:(m.Y-512)//2+512,(m.X-512)//2:(m.X-512)//2+512].copy())]:
        base=None
        for mode in ['auto','raw','median']:
            d=repaired(a,m,mode,debug=context=='full' and mode=='auto' and z==217)
            meta=dict(key=k,z=z,context=context,mode=mode)
            if mode=='auto':
                base=d['l'];obs=d['obs']
                if len(obs):
                    obs['eccentricity']=np.sqrt(1-(obs.b/obs.a)**2)
                    assert np.allclose(obs.px.sum(),(base>0).sum())
                obs.to_csv(dest/(context+'_objects.csv'),index=False)
                d['ev'].to_csv(dest/(context+'_evidence.csv'),index=False)
                np.savez_compressed(dest/(context+'.npz'),labels=base,state=d['state'],all_labels=d['all_labels'],**d['curves'])
                if d['trace']:np.savez_compressed(dest/'trace.npz',**dict(zip(['pre','low','cc','distance','cores','frame'],d['trace'])))
            delta,_=masks(base,d['l'],m.dx,params[k]['sigma'])
            stats.append(dict(**meta,**d['rec'],vs_auto=delta['iou']))
            raw=a[mid];out=denoise(raw,m,mode,1);prior=clean(raw,m,mode)
            for rail in [0,m.peak]:
                mask=raw==rail
                adj=cv2.boxFilter(mask.astype('B'),-1,(3,3),normalize=False)>=3
                audit.append(dict(**meta,rail=rail,pixels=mask.sum(),prior_changed=((prior!=raw)&mask).sum(),changed=((out!=raw)&mask).sum(),coherent_prior_changed=((prior!=raw)&mask&adj).sum(),coherent_changed=((out!=raw)&mask&adj).sum(),changed_in_candidate=((out!=raw)&mask&(base>0)).sum(),changed_in_wall=((out!=raw)&mask&(d['state']==0)).sum()))
            del d
        if context=='full':
            for name in ['Otsu','Watershed']:
                r=classical0(a,m,name);l=r['labels']*r['body']
                np.savez_compressed(dest/(name+'.npz'),labels=l)
                stats.append(dict(key=k,z=z,context=context,mode=name,objects=r['n'],single=(np.bincount(l.ravel())[1:]==1).sum(),occupancy=r['area'],frame=r['open_fraction']))
            for name,p in [('Physical02',old/'provisional725'/k/f'z{z:04d}'),('Frozen',loc(k,z))]:
                info=json.loads((p/'done.json').read_text())
                assert hashlib.sha256(st[mid].tobytes()).hexdigest()==info['raw_sha']
                o=pd.read_csv(p/'objects.csv')
                stats.append(dict(key=k,z=z,context=context,mode=name,objects=len(o),single=(o.px==1).sum(),occupancy=info['occupancy_pct']/100,frame=info['open_fraction']))
            for rate in [1,5,10]:
                b=noisy(a,m,rate,340700+z+1000*rate)
                r=repaired(b,m);met,_=masks(base,r['l'],m.dx,params[k]['sigma'])
                tests.append(dict(key=k,z=z,context=context,kind='noise'+str(rate),**met))
        else:
            for kind,b,_,s in stress(a,m):
                if kind in ('low','high','median1'):continue
                l=repaired(b,m,scale=s)['l'];x,y=align(base,l,kind)
                met,_=masks(x,y,m.dx,params[k]['sigma'])
                tests.append(dict(key=k,z=z,context=context,kind=kind,**met))
    for name,q in [('fields',stats),('rail',audit),('tests',tests)]:pd.DataFrame(q).to_csv(dest/(name+'.csv'),index=False)
    print(k,z,stats[0]['objects'],stats[0]['occupancy'],flush=True)
if __name__=='__main__':
    lock()
    with ProcessPoolExecutor(4) as pool:list(pool.map(main,native_jobs))
    for name in ['fields','rail','tests']:
        pd.concat([pd.read_csv(folder(*j)/(name+'.csv')) for j in native_jobs]).to_csv(B0/(name+'.csv'),index=False)
