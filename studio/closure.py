from studio.archive import *
from studio.backend import OUT,pd
from matplotlib.figure import Figure
from scipy import ndimage as nd
D=OUT/'release'
d=pd.read_csv(D/'network_test.csv')
d['repeat']=d.seed%10
r=[]
for (k,native,mode),g in d.groupby(['key','native','mode']):
    for rep in [0,1]:
        t=g[(g.rate==0)|(g['repeat']==rep)].sort_values('rate')
        for metric in ('err_count','volume_error','surface_error','porosity_error'):
            s=t.dropna(subset=[metric]);bad=s[s[metric]>.1]
            rec=dict(key=k,native=native,mode=mode,repeat=rep,metric=metric,valid=len(s),status='none' if len(s) else 'undefined')
            if len(bad):
                f=bad.iloc[0];rec.update(status='baseline' if not f.rate else 'observed',rate=f.rate,error=f[metric],input_db=f.input_db,filtered_db=f.db,recovered=((s.rate>f.rate)&(s[metric]<=.1)).any())
            r.append(rec)
pd.DataFrame(r).to_csv(D/'network_critical.csv',index=False)
fig=Figure(figsize=(15,5),layout='constrained')
k='C1_DsRed';p=paths(k)
im=np.load(p/'in0.npz')['raw']
l=section_layers(k,0)
for i,(ax,name) in enumerate(zip(fig.subplots(1,3),['Native DsRed','51 eligible sections','75 unresolved sections'])):
    ax.imshow(im,cmap='gray',vmin=1100,vmax=2450)
    if i:ax.contour(l['measured' if i==1 else 'unresolved']>0,[.5],colors='#36e7cf' if i==1 else '#f7be65',linewidths=.6)
    ax.axis('off');ax.set_title(name)
fig.savefig(D/'dsred.png',dpi=180)
print('Independent whole-block checks')
from studio.stack_view import global_ids
for key in list(cat)[2:]:
    p=paths(key);m=cat[key];g=dict(np.load(p/'graph.npz'))
    import json
    t=json.loads((p/'checked.json').read_text())['threshold']
    z=m.Z//2
    y=np.stack([global_ids(p,i,g)[750:1262,750:1262].copy() for i in range(z-10,z+11)])
    a=np.stack([np.load(p/f'blur{i}.npy',mmap_mode='r')[750:1262,750:1262] for i in range(z-10,z+11)])
    l,n=nd.label(a<=t)
    assert np.array_equal(y>0,l>0)
    # A full-volume path can join two cut components outside the crop.
    code=l.astype('i8')*(int(y.max())+1)+y
    assert np.unique(code).size==np.unique(l).size
    print(key,n,'whole-block CCs,',len(np.unique(y[y>0])),'global IDs, zero internal seam splits')
