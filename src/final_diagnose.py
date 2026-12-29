from eval_metrics import *
F=root/'results/final_detection'
F.mkdir(exist_ok=True)
if __name__=='__main__':
    rows=[]
    for job in jobs2:
        if job[1]>=0:continue
        p=directory(job)
        with np.load(p/'case.npz') as data:
            gt=data['truth'];part=data['partial']|data['exterior']
        with np.load(p/'raw0.npz') as f:
            for k in alg:
                l=f[k];x,y,iou,share=overlap(gt,l)
                pairs=assign(x,y,iou,.5)
                for i in np.unique(l)[1:]:
                    if i in dict((b,a) for a,b in pairs):continue
                    a=l==i
                    tag='partial/exterior' if part[a].mean()>.5 else 'overlaps truth' if gt[a].any() else 'off-target'
                    rows.append(dict(case=p.name,method=k,id=i,pixels=a.sum(),tag=tag))
    d=pd.DataFrame(rows);d.to_csv(F/'false_positives.csv',index=False)
    print(d.groupby(['method','tag']).pixels.agg(['size','median']).loc[['Watershed','Otsu']])
    h=pd.read_csv(E/'shape_recall.csv').query("mode=='raw' and rate==0")
    print(h.groupby(['method','shape'])['sum'].sum().unstack().loc[['Watershed','Otsu']].to_string())
