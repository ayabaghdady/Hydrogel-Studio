"""Paired aggregate masks for all sections. Prior detections are never references for accuracy."""
from final_full import *
def one(job):
    k,z=job
    p=loc(k,z)
    for _ in range(1200):
        if (p/'review.png').exists():break
        time.sleep(2)
    a=np.array(Image.open(p/'review.png'))
    mask=(a==1)|(a==4)
    code=np.array(Image.open(p/'mask.png'))
    assert np.array_equal(mask,code==1)
    out=dict(key=k,z=z)
    for v0 in ['physical02','physical03']:
        base=F.parent/v0/'provisional725'/k/p.name
        b=np.array(Image.open(base/'mask.png'))==1
        row=json.loads((base/'done.json').read_text())
        out[v0+'_count']=row['objects'];out[v0+'_occupancy']=row['occupancy_pct']
        out[v0+'_iou']=ratio((mask&b).sum(),(mask|b).sum())
        out[v0+'_retained_area_fraction']=ratio((mask&b).sum(),b.sum())
    return out
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        rows=list(pool.map(one,[(k,z) for k,m in cat.items() for z in range(m.Z)]))
    pd.DataFrame(rows).to_csv(F/'native_overlap.csv',index=False)
