"""Create blank, editable inputs once. Never replace manual edits."""
from review_features import *
def main():
    d=D/'blank_masks';d.mkdir(exist_ok=True)
    files=[];rows=[]
    for t in manifest.itertuples():
        path=ML/'native'/(t.name+'.tif')
        assert sha(path)==t.sha
        a=tifffile.imread(path)
        row=dict(name=t.name,source=path.relative_to(root).as_posix(),sha=t.sha,z=t.z,x=t.x,y=t.y,dx=t.dx)
        for label,typ in [('classes','uint8'),('instances','uint16')]:
            f=d/(t.name+'_'+label+'.tif')
            if not f.exists():tifffile.imwrite(f,np.zeros_like(a,dtype=typ),compression='deflate')
            u=tifffile.imread(f)
            assert u.shape==a.shape and u.dtype==typ
            row[label]=f.relative_to(root).as_posix()
            files.append(f)
        rows.append(row)
    pd.DataFrame(rows).to_csv(D/'mask_pairs.csv',index=False)
    stamp(D,'templates_done',[D/'mask_pairs.csv',*files])
    print(len(files),'templates',sum(bool(tifffile.imread(f).any()) for f in files),'with marks')
if __name__=='__main__':main()
