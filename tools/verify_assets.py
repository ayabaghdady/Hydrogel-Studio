"""Check the exact shared files and external microscopy data without writing."""
from pathlib import Path
import hashlib,sys,csv,json
root=Path(__file__).resolve().parents[1]
def main():
    failed=[]
    for group in ['repository','native']:
        if group=='native' and '--code-only' in sys.argv:continue
        rows=list(csv.DictReader((root/'docs'/f'{group}.csv').open(encoding='utf8')))
        for row in rows:
            p=root/row['path']
            if not p.is_file() or p.stat().st_size!=int(row['bytes']):
                failed.append(row['path']);continue
            with p.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=row['sha256']:failed.append(row['path'])
        print(group,len(rows),'files checked')
    if failed:sys.exit('Missing or changed files\n'+'\n'.join(failed))
    print('All listed hashes agree')
if __name__=='__main__':main()
