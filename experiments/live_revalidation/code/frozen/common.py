"""No access to either controller state or latent ground truth here."""
import csv, gzip, hashlib, json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
CONFIG = BASE / 'protocol.json'
P = json.loads(CONFIG.read_bytes())
H = P["hz"]

def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def canonical(row):
    return json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(',',':'), sort_keys=True).encode()

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n',
                    encoding='utf8',newline='\n')

def csvout(path, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def journal(path, rows):
    with path.open('xb') as f, gzip.GzipFile(filename='',fileobj=f,mtime=0,mode='wb') as out:
        for x in rows:
            out.write(canonical(x)+b'\n')

def readlog(path):
    with gzip.open(path,'rb') as fh:
        yield from map(json.loads,fh)
