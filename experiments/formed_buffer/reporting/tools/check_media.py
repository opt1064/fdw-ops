"""Decode both recordings and verify the full frame count and source alignment at each chapter."""
from pathlib import Path
import sys,json,subprocess,tempfile,hashlib
import numpy as np
from PIL import Image
BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'media'
V=BASE/'verification'
def load(f):return json.loads(f.read_bytes())
def main():
    stats=load(V/'coverage.json')
    chapters=load(OUT/'chapters.json')
    chosen={round(c['time_s']*stats['fps']):n for n,c in enumerate(chapters,1)}
    covered={}
    for ext in ('mp4','webm'):
        f=OUT/('FDW_Buffer.'+ext)
        probe=[sys.argv[1],'-v','error','-xerror','-i',str(f),'-vf','scale=480:270','-pix_fmt','rgb24','-vsync','0','-f','rawvideo','-']
        p=subprocess.Popen(probe,stdout=subprocess.PIPE)
        count=0
        diffs={}
        while True:
            raw=p.stdout.read(480*270*3)
            if not raw:break
            assert len(raw)==480*270*3
            if count in chosen:
                im=np.frombuffer(raw,dtype=np.uint8).reshape(270,480,3).astype(np.float32)
                src=Image.open(V/f'scene_{chosen[count]:02d}.jpg').resize((480,270),Image.Resampling.LANCZOS)
                diffs[chosen[count]]=round(float(np.abs(im-np.asarray(src)).mean()),3)
            count+=1
        assert p.wait()==0 and count==stats['samples'],(count,stats['samples'])
        assert len(diffs)==len(chapters) and max(diffs.values())<=6.0,diffs
        with f.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
        covered[ext]=dict(decoded=count,chapter_mean_abs_error=diffs,sha256=sha,bytes=f.stat().st_size)
        print(ext,count,max(diffs.values()),flush=True)
    (V/'media_check.json').write_text(json.dumps(dict(ok=True,films=covered),indent=2),encoding='utf8')
if __name__=='__main__':main()
