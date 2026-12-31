"""Final integrity checks. Package from the directory containing this script, never from the running simulator."""
from pathlib import Path
import sys,json,zipfile,csv,hashlib,os
from collections import Counter
R=Path(__file__).resolve().parents[1]
V=R/'verification'
M=R/'media'
A=R/'analysis'
RAW=R/'raw'
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(f):return json.loads(f.read_bytes())
def validate():
    run,=RAW.glob('formed_buffer_*.json')
    report=read(run)
    a=read(V/'audit.json')
    q=read(V/'summary.json')
    m=read(A/'metrics.json')
    cov=read(V/'coverage.json')
    assert a['verified'] and not a['reference_only'] and read(RAW/'bend_audit.json')['verified']
    assert sha(run)==a['report_sha256']==q['sha256']
    assert a['dispatch']['authorized']==len(report['authorizations'])==32
    assert not report['errors'] and a['attempts']==16 and a['workpieces']==12
    assert a['physics_ticks']==a['nominal_ticks']==410796 and a['held_ticks']==0
    assert abs(a['total_seconds_including_first_forming']-m['adaptive']['duration_s'])<1.e-8
    assert a['optics']['image_count']==80 and len(a['rework'])==4
    assert all(s['source']=='observed' for k in ('baseline.json','adaptive.json') for s in read(A/k)['orders'])
    assert set(a['recovery']['faults'])=={'battery','robot','machine'}
    assert q['commands_match'] and q['changed_verdict_count']==0 and q['raw_files']>2800
    assert sha(R/'input'/'design.json')==m['checks']['design_sha256']
    assert sha(R/'input'/'adaptive.json')==m['checks']['prior_sha256']
    assert m['checks']['pairs']==450 and m['checks']['unique_seeds']==30
    assert len(report['forecast_updates'])==3 and a['overlap']['three_station_seconds']==178.5
    assert read(V/'live_sensitivity.json')['matched_actions']
    assert all((A/n).is_file() for n in ('comparison.md','comparison.svg','ablation.csv'))
    assert m['checks']['prior_matched']
    assert q['hashes_matched'] >= 16
    import re
    for path in (R/'README.md',A/'comparison.md'):
        for ref in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf8')):
            assert (path.parent/ref).exists(),ref
    for f in (V/'launch'/'formed_buffer').glob('*.py'):
        assert sha(f)==sha(R/'experiments'/'formed_buffer'/f.name),f.name
    assert sha(M/'FDW_Buffer.webm')==read(V/'media_check.json')['films']['webm']['sha256']
    assert (V/'spark_movie.png').is_file() and len(list((RAW/'frames').glob('*.png')))==cov['png_count']
    for line in (V/'raw_hashes.txt').read_text().splitlines():
        h,p=line.split('  ',1)
        assert sha(RAW/p)==h,p
    for row in (V/'input_hashes.txt').read_text().splitlines():
        h,p=row.split('  ')
        assert sha(R/'experiments'/p)==h, p
    assert cov['png_count']==report['revalidation']['frames'] and not cov['camera_review']
    assert len(cov['sensor_frames'])==16 and len(read(M/'chapters.json'))==17
    assert len(list(csv.DictReader((M/'shots.csv').open())))==cov['png_count']
    assert read(V/'media_check.json')['ok']
    assert (V/'viewer.png').is_file() and (R/'index.html').is_file() and (R/'README.md').is_file()
    assert 'Ran 21 tests' in (V/'tests.txt').read_text(encoding='utf-8-sig') and (V/'tests.txt').read_text(encoding='utf-8-sig').strip().endswith('OK')
def files():
    items=[]
    for f in sorted(R.rglob('*')):
        rel=f.relative_to(R)
        if not f.is_file() or '__pycache__' in f.parts or f.suffix in ('.zip','.tar','.tmp','.pyc'):continue
        if rel.parts[0]=='comparison':continue
        if rel.parts[:2] in [('raw','frames'),('verification','preview'),('verification','replayed')]:continue
        if rel.as_posix() in ('SHA256SUMS.txt','package.log','delivery.json'):continue
        items.append(f)
    return items
def package():
    validate()
    items=files()
    index=R/'SHA256SUMS.txt'
    index.write_bytes(''.join(sha(f)+'  '+f.relative_to(R).as_posix()+'\n' for f in items).encode('utf8'))
    archive=R/'FDW_Buffer_12.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2,allowZip64=True) as z:
        for f in items+[index]:
            z.write(f,f.relative_to(R).as_posix(),compress_type=zipfile.ZIP_STORED if f.suffix.lower() in
                    ('.mp4','.webm','.png','.jpg','.gz') else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for row in z.read('SHA256SUMS.txt').decode('utf8').splitlines():
            h,p=row.split('  ')
            with z.open(p) as fi:assert hashlib.file_digest(fi,'sha256').hexdigest()==h,p
    result=dict(archive=archive.name,size_bytes=archive.stat().st_size,sha256=sha(archive),verified_files=len(items))
    (R/'delivery.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(result)
if __name__=='__main__':package()
