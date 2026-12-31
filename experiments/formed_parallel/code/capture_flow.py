"""Capture times keyed to the same 120 Hz clock as the contacts.
No viewport frame changes the production schedule.
"""
def views(tick,active,blank):
    # pairs for primary shot plus the secondary workcell on the same physics tick
    moments=(1,1680,5196,9936,14916,17796,22440,26316,30300,35736,37020,37356,37921,38821,
             39721,39756,40332,40620,44100,50076,57300,59460,60361,61261,62161,63060,66540,
             71196,75180,81900,82801,83701,84601,85500,88980,90420,97200,101184,105924,
             110904,113304,118104,126288,133008,133909,134809,135709,136608,140088)
    fast=any(s['phase'] in ('TRANSPORT','SUPPLY_TRANSPORT','BACK_LOADED') for s in active)
    if tick in moments or tick%(132 if fast else 300)==0:
        yield 'wide',None
    if blank and (blank[1]%4==0 or blank[1]==220):
        yield 'flat',None
    for s in active:
        p,g=s['phase'],s['group']
        pos=tick-s['begin']
        n=s['cycle']
        last=tick==s['end']
        if p=='WELD':
            if pos%60==0 or pos==1 or tick in (37921,38821,39721,60361,61261,62161):yield 'close',s
        elif g=='SORT':
            if pos%66==0 or last:yield 'detail',s
        elif g=='RELOAD' or p=='SEEK_REWELD':
            if pos%(240 if p=='WRIST_RESTORE' else 90)==0 or last:yield 'detail',s
        elif g=='LOAD':
            if pos%(80 if n==1 or n==4 else 160)==0 or last:yield 'detail',s
        elif g=='DELIVER':
            if pos%(220 if p=='TRANSPORT' else 180)==0 or last:yield 'detail',s
        elif g=='COUPLE' or g=='RETURN' or g=='RELEASE':
            if pos%(162 if n==1 or n==4 else 330)==0 or (last and p in ('VERIFY_TORCH','CLAMP_HOLD','UNCLAMP')):yield ('jig' if g=='RELEASE' else 'detail'),s
        elif p=='BACK_LOADED':
            if pos%108==0 or last:yield 'detail',s
        elif g=='SUPPLY':
            if pos%(100 if p.startswith('INFEED') else 204)==0 or last:yield 'detail',s
        elif g=='VISION' and pos in (1,1801,3600):yield 'vision',s
        elif g=='CLEAR' and (pos%420==0 or last):yield 'inspect',s
