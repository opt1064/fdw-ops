"""The same status overlay for the live read-only monitor and archive film."""
import sys, os, json, csv, math, gzip, hashlib
from pathlib import Path
from functools import lru_cache
from PIL import Image,ImageFont,ImageDraw
BG='#081b26'
PANEL='#142e3c'
INK='#f4f9fb'
MUTE='#a6bdc9'
A='#ffbd60'
B='#68cdf9'
G='#66ead0'
R='#ff8d86'
Y='#ffcf79'
ST={'PASS':G,'FAIL':R,'REWORK':Y}
@lru_cache(None)
def font(size):
    if os.name=='nt':return ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',size)
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',size,index=1)
def label(d,x,y,s,sz,col=INK,a='lm',mx=1800):
    while d.textlength(s,font=font(sz))>mx and sz>12:sz-=1
    d.text((x,y),s,font=font(sz),anchor=a,fill=col)
def abbr(p):return p[-2:]+'번'
def clock(t):
    m,s=divmod(round((3312+t)/120),60)
    return f'{m:02}:{s:02}'
def stamp(p,job):
    k=job['group']
    phase=job['phase']
    if k=='BACK':return '재용접 회송' if phase=='BACK_LOADED' else '빈차 이동'
    if k=='DELIVER':
        if phase=='TRANSPORT':return '검사 이송'
        if phase.startswith(('UNLOAD','INSPECT')) or phase=='TO_INSPECTION':return '검사 인계'
        if phase=='AMR_CLEAR' and job.get('motion_end',job['end'])<p:return '교차로 대기'
        return '반출 준비'
    if k=='TRACE':return ('재용접' if job['attempt']==2 else '직선 용접') if phase=='WELD' else '토치 정렬' if phase not in ('RETRACT','POSTFLOW') else '용접 종료'
    return dict(FORM='롤 성형',SUPPLY='소재 공급',LOAD='지그 안착',COUPLE='고정 · 교환',RETURN='공구 복귀',
                RELEASE='고정 해제',RELOAD='재파지',SORT='분류',CLEAR='촬영 준비',VISION='재검사' if job.get('attempt')==2 else '외관 검사')[k]
def project(p):
    x,y,z,_=p
    dist=math.hypot(20.11,30.81)
    u=(20.11*(y+24.0)-30.81*(z-31.8))/dist
    v=(30.81*(y+24.0)+20.11*(z-31.8))/dist
    f=1920*17.4/20.955
    return round(960+f*(x+6.26)/u),round(540-f*v/u)

class Board:
    def __init__(self,raw):
        self.raw=raw
        self.plan=json.loads((raw/'dynamic.json').read_bytes())
        self.parts=[f['part_id'] for f in self.plan['forming']]
        self.journal=next(raw.glob('*.events.jsonl')).open(encoding='utf8')
        self.events=[]
        self.grants=[]
        self.labels={}
        self.placed={}
        self.forms=[]
        self.since={}
        self.formed=[]
        self.todo={}
        self.alerts={}
        self.gather()
    def gather(self):
        while True:
            mark=self.journal.tell()
            line=self.journal.readline()
            if not line.endswith('\n'):
                self.journal.seek(mark)
                break
            row=json.loads(line)
            name=row['event']
            if name in ('FAULT_DETECTED','REPLANNED','RESOURCE_READY','RESUMED','FORECAST_UPDATED'):
                self.alerts.setdefault(row['fault'],{})[name]=row
            if name=='PHASE_STARTED':
                self.events.append(row)
                if row['group']=='VISION':self.since[row['cycle']]=row['end']
                if row['group']=='SORT':self.todo[row['part_id']]=row['end']
            if name=='RACK_SELECTED':
                self.labels[self.since[row['cycle']]]=row
            if name=='RACK_CONFIRMED':
                self.placed[self.todo[row['part_id']]]=row
            if name=='DISPATCH':self.grants.append(row['dispatch'])
            if name=='FORMING_STARTED':
                self.forms.append(dict(row,begin=row['tick'],end=row['tick']+3312,phase='ROLL',part_id=row['part'],group='FORM'))
            if name=='FORMING_FINISHED':self.formed.append((row['tick'],row['part']))
    def state(self,t):
        stages={p:'투입 전' for p in self.parts}
        for t0,p in self.formed:
            if t0<=t:stages[p]='공급 대기'
        done={}
        for t0,r in self.placed.items():
            if t0<=t:
                if r['slot']=='REWELD':stages[r['part_id']]='재용접 대기'
                else:done[r['part_id']]='PASS' if r['slot'].startswith('SHIPPING') else 'FAIL'
        active=[s for s in self.events+self.forms if s['begin']<t<=s['end'] or t==-3312 and s['begin']==t]
        seen={(r['part_id'],r['attempt']):r['verdict'] for k,r in self.labels.items() if k<=t}
        repairs={r['part_id'] for k,r in self.labels.items() if k<=t and r['verdict']=='REWORK'}
        amr=dict(A='대기',B='대기')
        for q in self.events:
            if q['phase']=='UNCLAMP' and q['end']<t<=next((s['begin'] for s in self.events if s['cycle']==q['cycle'] and s['phase']=='PICK_APPROACH'),t) and q['part_id'] not in done:
                stages[q['part_id']]='지그 대기'
        for q in active:
            k=q['group']
            if k in ('INDEX','RESET'):continue
            part=q['part_id']
            desc=stamp(t,q)
            if desc!='빈차 이동':stages[part]=desc
            if q.get('carrier'):amr[q['carrier']]=('' if desc=='빈차 이동' else abbr(part)+' ')+desc
            if k in ('SORT','VISION') and (part,q['attempt']) in seen:
                stages[part]=seen[part,q['attempt']]+' 분류'
        for f in self.forms:
            if f['begin']==t:stages[f['part_id']]='롤 성형'
        for part in done:stages[part]=done[part]
        order=next((r for r in reversed(self.grants) if r['tick']<=t),None)
        for k,a in self.alerts.items():
            if a['FAULT_DETECTED']['tick']<=t<a.get('RESUMED',{}).get('tick',t+1):
                if k=='battery':amr.update(A='전력 부족 · 대기',B='03번 우회 배차')
                if k=='machine':stages['TUBE_10']='성형 보류'
                if k=='robot':stages['TUBE_06']='지그 대기'
        return stages,amr,done,repairs,order
    def warning(self,d,t,positions):
        for k,a in self.alerts.items():
            base=a['FAULT_DETECTED']['tick']
            end=a.get('RESUMED',{}).get('tick',t+1)
            if t<base or t>end+(44 if k=='battery' else 28 if k=='machine' else 17)*120:continue
            ready=t>=end
            col=G if ready else Y
            updated=a.get('REPLANNED',{})
            revision=a.get('FORECAST_UPDATED')
            correction=revision and t>=revision['tick']
            if correction:updated=revision
            left=math.ceil((updated.get('end',t)-t)/120)
            if k=='battery':
                title,msg=('A 복귀  ·  잔량 80%','01번 재용접품을 검사대로 이송' if t>=end+4200 else '01번 검사 이송 배정   /   파지·적재 준비') if ready else ('A 배터리 부족  ·  14%','03번 공급을 A에서 B로 변경   /   B 우회 이동')
                if positions:
                    x,y=project(positions[0])
                    d.ellipse((x-47,y-47,x+47,y+47),outline=col,width=5)
            elif k=='robot':
                title,msg=('용접 로봇 복귀','06번 재파지 시작   /   검사 이송 재개') if ready else ('용접 로봇 정지','06번 지그 지지 확인   /   07번 공급 지연')
            else:
                title,msg=('성형기 복귀','10번 판재 투입   /   변경 일정으로 성형 재개') if ready else ('성형기 고장','10번 투입 보류   /   용접·검사 작업 계속')
            if correction and not ready:
                old,new=round((updated['old_end']-base)/120),round((updated['end']-base)/120)
                msg=f'예상 정지 {old}초 → {new}초   /   생산계획 갱신'
            d.rounded_rectangle((378,116,1605,202),16,fill=BG,outline=col,width=3)
            label(d,397,157,title,30,col,mx=335)
            label(d,746,157,msg,28,mx=626)
            label(d,1570,157,'복구 완료' if ready else f'복구까지 {left}초',25,col,'rm',182)
    def render(self,t,im,positions=None,mode='기록 재생'):
        out=im.convert('RGB').resize((1920,1080),Image.Resampling.BICUBIC)
        draw=ImageDraw.Draw(out)
        d=draw
        d.rectangle((0,0,1920,95),BG)
        d.rectangle((0,95,1920,99),'#345263')
        d.rectangle((0,95,round(1920*(t+3312)/(self.plan['end']+3312)),99),G)
        label(d,38,44,'FDW-OPS',38,G)
        label(d,276,44,'판재 12장   /   회송·공급 최적화',32)
        label(d,824,44,'ISAAC SIM   ·   '+mode,24,MUTE)
        stages,amr,done,repairs,order=self.state(t)
        vals=list(done.values())
        for x,status,count,col in [(1290,'출하',vals.count('PASS'),G),(1438,'격리',vals.count('FAIL'),R),(1586,'재용접 대상',len(repairs),Y)]:
            label(d,x,44,status+' '+str(count),24,col)
        label(d,1883,43,clock(t),34,INK,'rm')
        for x,y,name in [(850,742,'롤 성형'),(1238,328,'직선 용접'),(1634,451,'검사 · 분류')]:
            w=round(d.textlength(name,font=font(26))/2)+22
            d.rounded_rectangle((x-w,y-25,x+w,y+25),9,fill=BG)
            label(d,x,y-2,name,26,G,'mm')
        if positions:
            for pt,name,col in zip(positions,'AB',(A,B)):
                x,y=project(pt)
                step=-1 if x<817 and y>590 or y>790 else 1
                cy=y+step*65
                d.line((x,cy,x,y+step*26),col,4)
                d.ellipse((x-23,cy-23,x+23,cy+23),col,outline=BG,width=3)
                label(d,x,cy-2,name,27,BG,'mm')
        d.rectangle((0,883,1920,1080),BG)
        for i,car in enumerate('AB'):
            x=34+i*383
            label(d,x,925,'AMR '+car,26,(A,B)[i])
            label(d,x+107,925,amr[car],25,mx=262)
        d.line((790,908,790,943),'#345263',2)
        if order:
            desc={'raw':'공급','repair':'재용접 회송','delivery':'검사 이송'}[order['kind']]
            label(d,822,925,f"최근 배차    {order['carrier']}   /   {abbr(order['part_id'])} {desc}",24,G,mx=352)
            label(d,1202,925,order['reason'],24,INK,mx=684)
        else:label(d,825,925,'첫 판재 성형 후 AMR에 인계합니다.',26)
        for j,(part,status) in enumerate(stages.items()):
            x=30+j*156
            col=ST.get(status.split()[0],Y if part in repairs else INK if status!='투입 전' else MUTE)
            d.rounded_rectangle((x,968,x+144,1062),10,PANEL if status!='투입 전' else '#102431')
            if part in repairs:d.rectangle((x+14,968,x+130,971),Y)
            label(d,x+72,990,part[-2:]+('  R' if part in repairs else ''),21,MUTE,'mm')
            label(d,x+72,1031,status,24,col,'mm',126)
        active=[q for q in self.events if q['begin']<t<=q['end']]
        arc=next((q for q in active if q['phase']=='WELD'),None)
        scan=next((q for q in active if q['phase']=='RGB_SCAN'),None)
        forming=next((q for q in self.forms if q['begin']<=t<q['end']),None)
        if not any(a['FAULT_DETECTED']['tick']<=t<=a.get('RESUMED',{}).get('tick',t+1)+5300 for a in self.alerts.values()):
            d.rounded_rectangle((388,122,1532,207),15,fill=BG)
            for x,title,r in zip((433,823,1204),('판재 성형','용접 아크','검사 촬영'),(forming,arc,scan)):
                d.ellipse((x,156,x+13,169),G if r else '#587487')
                label(d,x+34,161,title,26,INK if r else MUTE)
                label(d,x+187,161,abbr(r['part_id']) if r else '대기',25,G if r else MUTE)
        active_wip=sum(1 for f in self.forms if f['begin']<=t and f['part_id'] not in done)
        buffered=[p for tick,p in self.formed if tick<=t and not any(
            q['phase']=='INFEED_SETTLE' and q['part_id']==p and q['begin']<=t for q in self.events)]
        d.rounded_rectangle((34,122,364,207),15,fill=BG)
        label(d,58,161,'재공 '+str(active_wip),25,INK)
        label(d,173,161,'버퍼 '+(abbr(buffered[-1]) if buffered else '비움'),25,Y if buffered else MUTE)
        self.warning(d,t,positions)
        return out
