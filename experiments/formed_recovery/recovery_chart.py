"""Korean single-page SVG view of the paired 12-sheet comparison."""
from xml.etree.ElementTree import Element, SubElement, tostring


def chart(r, resource, stage):
    c, j, p, q, d=[r[s] for s in ('clean','jit','baseline','recovery','delta')]
    page=Element('svg', xmlns='http://www.w3.org/2000/svg', width='1800',height='1230',
                 viewBox='0 0 1800 1230', role='img', **{'aria-labelledby':'head desc'})
    SubElement(page,'title',id='head').text='판재 12장 무인 연속 생산과 장애 대응 정책 비교'
    SubElement(page,'desc',id='desc').text='배터리 부족, 용접 로봇 정지, 성형 설비 고장을 적용한 두 일정과 정상 기존 일정.'
    bg, panel, edge = '#071822', '#102938', '#294756'
    ink, muted, base, accent, warn = '#f7fafb', '#b8ced8', '#a0c5ff', '#61e2c7', '#ffca79'
    def node(tag,**params):
        return SubElement(page,tag,{k.replace('_','-'):str(v) for k,v in params.items()})
    def tx(x,y,msg,n=23,col=ink,bold=0,right=0):
        node('text',x=x,y=y,fill=col,font_size=n,font_weight='700' if bold else '500',
             text_anchor='end' if right else 'start',font_family='Segoe UI, Malgun Gothic, Noto Sans CJK KR, sans-serif',
             style='font-variant-numeric:tabular-nums').text=msg
    def box(x,y,w,h,color,radius=0):
        node('rect',x=x,y=y,width=w,height=h,rx=radius,fill=color)
    def diff(num,n=2):
        return f'{num:+,.{n}f}'.replace('-','−') if round(num,n) else f'{0:.{n}f}'
    box(0,0,1800,1230,bg)
    tx(56,65,'FDW-OPS',34,accent,1)
    tx(280,63,'판재 12장   /   성형 투입 조정과 장애 복구',31,ink,1)
    tx(1744,61,'이산사건 비교    ·    정상  /  복합 장애    ·    120 Hz',23,muted,0,1)
    box(52,98,1696,1,edge)
    tx(54,160,f"복합 장애 조건의 시간당 최종 분류량 {diff(d['throughput_gain_pct'])}%",42,ink,1)
    tx(1744,158,'출하 8개     격리 4개     재용접 4회',26,muted,1,1)
    labels=[('duration_s','소요 시간','분',60),('accepted_per_h','양품 생산량','개/시간',1),
            ('mean_in_process_queue_s','투입 이후 누적 대기','초/장',1),('mean_wip','평균 재공품','개',1)]
    for i,(key,title,unit,div) in enumerate(labels):
        x=53+427*i
        box(x,200,410,151,panel,12)
        tx(x+23,244,title,24,ink,1)
        tx(x+384,244,unit,21,muted,0,1)
        tx(x+24,316,f'{p[key]/div:,.2f}',37,base,1)
        tx(x+185,311,'→',29,muted)
        tx(x+383,316,f'{q[key]/div:,.2f}',37,accent,1,1)
    for x,w,title,unit in [(52,839,'설비별 가동률','작업 시간 ÷ 총 소요 시간'),(909,839,'공정별 평균 대기','초/건    ·    0초 포함')]:
        box(x,375,w,545,panel,12)
        tx(x+26,427,title,30,ink,1)
        tx(x+w-26,425,unit,21,muted,0,1)
        box(x+24,452,w-48,1,edge)
    for x,k,col in [(226,'설비',muted),(493,'정상 기존',muted),(622,'장애 기존',base),
                   (747,'장애 개선',accent),(866,'차이 (%p)',muted),
                   (1127,'공정',muted),(1204,'건수',muted),(1330,'정상 기존',muted),
                   (1465,'장애 기존',base),(1598,'장애 개선',accent),(1722,'차이 (초)',muted)]:
        tx(x,486,k,20,col,1,1)
    for i,(key,title) in enumerate(resource.items()):
        y=534+i*49
        tx(226,y,title,22,ink,0,1)
        a,b,e,delta=[t['resources'][key]['utilization_pct'] for t in (c,p,q,d)]
        for dy,val,color in [(-18,b,base),(-3,e,accent)]:
            box(245,y+dy,136,8,edge,4)
            box(245,y+dy,1.36*val,8,color,4)
        for x,label,color in [(493,f'{a:.2f}%',muted),(622,f'{b:.2f}%',base),(747,f'{e:.2f}%',accent),(866,diff(delta),ink)]:
            tx(x,y,label,22,color,1,1)
    for i,(key,title) in enumerate(stage.items()):
        y=534+i*49
        if i:box(935,y-32,785,1,edge)
        tx(1127,y,title,22,ink,0,1)
        tx(1204,y,str(q['waits'][key]['count']),21,muted,0,1)
        a,b,e,delta=[t['waits'][key]['mean_s'] for t in (c,p,q,d)]
        for x,label,color in [(1330,f'{a:,.2f}',muted),(1465,f'{b:,.2f}',base),(1598,f'{e:,.2f}',accent),
                              (1722,diff(delta),warn if delta>0 else ink if delta<0 else muted)]:
            tx(x,y,label,22,color,1,1)
    tx(54,976,'대기가 옮겨간 위치',28,ink,1)
    tx(1744,974,'표의 차이는 장애 개선에서 장애 기존을 뺀 값입니다.',22,muted,0,1)
    tx(55,1022,f"성형 투입 전 대기 {diff(d['waits']['raw']['mean_s'])}초/장     •     "
       f"투입 후 누적 대기 {diff(d['mean_in_process_queue_s'])}초/장     •     "
       f"주문부터 최종 분류까지 {diff(d['mean_lead_s'])}초/장",25,accent,1)
    box(52,1058,1696,1,edge)
    tx(55,1106,f"정상 조건에서 두 정책의 생산 시간은 {c['duration_s']:,.1f}초로 같았습니다. "
       f"공급·도킹 대기는 장당 {c['waits']['infeed']['mean_s']:.2f}초에서 {j['waits']['infeed']['mean_s']:.2f}초로 줄었습니다.",22,muted)
    tx(55,1150,"두 정책 모두 같은 공정 시점에 AMR A 배터리 부족 60초, 용접 로봇 정지 30초, 성형 설비 고장 45초를 적용했습니다.",22,muted)
    tx(55,1194,"장애와 정지 예약은 가동 시간에서 제외했습니다. 처리량은 판재 12장 한 주문에 걸린 시간을 기준으로 시간당 환산했습니다.",22,muted)
    return tostring(page,encoding='unicode')+'\n'
