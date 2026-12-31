"""Standalone SVG comparison. Controls and labels use the two schedules' actual values."""
from xml.etree.ElementTree import Element, SubElement, tostring

NAVY, PANEL, INK = '#091723', '#102737', '#f4f9fb'
MUTED, FAINT, MINT, GOLD, BLUE = '#bccfda', '#28485b', '#5ae2c9', '#ffc16b', '#9cb8da'


def chart(report,resources,stages):
    page=Element('svg', xmlns='http://www.w3.org/2000/svg', width='1800',height='1120',
                 viewBox='0 0 1800 1120', role='img', **{'aria-labelledby':'head desc'})
    SubElement(page,'title',id='head').text='판재 병렬 생산과 연속 운전의 처리량, 설비 가동률 및 평균 대기'
    SubElement(page,'desc',id='desc').text='두 저장된 일정의 이산사건 분석. 총 소요 시간에 첫 성형을 포함했다.'
    def tag(name,**attrs):
        return SubElement(page,name,{k.replace('_','-'):str(v) for k,v in attrs.items()})
    def text(x,y,s,size=22,fill=INK,w=500,anchor='start'):
        tag('text',x=x,y=y,fill=fill,font_size=size,font_weight=w,text_anchor=anchor,
            font_family="Segoe UI, Malgun Gothic, Noto Sans CJK KR, sans-serif",
            style='font-variant-numeric:tabular-nums').text=s
    def rect(x,y,width,height,fill,r=0):
        tag('rect',x=x,y=y,width=width,height=height,fill=fill,rx=r)
    def line(x1,x2,y):
        rect(x1,y,x2-x1,1,FAINT)
    def signed(d):
        return '0.00' if abs(d)<.005 else f'{d:+,.2f}'.replace('-','−')
    x,y,d=report['batch'],report['dynamic'],report['delta']
    n=y['completed']
    rect(0,0,1800,1120,NAVY)
    text(54,60,'FDW  OPS',30,MINT,700)
    text(254,59,'생산 일정 비교',28,INK,700)
    text(1745,57,f'이산사건 모의     /     동일 주문 {n}장     ·     120 Hz',23,MUTED,500,'end')
    line(54,1746,93)
    text(54,158,f"판재 {n}장 연속 운전,  시간당 최종 분류량 {d['throughput_gain_pct']:+.1f}%",45,INK,700)
    text(1746,152,f"출하 {y['passed']}개    격리 {y['failed']}개    재용접 {y['reworks']}회",27,MUTED,500,'end')
    line(54,1746,193)
    cards=[('duration_s','총 생산시간','분',60),('finished_per_h','최종 분류량','개/시간',1),
           ('accepted_per_h','양품 생산량','개/시간',1),('mean_in_process_queue_s','성형 시작 이후 누적 대기','초/장',1)]
    for i,(k,name,unit,scale) in enumerate(cards):
        left=56+431*i
        if i:
            rect(left-22,220,1,108,FAINT)
        text(left,243,name,24,MUTED)
        text(left,305,f'{x[k]/scale:.2f}',37,BLUE,600)
        text(left+123,302,'→',34,MUTED)
        text(left+186,305,f'{y[k]/scale:.2f}',37,MINT,700)
        text(left+326,303,unit,20,MUTED)
    # Left plot has a fixed 0–100% scale for all resources.
    for left,width,title,subtitle in [(52,836,'설비별 가동률','가동 시간 ÷ 주문 전체 소요 시간'),
                                     (912,836,'공정별 평균 대기','건당 초  ·  0초 대기도 포함')]:
        rect(left,366,width,576,PANEL,14)
        text(left+27,420,title,30,INK,700)
        text(left+width-29,418,subtitle,21,MUTED,500,'end')
        line(left+24,left+width-24,446)
    for pos,title,col in [(614,'기존 병렬',BLUE),(735,'동적 연속',MINT),(854,'차이 (%p)',MUTED),
                          (1234,'건수',MUTED),(1395,'기존 병렬',BLUE),(1560,'동적 연속',MINT),(1717,'차이 (초)',MUTED)]:
        text(pos,484,title,20,col,600,'end')
    text(80,484,'설비',20,MUTED)
    text(942,484,'공정',20,MUTED)
    for j,(key,title) in enumerate(resources.items()):
        cy=529+51*j
        a,b,c=[r['resources'][key]['utilization_pct'] for r in (x,y,d)]
        text(80,cy+7,title,22)
        for offset,val,fill in [(-12,a,BLUE),(3,b,MINT)]:
            rect(222,cy+offset,270,8,FAINT,3)
            rect(222,cy+offset,2.7*val,8,fill,3)
        for pos,value,col in [(614,f'{a:.2f}%',BLUE),(735,f'{b:.2f}%',MINT),(854,signed(c),INK)]:
            text(pos,cy+7,value,23,col,600,'end')
    for j,(key,title) in enumerate(stages.items()):
        cy=529+51*j
        a,b,c=[r['waits'][key]['mean_s'] for r in (x,y,d)]
        if j:line(942,1716,cy-26)
        text(942,cy+7,title,22)
        text(1234,cy+7,str(y['waits'][key]['count']),21,MUTED,500,'end')
        for pos,value,col in [(1395,f'{a:,.2f}',BLUE),(1560,f'{b:,.2f}',MINT),
                              (1717,signed(c),GOLD if c>0 else INK if c<0 else MUTED)]:
            text(pos,cy+7,value,23,col,600,'end')
    text(56,1004,f"적재 이송 배정     A / B       {x['trips']['A']['total']} / {x['trips']['B']['total']}건    →    "
         f"{y['trips']['A']['total']} / {y['trips']['B']['total']}건",24,INK,600)
    text(1745,1004,'주황색은 연속 운전에서 대기가 길어진 공정입니다.',23,GOLD,500,'end')
    text(56,1059,'기존 병렬은 3장씩 처리한 기록을 반복한 추산값입니다. 두 방식 모두 첫 성형 시작부터 마지막 분류 종료까지 집계했습니다.',21,MUTED)
    text(56,1093,'적재 후 정차와 인계 대기는 가동 시간에서 제외합니다. 재용접 회송 대기에는 실제 인양과 이동에 걸린 작업 시간이 들어가지 않습니다.',21,MUTED)
    return tostring(page,encoding='unicode')+'\n'
