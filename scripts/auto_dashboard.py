"""Render an offline production-line player from dispatch and station events.

The animation is a schematic of the scheduled operations. Screen coordinates
are not robot trajectories or geometric clearance measurements.
"""

import argparse
import json
from pathlib import Path


def render(report):
    """Embed only the data needed by the player, with no script delimiters."""
    data = {k: report[k] for k in ("n", "sequence", "decisions", "dispatches")}
    data["comparison"] = {k: report["comparison"][k] for k in ("baseline", "dynamic")}
    if not data["sequence"] or not data["decisions"] or not data["dispatches"]:
        raise ValueError("empty production log")
    dynamic = data["comparison"]["dynamic"]
    completed = {(s["part_id"], s["attempt"]): s["end"] for s in data["sequence"]
                 if s["phase"] == "RGB_SCAN"}
    decisions = {(d["part_id"], d["attempt"]): d["tick"] for d in data["decisions"]}
    if (completed != decisions or len(completed) != len(data["decisions"])
            or len(completed) != dynamic["inspections"]
            or max(s["end"] for s in data["sequence"]) != dynamic["steps"]):
        raise ValueError("schedule and scan decisions differ")
    for stats in data["comparison"].values():
        if stats["completed"] != data["n"] or stats["duration_s"] <= 0:
            raise ValueError("expected complete runs for equal lots")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return HTML.replace("__REPORT__", payload.replace("<", "\\u003c"))


HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FDW-OPS · 파이프 연속 생산</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#071422;color:#ebf6ff;font:16px/1.55 'Malgun Gothic','Noto Sans CJK KR',sans-serif;font-variant-numeric:tabular-nums}
main{width:min(100%,1600px);margin:auto}
canvas{display:block;width:100%}
section,nav{margin:12px 2.5% 24px}
nav,section{padding:20px 25px;background:#11253a;border:1px solid #253e56;border-radius:18px}
nav,.links{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
input{min-width:140px;flex:auto;accent-color:#66e0fc}
button,select{font:inherit;color:inherit;background:#193451;border:1px solid #3c5977;border-radius:9px;padding:.45em .85em;cursor:pointer}
button:hover,select:hover{background:#234e73}
#play{min-width:105px;background:#7ddff4;color:#092038;font-weight:700}
#timer{font:.95rem Consolas,monospace}
h2{font-size:1.4rem;margin:0 0 12px}
h3{margin-bottom:10px}
p{color:#afc5d9;margin:.7em 0}
.links{margin-bottom:1.5em}
.scroll{overflow:auto}
table{width:100%;min-width:640px;text-align:right;border-collapse:collapse}
th,td{padding:10px 12px;white-space:nowrap;border-bottom:1px solid #273f56}
td:first-child,th:first-child{text-align:left}
th{color:#a6bbd0;font-weight:500}td:nth-child(3){color:#67e6fc;font-weight:700}
@media(max-width:740px){body{font-size:14px}section,nav{padding:14px}#seek{order:9;width:100%}}
body.capture :is(nav,section){display:none}
</style></head>
<body><main>
<canvas id="scene" width="1600" height="900" aria-label="파이프 생산 모의 운전. AMR 배차와 용접, 외관 검사, 분류, 재용접의 시간별 상태"></canvas>
<nav><button id="play">일시 정지</button><button id="reset">처음부터</button>
<input type="range" id="seek" min="0" step="0.1" aria-label="경과 시간">
<span id="timer"></span>
<select id="speed" aria-label="재생 배속"><option value="1">1배속</option><option value="5">5배속</option><option value="12">12배속</option><option value="24" selected>24배속</option><option value="48">48배속</option><option value="96">96배속</option></select>
<button id="full">전체 화면</button></nav>
<section><h2>주요 장면</h2><div class="links" id="marks"></div>
<p>시뮬레이션 시각에 맞춰 작업 기록을 재생합니다. 장비와 파이프의 이동은 공정 순서를 보여 주는 개략도입니다. 실제 로봇의 자세나 충돌 여부는 이 화면으로 판단할 수 없습니다.</p>
<p>첫 검사와 재검사에 기존 가상 시편의 검사 기록을 적용했습니다. 파이프 번호를 따라가면 같은 시편이 재용접 후 다시 검사되는 과정을 볼 수 있습니다.</p>
</section>
<section><h2>같은 수량을 처리한 두 운전 방식 비교</h2>
<p id="context"></p>
<div class="scroll" id="kpi"></div>
<h3>설비 가동률</h3><p>전체 소요 시간 중 실제 작업 명령이 진행된 비율입니다. AMR은 빈차 운행을 포함하고, 정차와 인계 대기는 제외합니다.</p>
<div class="scroll" id="usage"></div>
<h3>공정별 평균 대기시간</h3><p>해당 공정 방문 횟수로 나눕니다. 대기가 없는 방문도 포함하며, 원자재 투입 전 대기는 모든 원자재가 시작 시점에 준비된 것으로 계산했습니다.</p>
<div class="scroll" id="queues"></div>
<h3>시편별 검사 이력</h3><div class="scroll" id="history"></div>
</section>
<section><h2>배차 결정 기록</h2>
<p>시각을 눌러 해당 결정 시점의 화면을 확인할 수 있습니다.</p>
<div class="scroll" id="dispatch"></div></section></main>
<script>
'use strict';
const D=__REPORT__;
const $=s=>document.getElementById(s),canvas=$('scene'),c=canvas.getContext('2d');
const {dynamic:A,baseline:B}=D.comparison,H=120,END=A.duration_s;
const cyan='#65e3fa',mint='#5ee7b1',amber='#ffbe69',red='#ff8393',text='#ecf6ff',dim='#a2b9cf',bg='#081522';
const color={PASS:mint,FAIL:red,REWORK:amber},rackName={PASS:'출하',FAIL:'불량 격리',REWORK:'재용접'};
const unitColor={A:cyan,B:'#bcabff'}, kinds={raw:'신규 투입',delivery:'검사대 이송',repair:'재용접 배차'};
const stages={raw:'원자재 투입 전',infeed:'자재 공급',weld:'용접',outbound:'검사대 이송',inspection:'검사대 안착',scan:'외관 검사',sorting:'자동 분류',rework:'재용접 회송'};
const units={weld_robot:'용접 로봇',inspection_robot:'검사 로봇',A:'AMR A',B:'AMR B',feeder:'자재 공급기',arc:'용접 아크',camera:'검사 카메라'};
const clamp=v=>Math.max(0,Math.min(1,v)),smooth=t=>t*t*(3-2*t),num=(v,n=1)=>v.toFixed(n);
const short=id=>id.split('_').at(-1),mm=n=>String(Math.floor(n)).padStart(2,'0');
const time=s=>mm(s/3600)+':'+mm(s/60%60)+':'+mm(s%60);
const exact=s=>time(s)+'.'+String(Math.floor((s*100+.0001)%100)).padStart(2,'0');
const mix=(a,b,t)=>a.map((x,i)=>x+(b[i]-x)*smooth(clamp(t)));
const sorted=[...D.sequence].sort((a,b)=>a.begin-b.begin),byTick=(a,b)=>a.tick-b.tick;
D.decisions.sort(byTick);D.dispatches.sort(byTick);
const ids=A.parts.map(p=>p.part_id);
const inbound=[177,485],weld=[625,327],wd=[625,485],ic=[1025,327],idock=[1025,485];
const stations={BYPASS_STOCK:inbound,ENTER_STOCK:inbound,BACK_STOCK:inbound,BACK_EMPTY:wd,BACK_LOADED:wd,
 TO_INSPECT:idock,SUPPLY_TRANSPORT:wd,FINAL_APPROACH:wd,TRANSPORT:idock};
const rides={A:[],B:[]};
for(const s of sorted)if(s.carrier&&stations[s.phase])rides[s.carrier].push(s);
const active=(s,t)=>s.begin<=t&&t<s.end,part=(s,t)=>clamp((t-s.begin)/(s.end-s.begin));
const inspect=s=>['CLEAR','VISION','SORT','RESET','RELOAD'].includes(s.group)||/^(UNLOAD_|INSPECT_|TO_INSPECTION)/.test(s.phase);
const welding=s=>['LOAD','COUPLE','TRACE','RETURN','RELEASE','DELIVER'].includes(s.group)&&s.phase!=='TRANSPORT'&&!inspect(s);

function rect(x,y,w,h,r,fill,stroke,lw=1){
 c.beginPath();c.roundRect(x,y,w,h,r);c.fillStyle=fill;c.fill();
 if(stroke){c.strokeStyle=stroke;c.lineWidth=lw;c.stroke()}
}
function line(x,y,a,b,w,col){
 c.beginPath();c.moveTo(x,y);c.lineTo(a,b);c.strokeStyle=col;c.lineWidth=w;c.lineCap='round';c.stroke();
}
function dot(x,y,r,col){
 c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fillStyle=col;c.fill();
}
function label(x,y,s,n=20,fg=text,b=600,align='left',max=1500){
 c.font=b+' '+n+'px "Segoe UI","Malgun Gothic","Noto Sans CJK KR",sans-serif';
 c.textBaseline='middle';c.textAlign=align;c.fillStyle=fg;c.fillText(s,x,y,max);
}
function heading(x,y,s){label(x,y,s,17,dim,600)}
function wrap(x,y,s,w,max=2){
 let row='',i=0;
 c.font='500 19px "Segoe UI","Malgun Gothic","Noto Sans CJK KR",sans-serif';
 for(const word of String(s).split(' ')){
  if(row&&c.measureText(row+' '+word).width>w&&i<max-1){
   label(x,y+25*i++,row,19,dim,500,'left',w);row='';
  }
  row+=(row?' ':'')+word;
 }
 label(x,y+25*i,row,19,dim,500,'left',w);
}
function progress(x,y,w,f,col){
 rect(x,y,w,7,4,'#2a425a');if(f>0)rect(x,y,w*clamp(f),7,4,col);
}
function header(title,t,sub){
 c.fillStyle=bg;c.fillRect(0,0,1600,900);
 for(let k=0;k<3;k++)rect(40+k*13,55-k*8,9,28+k*8,4,[mint,cyan,'#7389ff'][k]);
 label(100,48,'FDW–OPS   /   '+title,33,text,750);
 label(100,88,sub,18,dim,500);
 rect(1110,34,201,52,26,'#14344b');
 dot(1138,60,6,t>=END?mint:cyan);label(1156,60,t>=END?'생산 완료':'무인 연속 운전',20,t>=END?mint:cyan,700);
 label(1560,58,time(t),45,text,700,'right');
}
function pipe([x,y],name,col=cyan,w=86,h=30){
 c.save();c.translate(x,y);c.scale(w/86,h/30);
 const grad=c.createLinearGradient(0,-15,0,15);
 for(const [v,z] of [[0,'#607d94'],[.24,'#dbe9f2'],[.48,'#96b1c7'],[1,'#30475b']])grad.addColorStop(v,z);
 rect(-43,-15,84,30,6,grad,'#0b1d2c',2);
 rect(-38,-14,7,28,2,col);
 c.beginPath();c.ellipse(40,0,6,14,0,0,2*Math.PI);c.fillStyle='#142b40';c.fill();c.lineWidth=2;c.strokeStyle='#d5e6f1';c.stroke();
 rect(-19,-12,36,24,5,'#11263c');label(-1,0,name,20,'#f5fcff',750,'center');
 c.restore();
}
// A return may have an explicit holding bay before the weld dock. Keep
// loaded vehicles and cargo on exactly the same path, including stop gaps.
const bay=[467,485],viaBay=new Set();
for(const k of ['A','B']){
 const seen=new Set();
 for(const s of rides[k].slice().reverse()){
  if(s.phase!=='BACK_LOADED')continue;
  if(seen.has(s.part_id))viaBay.add(s);
  seen.add(s.part_id);
 }
}
function move(s,a,b,u){
 if(s?.phase==='BYPASS_STOCK'){
  const f=41/66.8;
  if(u<f)return move(null,a,bay,u/f);
  return mix(bay,b,(u-f)/(1-f));
 }
 if(s?.phase==='TRANSPORT')return mix(a,b,Math.pow(u,.70));
 if(s?.phase==='SUPPLY_TRANSPORT')return mix(a,b,Math.pow(u,1.25));
 if(s!==null&&!viaBay.has(s))return mix(a,b,u);
 const path=[a,[a[0],585],[bay[0],585],bay];
 const i=u<.17?0:u<.76?1:2,knots=[0,.17,.76,1];
 return mix(path[i],path[i+1],(u-knots[i])/(knots[i+1]-knots[i]));
}
function carrier(k,t){
 let pos=k==='A'?inbound:[177,585];
 for(const r of rides[k]){
  if(t<r.begin)break;
  const dest=r.phase==='SUPPLY_TRANSPORT'&&sorted.some(z=>z.part_id===r.part_id&&z.phase==='FINAL_APPROACH')?[494,485]:stations[r.phase];
  pos=move(r,pos,dest,part(r,t));
  if(t<r.end)break;
 }
 return pos;
}
function cart([x,y],k,moving){
 const col=unitColor[k];c.save();c.translate(x,y);
 rect(-57,-38,114,82,16,'#07121e');for(const dx of [-40,12])for(const dy of [-41,30])rect(dx,dy,29,11,4,'#5b748a');
 rect(-57,-36,114,72,15,'#2d475f',col,3);rect(-47,-24,94,48,10,'#162a3b');
 for(const dx of [-32,26])rect(dx,-21,6,42,2,'#56718a');
 for(const dx of [-53,48])rect(dx,-12,5,24,2,moving?col:'#617c93');
 rect(-27,-37,54,18,5,col);label(0,-28,'AMR '+k,15,'#12223a',800,'center');c.restore();
}
function floor(){
 const k=document.createElement('canvas');k.width=1600;k.height=900;
 rect(40,132,1520,501,24,'#0f2336','#28445e');
 for(let x=62;x<1550;x+=24)for(let y=230;y<600;y+=24)dot(x,y,1.35,'#254159');
 line(350,159,350,438,1,'#304a63');line(798,159,798,438,1,'#304a63');
 for(const x of [177,625,1025]){
  c.setLineDash([4,10]);line(x,412,x,482,3,'#56758d');c.setLineDash([]);
 }
 rect(72,439,1092,99,20,'#132c42','#32506c');
 c.setLineDash([15,16]);line(100,485,1140,485,3,'#405d79');c.setLineDash([]);
 for(let i=0;i<19;i++){
  const x=90+i*57;line(x,448,x+10,448,4,'#7a7454');line(x,524,x+10,524,4,'#7a7454');
 }
 for(const x of [177,625,1025])rect(x-69,445,138,82,16,'#18354d','#50728b');
 if(viaBay.size||rides.A.concat(rides.B).some(s=>s.phase==='BYPASS_STOCK')){
  c.setLineDash([10,12]);line(1025,485,1025,585,3,'#8b7555');line(1025,585,467,585,3,'#8b7555');line(467,585,467,485,3,'#8b7555');c.setLineDash([]);
  for(const x of [925,765,595]){
   line(x,575,x-13,585,4,amber);line(x,595,x-13,585,4,amber);
  }
  label(433,585,'빈차 · 재용접 회송',18,amber,600,'right');
 }
 for(const x of [625,1025]){
  rect(x-95,243,190,183,17,'#091623');rect(x-95,238,190,179,17,'#253e54','#506b85',2);
  for(let i=0;i<7;i++)rect(x-79,252+23*i,158,12,4,'#172d41');
  for(const dx of [-54,39])rect(x+dx,282,15,91,5,'#819bb2','#101e2b',3);
  for(const dx of [-82,82])for(const dy of [-75,75])dot(x+dx,327+dy,3,'#a8bfd1');
 }
 rect(426,251,69,45,9,'#314c64');label(460,274,'공구',16,text,650,'center');
 rect(862,246,42,44,9,'#365571');dot(883,268,15,'#132333');dot(883,268,9,cyan);
 k.getContext('2d').drawImage(canvas,0,0);return k;
}
const fixed=floor();
function arm([x,y],[a,b],col){
 const vx=a-x,vy=b-y,d=Math.max(1,Math.hypot(vx,vy)),p=Math.sqrt(Math.max(0,143*143-d*d/4));
 const ex=(x+a)/2+vy*p/d,ey=Math.max(245,(y+b)/2-vx*p/d);
 rect(x-36,y-36,72,72,15,'#324d65','#7192ac',2);
 dot(x,y,32,'#0a1928');dot(x,y,25,'#7d94a8');
 for(const [u,v,h,j] of [[x,y,ex,ey],[ex,ey,a,b]]){
  line(u,v+5,h,j+5,30,'#091622ac');line(u,v,h,j,25,'#829baf');line(u,v-3,h,j-3,18,'#e1e8eb');
 }
 dot(ex,ey,23,'#1c3346');dot(ex,ey,17,col);dot(ex,ey,12,'#dff0f7');
 dot(a,b,15,'#21384b');dot(a,b,9,col);line(a,b,a,b+18,8,'#bdd4e3');
}
function rack(v,i){
 const y={PASS:201,FAIL:371,REWORK:519}[v];
 return [1251+(i%5)*63,y+Math.floor(i/5)*34];
}
function racks(counts){
 for(const [v,y,h] of [['PASS',148,163],['FAIL',320,140],['REWORK',469,145]]){
  rect(1200,y,341,h,16,'#0b1c2e','#2d465f');
  label(1222,y+26,rackName[v]+'  ·  '+v,19,color[v],700);
  label(1519,y+26,counts[v]+'개',20,text,700,'right');
 }
}

// Allocate a rack position until the matching part leaves for repair.
const slots=new Map(),allocated={PASS:[],FAIL:[],REWORK:[]};
for(const s of sorted){
 if(s.group==='SORT'&&s.phase==='CARRY'){
  const code=D.decisions.find(d=>d.part_id===s.part_id&&d.attempt===s.attempt).decision.verdict;
  const list=allocated[code],empty=list.indexOf(null),i=empty<0?list.length:empty;
  list[i]=s.part_id;slots.set(s,{code,index:i});
 }
 if(s.group==='RELOAD'&&s.phase==='TO_AMR'){
  const list=allocated.REWORK,i=list.indexOf(s.part_id);
  if(i>=0)list[i]=null;
 }
}
function prepare(id,index){
 const rows=sorted.filter(s=>s.part_id===id&&(s.group!=='BACK'||s.phase==='BACK_LOADED')&&s.group!=='RESET');
 const stock=[95+(index%3)*83,246+(Math.floor((D.n-1)/3)-Math.floor(index/3))*27];
 const track=[];
 let initial=rows[0].begin,verdict=null,repaired=false,last=null;
 for(const s of rows){
  const {group:g,phase:p}=s;
  let next;
  if(g==='SUPPLY'&&p==='INFEED_EXTEND')next=inbound;
  if(g==='SUPPLY'&&p==='SUPPLY_TRANSPORT')next=carrier(s.carrier,s.end);
  if(p==='FINAL_APPROACH')next=wd;
  if(g==='LOAD'&&p==='CARRY')next=weld;
  if(g==='DELIVER'&&p==='TO_AMR')next=wd;
  if(p==='TRANSPORT')next=idock;
  if(p==='TO_INSPECTION')next=ic;
  if(g==='SORT'&&p==='CARRY'){
   verdict=slots.get(s).code;next=rack(verdict,slots.get(s).index);
  }
  if(g==='RELOAD'&&p==='TO_AMR'){next=idock;verdict=null;repaired=true}
  if(p==='BACK_LOADED')next=viaBay.has(s)?bay:wd;
  if(next){
   track.push({s,from:last||stock,next,verdict,repaired});last=next;
  }
 }
 return {id,initial,stock,track};
}
const tracks=ids.map(prepare);
function locate(row,t){
 let pos=row.stock,col='#7e9bb4',r=null,s=.79;
 for(const m of row.track){
  if(m.s.begin>t)break;
  const u=part(m.s,t);
  pos=move(m.s,m.from,m.next,u);
  const dest=m.verdict ? .68 : 1;s=s+(dest-s)*smooth(u);
  col=m.verdict?color[m.verdict]:m.repaired?amber:cyan;
  r=u===1?m.verdict:null;
 }
 return {id:row.id,pos,col,s,r};
}
const action={INDEX:'공급대 정렬',SUPPLY:'파이프 적재',LOAD:'지그 안착',COUPLE:'고정 · 토치 장착',TRACE:'토치 이동',
 RETURN:'그리퍼 교환',RELEASE:'클램프 해제',DELIVER:'검사대 인계',CLEAR:'시야 확보',VISION:'외관 검사',
 SORT:'자동 분류',RESET:'로봇 복귀',RELOAD:'재용접품 회수',BACK:'빈차 복귀'};
function operation(s){
 if(!s)return '대기';
 return ({WELD:'원주 용접',SUPPLY_TRANSPORT:'용접대로 이송',BACK_LOADED:'재용접 반송',
  FINAL_APPROACH:'도크 진입',STAGED:'도크 앞 대기',SUPPLY_DOCK:'도킹',TRANSPORT:'검사대로 이송',
  BYPASS_STOCK:'우회 복귀',ENTER_STOCK:'공급대 진입',TO_INSPECT:'검사대로 이동',SEEK_REWELD:'재용접 랙 접근'})[s.phase]||
  (s.group==='DELIVER'&&inspect(s)?'검사대 안착':action[s.group]);
}
function cell(x,name,s,t,end){
 label(x,171,name,23,text,700);
 let caption=end?'완료':operation(s);
 if(s)caption=short(s.part_id)+'번  '+(s.attempt===2?'재작업 · ':'')+caption;
 label(x,207,caption,20,s?(s.attempt===2?amber:cyan):dim,650,'left',300);
}
function glint(x,y,r,col){
 const grad=c.createRadialGradient(x,y,1,x,y,r);
 grad.addColorStop(0,col);grad.addColorStop(1,col+'00');dot(x,y,r,grad);
}
function flashes(t){
 const x=645+18*Math.cos(t*.0025),y=324+14*Math.sin(t*.0025);
 glint(x,y,59,'#38c4ff');
 for(let i=0;i<25;i++){
  const a=i*2.39996,u=(t*.0011+i*.61803)%1,r=11+62*u;
  line(x+r*Math.cos(a),y+r*Math.sin(a),x+(r+9)*Math.cos(a),y+(r+9)*Math.sin(a),2.5,i%2?'#ffeeba':amber);
 }
 dot(x,y,9,'white');glint(x,y,16,'#ffffff');
}
function statusCard(x,w,k,t,now,locs,finish){
 const col=unitColor[k],s=now.find(z=>z.carrier===k);
 rect(x,653,w,144,17,'#10263c','#294863');dot(x+25,683,6,col);
 label(x+42,683,'AMR '+k,21,col,750);
 let cargo=locs.find(z=>z.pos.every((v,i)=>Math.abs(v-carrier(k,t)[i])<.05));
 const assigned=D.dispatches.findLast(z=>z.carrier===k&&z.tick<=t);
 const upcoming=assigned&&!s&&sorted.find(z=>z.carrier===k&&z.begin>t&&z.part_id===assigned.part_id&&z.group!=='BACK');
 const name=cargo?short(cargo.id)+'번 적재':s&&s.group!=='BACK'?short(s.part_id)+'번 작업':'빈차';
 label(x+w-21,683,finish?'종료':name,17,dim,500,'right');
 label(x+21,728,finish?'작업 완료':cargo&&!s?'인계 대기':upcoming?short(upcoming.part_id)+'번 배정':operation(s),24,text,700,'left',w-42);
 if(s)progress(x+21,767,w-42,part(s,t),col);
 else label(x+21,768,finish?'생산 종료':cargo?'도크 대기 중':upcoming?'작업 준비 중':'대기 중',17,dim,500);
}
function draw(sec){
 const t=Math.round(sec*H),end=t>=A.steps,now=sorted.filter(s=>active(s,t));
 const w=now.find(welding),v=now.find(inspect),f=now.find(s=>s.group==='SUPPLY'||s.group==='INDEX');
 const locs=tracks.map(row=>locate(row,t));
 const counts={PASS:0,FAIL:0,REWORK:0};
 for(const row of locs)if(row.r)counts[row.r]++;
 const finished=A.parts.filter(p=>p.lead_s<=t/H).length;
 const sent=tracks.filter(r=>r.initial<=t).length;
 header('파이프 연속 생산',sec,'이벤트 시뮬레이션   /   가상 파이프 '+D.n+'개    ·    AMR 2대    ·    로봇 2대    ·    공정 개략도');
 c.drawImage(fixed,0,0);
 cell(69,'01   자재 공급',f,t,end);cell(381,'02   로봇 용접',w,t,end);cell(828,'03   검사 · 분류',v,t,end);
 label(69,424,'투입   '+sent+' / '+D.n+'개',18,dim,650);
 racks(counts);
 for(const k of ['A','B'])cart(carrier(k,t),k,rides[k].some(z=>active(z,t)));
 const wp=locs.find(r=>r.id===w?.part_id),ip=locs.find(r=>r.id===v?.part_id);
 const tool=w&&['COUPLE','RETURN'].includes(w.group),scan=v?.group==='VISION';
 const aim=(s,p,home)=>s&&p?[Math.min(p.pos[0],1160),p.pos[1]-33]:home;
 const arc=w?.phase==='WELD';
 const wa=tool?mix([608,294],[460,258],.5+.5*Math.cos(t*.0016)):
  arc?[645+18*Math.cos(t*.0025),298+14*Math.sin(t*.0025)]:aim(w,wp,[510,325]);
 const ia=scan||v?.group==='CLEAR'||v?.group==='RESET'?[939,305]:aim(v,ip,[939,305]);
 arm([453,387],wa,w?cyan:'#658399');arm([866,388],ia,v?mint:'#658399');
 for(const p of locs)pipe(p.pos,short(p.id),p.col,86*p.s,30*p.s);
 if(arc)flashes(t);
 if(scan){
  const x=969+112*(.5-.5*Math.cos(part(v,t)*Math.PI*4));
  c.fillStyle='#5ee7b13a';c.beginPath();c.moveTo(883,268);c.lineTo(x,275);c.lineTo(x,377);c.fill();
  line(x,275,x,377,4,mint);glint(x,327,25,mint);
 }
 const decision=D.decisions.findLast(d=>d.tick<=t);
 if(decision){
  const code=decision.decision.verdict;
  rect(1206,560,326,44,10,'#11283f');label(1222,582,'최근 판정',17,dim,600);
  label(1519,582,short(decision.part_id)+'번   '+code,18,color[code],700,'right');
 }
 statusCard(40,278,'A',t,now,locs,end);statusCard(334,278,'B',t,now,locs,end);
 const d=D.dispatches.findLast(d=>d.tick<=t),repair=d?.kind==='repair';
 rect(628,653,582,144,17,'#10263c','#294863');
 heading(651,681,'자동 배차 기록');if(d){
  label(1186,681,exact(d.tick/H),18,dim,600,'right');
  label(651,717,short(d.part_id)+'번    '+kinds[d.kind]+'    →    AMR '+d.carrier,24,repair?amber:mint,750);
  wrap(651,751,d.reason,533);
 }
 rect(1226,653,334,144,17,'#10263c','#294863');
 heading(1250,683,'최종 분류');
 label(1534,687,finished+' / '+D.n+'개',27,text,700,'right');
 progress(1250,719,284,finished/D.n,mint);
 label(1250,761,'재용접 착수',18,dim,600);
 label(1534,761,sorted.filter(s=>s.attempt===2&&s.phase==='WELD'&&s.begin<=t).length+'회',21,amber,700,'right');
 progress(40,849,1310,sec/END,cyan);
 label(1559,852,'종료 '+time(END),20,dim,600,'right');
 $('seek').value=sec;$('timer').textContent=time(sec)+' / '+time(END);
}

const kpis={duration_s:'전체 소요 시간 (초)',throughput_per_hour:'처리량 (개/시간)',good_per_hour:'양품 생산량 (개/시간)',
 completed:'최종 분류 (개)',passed:'출하 (개)',failed:'격리 (개)',inspections:'검사 (회)',reworks:'재용접 (회)',mean_lead_s:'평균 주문 완료 시간 (초)'};
const sign=(n,p=1)=>(n>0?'+':'')+num(n,p);
const base='기존 병렬 반복',dynamic='동적 연속 운전';
let run=false,seconds=0,last=0,previous=-1;
function play(state){
 run=state;last=performance.now();$('play').textContent=state?'일시 정지':'재생';
}
window.seekSeconds=s=>{
 play(false);seconds=Math.max(0,Math.min(END,s));draw(seconds);
};
window.showSummary=()=>{
 window.seekSeconds(END);
 header('생산 성과 비교',END,'가상 파이프 '+D.n+'개    /    기존 병렬 반복 추산과 동적 연속 운전 모의 결과');
 ['duration_s','throughput_per_hour','good_per_hour'].forEach((key,i)=>{
  const x=40+514*i;
  rect(x,131,491,150,20,'#142d45');
  label(x+25,165,kpis[key],21,dim);
  label(x+25,228,num(B[key],2)+'   →   '+num(A[key],2),33,text,700,'left',305);
  label(x+467,228,sign(100*(A[key]/B[key]-1))+'%',28,mint,700,'right');
 });
 const panel=(x,title,rows,fn)=>{
  rect(x,303,750,495,21,'#11263a');label(x+24,344,title,25,text,700);
  label(x+397,394,base,19,dim,600,'right');label(x+568,394,dynamic,19,cyan,600,'right');
  label(x+710,394,'변화',19,dim,600,'right');
  Object.entries(rows).forEach(([k,n],i)=>{
   const y=441+i*44,b=fn(B,k),a=fn(A,k);
   line(x+24,y-21,x+726,y-21,1,'#29445e');
   label(x+24,y,n,20,text);label(x+397,y,num(b),22,dim,600,'right');
   label(x+568,y,num(a),22,cyan,700,'right');label(x+710,y,sign(a-b),21,text,600,'right');
  });
 };
 panel(40,'설비 가동률  (%)     ·     변화  (%p)',units,(s,k)=>s.resources[k].utilization_pct);
 panel(810,'공정별 평균 대기시간  (초)',stages,(s,k)=>s.waits[k].mean_s);
 label(43,851,'기존 3개 병렬 기록을 배치 간 지연 없이 반복한 조건과 비교했습니다. 시간당 수치는 이번 주문량 기준 환산값입니다.',20,dim,500);
};
function table(id,heads,rows){
 const tb=document.createElement('table');
 for(const [i,vals] of [heads,...rows].entries()){
  const tr=tb.insertRow();
  for(const v of vals){const cell=document.createElement(i?'td':'th');cell.textContent=v;tr.append(cell)}
 }
 $(id).append(tb);
}
$('context').textContent='두 방식 모두 '+D.n+'개를 처리합니다. 기존 병렬은 3개 작업의 시뮬레이션 기록을 배치 간 지연 없이 반복한 추산값입니다. '+
 (D.n%3?'마지막 배치는 남은 수량만 반영했습니다. ':'')+'시간당 수치는 전체 주문을 처리하는 데 걸린 시간으로 환산했습니다.';
const heads=['항목',base+' (추산)',dynamic+' (모의)','변화'];
table('kpi',heads,Object.entries(kpis).map(([k,s])=>{
 const n=Number.isInteger(A[k])&&Number.isInteger(B[k])?0:2;
 return [s,num(B[k],n),num(A[k],n),sign(A[k]-B[k],n)];
}));
table('usage',['설비',base+' (%)',dynamic+' (%)','변화 (%p)','동적 점유율 (%)'],Object.entries(units).map(([k,s])=>{
 const a=A.resources[k],b=B.resources[k];
 return [s,num(b.utilization_pct),num(a.utilization_pct),sign(a.utilization_pct-b.utilization_pct),num(a.occupancy_pct)];
}));
table('queues',['공정',base+' (초)',dynamic+' (초)','변화 (초)','동적 최대 (초)','방문 수'],Object.entries(stages).map(([k,s])=>{
 const a=A.waits[k],b=B.waits[k];
 return [s,num(b.mean_s,2),num(a.mean_s,2),sign(a.mean_s-b.mean_s,2),num(a.max_s),a.count];
}));
table('history',['파이프','검사 이력','첫 투입 (초)','최종 분류 (초)','투입 후 소요 (초)'],A.parts.map(p=>[
 short(p.part_id)+'번',D.decisions.filter(d=>d.part_id===p.part_id).map(d=>d.decision.verdict).join(' → '),
 num(p.first_service_s),num(p.lead_s),num(p.after_start_s)
]));
table('dispatch',['결정 시각','파이프','유형','배정','판단 근거'],D.dispatches.map(d=>[
 exact(d.tick/H),short(d.part_id)+'번',kinds[d.kind],'AMR '+d.carrier,d.reason
]));
[...$('dispatch').querySelectorAll('tr')].slice(1).forEach((row,i)=>{
 const cell=row.cells[0],button=document.createElement('button');button.textContent=cell.textContent;
 button.onclick=()=>{window.seekSeconds(D.dispatches[i].tick/H);canvas.scrollIntoView()};
 cell.replaceChildren(button);
});
function jump(name,sec){
 const b=document.createElement('button');b.textContent=name;
 b.onclick=()=>{window.seekSeconds(sec);canvas.scrollIntoView()};$('marks').append(b);
}
jump('첫 용접',sorted.find(s=>s.phase==='WELD').begin/H+4);
jump('첫 검사',sorted.find(s=>s.phase==='RGB_SCAN').begin/H+5);
const repair=D.dispatches.find(d=>d.kind==='repair');
if(repair)jump('재용접 배차',repair.tick/H);
jump('재용접 회송',sorted.find(s=>s.phase==='BACK_LOADED').begin/H+12);
jump('재검사',sorted.find(s=>s.phase==='RGB_SCAN'&&s.attempt===2).begin/H+8);
jump('최종 분류',END);
const summary=document.createElement('button');summary.textContent='성과 비교';
summary.onclick=()=>{window.showSummary();canvas.scrollIntoView()};$('marks').append(summary);
function toggle(){
 if(seconds>=END)seconds=0;
 play(!run);
}
$('play').onclick=toggle;$('seek').max=END;$('seek').oninput=e=>window.seekSeconds(+e.target.value);
$('full').onclick=()=>canvas.requestFullscreen();$('reset').onclick=()=>{window.seekSeconds(0);play(true)};
document.addEventListener('keydown',e=>{
 if(e.target.closest('button,input,select'))return;
 if(e.code==='Space'){e.preventDefault();toggle()}
 if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();window.seekSeconds(seconds+(e.key==='ArrowRight'?10:-10))}
});
function frame(now){
 if(run&&!document.hidden){
  seconds=Math.min(END,seconds+Math.min(.15,Math.max(0,(now-last)/1000))*Number($('speed').value));
  if(now-previous>28||seconds>=END){draw(seconds);previous=now}
  if(seconds>=END)play(false);
 }
 last=now;requestAnimationFrame(frame);
}
const capture=new URLSearchParams(location.search).has('capture');
if(capture)document.body.className='capture';
const initial=new URLSearchParams(location.search).get('t');
if(initial==='summary')window.showSummary();else window.seekSeconds(Number(initial)||0);
if(!capture){play(initial==null);requestAnimationFrame(frame)}
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.report.read_text(encoding="utf-8"))
    if args.output.exists() and args.report.samefile(args.output):
        parser.error("output would overwrite the input report")
    page = render(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
