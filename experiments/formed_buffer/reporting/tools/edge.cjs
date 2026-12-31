// node tools/edge.cjs [--root DIR] [--channel msedge] [--duration SECONDS]
// Requires Playwright and an installed Edge browser. Playback is offline.
const {chromium}=require('playwright'),path=require('node:path'),fs=require('node:fs');
const {pathToFileURL}=require('node:url'),{parseArgs}=require('node:util');
const {values:args}=parseArgs({options:{
  root:{type:'string',default:path.resolve(__dirname,'..')},
  channel:{type:'string',default:'msedge'},duration:{type:'string'}
}});
const filename=p=>path.resolve(args.root,p);
const read=p=>JSON.parse(fs.readFileSync(filename(p),'utf8'));
const check=(ok,what)=>{if(!ok)throw Error(what)};
(async function(){
 const marks=read('media/chapters.json'), stats=read('analysis/metrics.json');
 const browser=await chromium.launch({channel:args.channel,headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:900}});
  page.setDefaultTimeout(10000);
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push('network '+r.url())});
  fs.mkdirSync(filename('verification'),{recursive:true});
  const shot=stem=>page.screenshot({path:filename('verification/'+stem+'.png')});
  await page.goto(pathToFileURL(filename('index.html')).href);
  await page.waitForFunction(()=> {
   const v=document.querySelector('video');
   return v.duration>0 && !v.paused && v.currentTime>0 && v.readyState>1;
  });
  const video=page.locator('video'),buttons=page.locator('nav button');
  const info=await video.evaluate(v=>({duration:v.duration,width:v.videoWidth,height:v.videoHeight,
    muted:v.muted,loop:v.loop,source:v.currentSrc.split('/').pop()}));
  check(info.source==='FDW_Buffer.webm','expected the new buffer recording');
  check((await page.locator('h1').innerText())==='재용접 회송·공급 버퍼 최적화','incorrect title');
  check((await page.locator('.legend').innerText()).includes('기존 적응형'),'incorrect policy labels');
  check(info.muted&&info.loop&&info.width*9===info.height*16,'muted looping 16:9 movie');
  if(args.duration)check(Math.abs(info.duration-Number(args.duration))<.12,'duration mismatch');
  check(await buttons.count()===marks.length,'chapter count');
  check(await page.locator('#notice').isHidden(),'player error');
  const ready=async (t,paused=false,at=null)=>page.waitForFunction(([t,p,i])=>{
   const v=document.querySelector('video'),markers=[...document.querySelectorAll('nav button')];
   return v.paused===p&&!v.seeking&&v.readyState>1&&Math.abs(v.currentTime-t)<1.4
     &&(i===null || markers[i].getAttribute('aria-current')==='step');
  },[t,paused,at]);
  for(let i=0;i<marks.length;i++){
   const mark=marks[i],button=buttons.nth(i);
   check(mark.time_s<info.duration,'chapter outside film '+i);
   check(Number(await button.getAttribute('data-at'))===mark.time_s,'time '+i);
   check(Number(await button.getAttribute('data-tick'))===mark.tick,'tick '+i);
   check(await button.locator('span').textContent()===mark.title,'title '+i);
   await button.click();
   await ready(mark.time_s,false,i);
  }
  for(let i=0;i<Math.min(marks.length,9);i++){
   await page.keyboard.press(String(i+1));
   await ready(marks[i].time_s,false,i);
  }
  const jumps=page.locator('.cases button');
  const faultIds=stats.adaptive.faults.map(f=>marks.findIndex(m=>m.tick===f.begin)).sort((a,b)=>a-b);
  check(faultIds.every(i=>i>=0)&&await jumps.count()===faultIds.length,'missing fault cue');
  for(const [j,id] of faultIds.entries()){
   const button=jumps.nth(j);
   const i=Number(await button.getAttribute('data-jump'));check(i===id,'fault chapter index');
   await button.click();await ready(marks[i].time_s,false,i);
   check(await button.getAttribute('aria-current')==='step','wrong cue highlight '+j);
  }
  const best=Number(await jumps.first().getAttribute('data-jump'));
  check(best+1<marks.length,'expected a following chapter');
  await buttons.nth(best).click();await ready(marks[best].time_s,false,best);
  await page.keyboard.press('Space');
  const t=await video.evaluate(v=>v.currentTime);
  await ready(t,true);
  await page.keyboard.press('ArrowRight'); await ready(Math.min(t+5,info.duration-.05),true);
  await page.keyboard.press('ArrowLeft'); await ready(Math.max(0, Math.min(t+5,info.duration-.05)-5),true);
  await page.locator('#speed').selectOption('1.5');
  check(await video.evaluate(v=>v.playbackRate)===1.5,'playback speed');
  await page.locator('#speed').selectOption('1');
  await page.locator('#play').click();
  await page.waitForFunction(()=>!document.querySelector('video').paused);
  await page.mouse.move(1,1);
  await page.evaluate(()=>window.scrollTo(0,0));
  await shot('viewer');
  await page.locator('#full').click();
  await page.waitForFunction(()=>!!document.fullscreenElement);
  await page.mouse.move(100,90);
  await page.waitForFunction(()=>document.querySelector('#player').classList.contains('quiet'));
  await page.waitForFunction(()=>getComputedStyle(document.querySelector('#toolbar')).opacity==='0');
  await shot('viewer_fullscreen');
  await page.keyboard.press('Space');
  const paused=await video.evaluate(v=>v.currentTime);
  await ready(paused,true);
  await video.evaluate((v,t)=>{v.currentTime=t},marks[best].time_s);
  await ready(marks[best].time_s,true,best);
  await page.keyboard.press('PageDown');
  await ready(marks[best+1].time_s,false,best+1);
  await page.keyboard.press('PageUp');
  await ready(marks[best].time_s,false,best);
  await page.keyboard.press('f');
  await page.waitForFunction(()=>!document.fullscreenElement);
  await page.keyboard.press('Space');
  await ready(await video.evaluate(v=>v.currentTime),true);
  await page.locator('header a[href="#compare"]').click();
  const checkPlayback=async locator=>{
    const sec=Number(await locator.getAttribute('data-go'));
    check(Number.isFinite(sec)&&sec>=0&&sec<info.duration,'timeline clock');
    await locator.click();
    await ready(sec);
  };
  const rows=['form','arc','scan','fault'];
  const samples=fs.readFileSync(filename('media/shots.csv'),'utf8').trim().split(/\r?\n/).slice(1).map(r=>{
    const q=r.split(',');
    return {tick:Number(q[1]),time:Number(q[4])};
  });
  for(const [i,k] of rows.entries()){
    const intervals=page.locator('.lane[data-kind="'+k+'"] button');
    const n=await intervals.count();
    check(n===[stats.adaptive.completed,stats.adaptive.inspections,stats.adaptive.inspections,3][i],'coverage '+k);
    const values=await intervals.evaluateAll(xs=>xs.map(x=>[x.dataset.go,x.dataset.from,x.dataset.to].map(Number)));
    for(const [time,from,to] of values){
      const s=samples.find(q=>q.time===time);
      check(s&&s.tick>=from&&s.tick<=to,'timeline missed interval '+k);
    }
    await checkPlayback(intervals.nth(Math.floor(n/2)));
  }
  const holds=stats.adaptive.parts.filter(p=>p.fork_hold_s>0);
  const buffer=page.locator('.lane[data-kind="buffer"] [data-from]');
  check(await buffer.count()===holds.length,'missing fork holding times');
  for(const [i,part] of holds.entries()){
    const interval=buffer.nth(i);
    const [a,b]=await interval.evaluate(q=>[+q.dataset.from,+q.dataset.to]);
    check(Math.abs((b-a)/120-part.fork_hold_s)<.00001,'wrong buffer duration '+part.part_id);
    const visible=samples.find(s=>s.tick>a&&s.tick<=b);
    const go=await interval.getAttribute('data-go');
    check(visible ? Number(go)===visible.time : go===null, 'wrong holding frame '+part.part_id);
  }
  const trips=page.locator('.trips [data-trip]');
  check(await trips.count()>=stats.adaptive.reworks,'missing return trips');
  const logFolder=filename('raw'),log=fs.readdirSync(logFolder).find(x=>x.endsWith('.events.jsonl'));
  const legs=fs.readFileSync(path.join(logFolder,log),'utf8').trim().split(/\r?\n/).map(q=>JSON.parse(q)).filter(
    r=>r.event==='PHASE_DONE'&&r.phase==='BACK_LOADED');
  for(const btn of await trips.all()){
    const start=Number(await btn.getAttribute('data-trip'));
    const leg=legs.find(r=>r.begin===start);
    check(leg&&(await btn.innerText()).includes(leg.part_id.slice(-2)+'번 AMR '+leg.carrier),'wrong return part');
    const segment=page.locator('.lane[data-kind="repair"] [data-from="'+start+'"]');
    const t=Number(await btn.getAttribute('data-go'));
    const s=samples.find(q=>q.time===t);
    check(s&&s.tick>start&&s.tick<=Number(await segment.getAttribute('data-to')),'return frame');
    check(t===Number(await segment.getAttribute('data-go')),'return seek differs from timeline');
    await checkPlayback(btn);
  }
  const witness=page.locator('#timeline .track-heading button');
  if(stats.adaptive.overlap_seconds.form_arc_scan>0){
    check(await witness.count()===1,'missing overlap jump');
    const start=Number(await witness.getAttribute('data-go'));
    await witness.click();
    await video.evaluate((v,t)=>{v.pause();v.currentTime=t},start);
    await ready(start,true);
    await page.waitForFunction(()=>['form','arc','scan'].every(k=>
      document.querySelector('.lane[data-kind="'+k+'"] button.hot')));
    await page.mouse.move(1,1);
    await page.locator('#timeline').screenshot({path:filename('verification/viewer_overlap.png')});
  }else{
    check(await witness.count()===0,'unsupported overlap link');
  }
  for(const q of faultIds){
    const link=page.locator('button[data-replay="'+q+'"]');
    await link.click();
    await ready(marks[q].time_s,false,q);
  }
  await page.keyboard.press('Space');
  await page.locator('header a[href="#compare"]').click();
  const pct=(stats.adaptive.finished_per_h/stats.baseline.finished_per_h-1)*100;
  const num=s=>Number(s.replaceAll(',','').replaceAll('%','').replaceAll('−','-'));
  const near=(s,v)=>Number.isFinite(num(s))&&Math.abs(num(s)-v)<.005001;
  check(near(await page.locator('.heading strong').textContent(),pct),'incorrect KPI');
  for(const [name,scale] of [['duration_s',60],['finished_per_h',1],['accepted_per_h',1],['weld_idle_s',1]]){
   const record=page.locator('[data-kpi="'+name+'"]');
   const actual=await record.locator('strong, em, .bases b').allTextContents();
   const [b,c]=['baseline','adaptive'].map(k=>stats[k][name]/scale);
   check(actual.length===3&&[c,c-b,b].every((v,i)=>near(actual[i],v)),'incorrect headline '+name);
  }
  for(const [id,key,val] of [['equipment','resources','utilization_pct'],['waits','waits','mean_s']]){
   const entries=await page.locator('#'+id+' tbody tr').evaluateAll(rs=>rs.map(r=>({id:r.dataset.id,cells:[...r.cells].map(v=>v.innerText)})));
   check(entries.length===8,'missing summary '+id);
   for(const row of entries){
    const [normal,adaptive]=['baseline','adaptive'].map(k=>stats[k][key][row.id]);
    if(key==='waits')check(Number(row.cells[1])===adaptive.count,'wrong denominator '+id+row.id);
    [normal[val],adaptive[val],adaptive[val]-normal[val]].forEach((x,j)=>
      check(near(row.cells[j+2],x), 'unmatched KPI value '+id+' '+row.id+' '+j));
   }
  }
  for(const k of ['clean','jit','baseline','adaptive']){
   const row=await page.locator('tr[data-run="'+k+'"] td').allTextContents(),s=stats[k],o=s.overlap_seconds;
   check([s.duration_s,s.weld_idle_s,o.form_arc,o.form_scan,o.arc_scan,o.form_arc_scan].every((n,i)=>
     Math.abs(num(row[i])-n)<.05001),'incorrect concurrency '+k);
  }
  const deltas=await page.locator('#delays strong').allTextContents();
  check(deltas.length===3&&near(String(deltas.reduce((acc,t)=>acc+num(t.replace('초','')),0)),stats.adaptive.weld_idle_s-stats.baseline.weld_idle_s),'weld breakdown');
  const scenarios=page.locator('#scenarios button');
  const cellCount=await scenarios.count();
  check(cellCount===stats.matrix.length,'wrong scenario count');
  for(let i=0;i<cellCount;i++){
    const cell=scenarios.nth(i);
    const p=Number(await cell.getAttribute('data-p')), scale=Number(await cell.getAttribute('data-scale'));
    const q=stats.matrix.find(r=>r.p===p&&r.scale===scale);
    check(q&&near(await cell.innerText(),q.gain_pct),'wrong gain '+p+'/'+scale);
    await cell.click();
    check(await cell.getAttribute('aria-pressed')==='true','unselected cell');
    const data=await page.locator('.detail').evaluate(el=>Object.fromEntries([...el.querySelectorAll('[id]')].map(s=>[s.id,s.innerText])));
    check(data.condition.includes(Math.round(q.p*100)+'%')&&data.condition.includes(q.n+'쌍')&&near(data.effect,q.gain_pct),'unmatched matrix '+i);
    for(const [id,number] of [['old-time',q.baseline_s],['new-time',q.adaptive_s],['delta',q.delta_s],['triple',q.overlap_s]]){
      check(near(data[id].replace('초',''),number),'incorrect '+id+' cell '+i);
    }
    const tr=await page.locator('tr[data-field]').evaluateAll(rows=>rows.map(r=>[r.dataset.field,...[...r.cells].slice(1).map(c=>c.textContent)]));
    check(tr.length===16,'missing conditional resource or wait entry');
    for(const [key,a,b,delta] of tr){
      const x=q['base_'+key], y=q['new_'+key];
      check(near(a,x)&&near(b,y)&&near(delta,y-x),'conditional drill '+i+' '+key);
    }
    check(data.bounds.replace('초','').split(' ~ ').every((s,i)=>near(s,[q.ci_low_s,q.ci_high_s][i])),'incorrect confidence interval '+i);
  }
  await page.locator('.drill summary').click();
  check(await page.locator('tr[data-field]').first().isVisible(),'conditional details');
  check(await page.locator('.fault-info button').count()===3,'missing fault notes');
  const keyTotals=p=>[
    p.weld_ledger.arrival_wait_s.repair,p.fork_wait_s/p.completed,
    Math.max(...p.parts.map(v=>v.fork_hold_s)),p.avg_fork_occupancy,
    p.mean_wip,p.peak_wip,p.mean_in_process_queue_s,p.mean_total_queue_s
  ];
  const [b,a]=[stats.baseline,stats.adaptive].map(keyTotals);
  const measures=await page.locator('#buffer tr:has(td)').evaluateAll(rows=>
    rows.map(r=>[...r.cells].slice(1).map(q=>q.innerText.replace('%p',''))));
  check(measures.length===a.length,'missing buffer measures');
  for(const [i,vals] of measures.entries()){
    check([b[i],a[i],a[i]-b[i]].every((x,j)=>near(vals[j],x)), 'buffer measure '+i);
  }
  const bars=await page.locator('[data-part]').evaluateAll(ps=>ps.map(p=>[p.dataset.part,...[...p.querySelectorAll('b')].map(b=>Number(b.innerText))]));
  check(bars.length===stats.adaptive.completed,'missing per-part fork chart');
  for(const [id,before,after] of bars){
    for(const [s,val] of [[stats.baseline,before],[stats.adaptive,after]]){
      const part=s.parts.find(p=>p.part_id===id);
      check(part&&Math.abs(val-part.fork_hold_s)<.05001,'incorrect part hold '+id);
    }
  }
  await page.locator('#buffer').screenshot({path:filename('verification/viewer_buffer.png')});
  await page.locator('#timeline').screenshot({path:filename('verification/viewer_timeline.png')});
  await page.locator('#compare').screenshot({path:filename('verification/viewer_metrics.png')});
  await page.locator('header a[href="#files"]').click();
  const hrefs=await page.locator('#files a').evaluateAll(links=>links.map(e=>e.getAttribute('href')));
  for(const href of hrefs)check(fs.existsSync(filename(href)), 'missing file '+href);
  for(const name of ['README.md','analysis/comparison.md','verification/summary.json','analysis/metrics.json','media/FDW_Buffer.mp4','raw/','analysis/','media/','verification/'])
    check(hrefs.includes(name), 'missing storage link '+name);
  const folder=(await page.locator('#location').innerText()).replace(/\/$/,'');
  check(path.resolve(folder).toLowerCase()===path.resolve(args.root).toLowerCase(),'incorrect local path '+folder);
  await page.locator('#files').screenshot({path:filename('verification/viewer_storage.png')});
  await page.locator('footer .action').click();
  for(const size of [[1920,1080],[1366,768],[1024,700],[768,1024],[390,844],[322,692],[960,768],[1152,768],[1700,930]]){
   const [width,height]=size;
   await page.setViewportSize({width,height});
   const measure=await page.evaluate(()=>{
    const v=document.querySelector('video').getBoundingClientRect(), bar=document.querySelector('#toolbar').getBoundingClientRect();
    const overflow=[...document.querySelectorAll('dl > div,.block,td,th,.cases button,nav button,.layout,.transport,.controls,.detail,.track-heading,.fault-info button,#files,#forks>div,.locations a,header')].filter(el=>el.scrollWidth>el.clientWidth+1).map(el=>el.tagName+'.'+el.className+' '+el.innerText.slice(0,12));
    return {width:document.documentElement.scrollWidth,bottom:bar.bottom,aspect:v.width/v.height,overflow};
   });
   check(!measure.overflow.length&&measure.width<=width && measure.bottom<=height+1 && Math.abs(measure.aspect-16/9)<.02,
     'viewport '+size+' '+JSON.stringify(measure));
  }
  const mp4=await page.evaluate(async()=>{
   const film=document.querySelector('video');
   const src=film.querySelector('source[type="video/mp4"]').src;
   film.src=src;film.load();await film.play();
   return {width:film.videoWidth,height:film.videoHeight,duration:film.duration};
  });
  check(mp4.width===info.width && mp4.height===info.height && Math.abs(mp4.duration-info.duration)<.12,'MP4 mismatch '+JSON.stringify(mp4));
  check(!errors.length,JSON.stringify(errors));
  console.log('PASS  Edge file://',JSON.stringify(info),marks.length+' chapters, keyboard, speed, fullscreen, fault cues, trip playback, buffer/part chart, storage links, timeline, '+cellCount+' paired cells, comparison, 9 viewports, MP4 playback');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)})
