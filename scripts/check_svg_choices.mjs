// Exercise the real form and its preflight contract without sending any jobs to providers.
import assert from 'node:assert/strict';
import {launchBrowser} from '../runtime/js/cdp.mjs';
const base = process.argv[2] || 'http://127.0.0.1:8765';
assert.match(base, /^http:\/\/127\.0\.0\.1:\d+$/);
const tab = await launchBrowser({width:1340, height:900});
try {
  await tab.send('Page.navigate', {url:base+'/create?mode=svg'});
  for (let n=0;n<100;n++) {
    if (await tab.evalJson('!!document.querySelector("#svg-planner") && document.readyState==="complete"')) break;
    await new Promise(resolve=>setTimeout(resolve,60));
  }
  const matrix = await tab.evalJson(`(async()=>{
    const input=svgEl('file'), dt=new DataTransfer();
    dt.items.add(new File(['fixture'],'cat.jpg',{type:'image/jpeg'}));
    input.files=dt.files; input.dispatchEvent(new Event('change'));
    svgEl('kind').value='animal';
    svgEl('prompt').value='测试';
    const original=window.fetch;
    const rows=[];
    try {
      window.fetch=async(url,init)=>{
        if(url==='/api/svg-motion') throw new Error('Unexpected job');
        if(url!=='/api/svg-motion/preflight') return original(url,init);
        const req=JSON.parse(init.body);
        const res=await original(url,init);
        const check=await res.json();
        if (!res.ok) throw new Error(check.error);
        rows.push([req.engine,req.recognizer,req.planner,req.driver,
          check.services.map(s=>s.id), 'image_b64' in req, svgEl('route').textContent,
          req.preset, req.topic, svgEl('ai').hidden, svgEl('prompt').disabled, svgEl('basic').hidden]);
        return Response.json({error:'fixture stop'},{status:400});
      };
      const values=id=>[...svgEl(id).options].map(o=>o.value);
      for(const engine of values('engine')) for(const recognizer of values('recognizer'))
        for(const planner of values('planner')) for(const driver of values('driver')) {
          if (['basic','agent'].includes(planner) && (recognizer !== 'openrouter' || driver !== 'both')) continue;
          for(const [id,v] of Object.entries({engine,recognizer,planner,driver})) {
            svgEl(id).value=v;
            svgEl(id).dispatchEvent(new Event('change'));
          }
          await svgEl('form').onsubmit({preventDefault(){}});
        }
      return rows;
    } finally {window.fetch=original;}
  })()`);
  assert.equal(new Set(matrix.map(row=>row.slice(0,4).join('/'))).size,60);
  for(const [engine,recognizer,planner,driver,services,uploaded,hint,preset,topic,hidden,disabled,presetsHidden] of matrix){
    assert.equal(uploaded,false);
    assert.deepEqual([hidden,disabled,presetsHidden], [['basic','agent'].includes(planner),planner==='basic',planner!=='basic']);
    if(planner==='basic') assert.deepEqual([recognizer,driver,preset,topic],['structure','rig','hop','小跳后落地']);
    else assert.deepEqual([preset,topic],[null,'测试']);
    const expected=[];
    if(engine==='qianfan')expected.push('svg-qianfan');
    if(engine==='gpt-6.3')expected.push('svg-vector');
    if(recognizer==='openrouter')expected.push('svg-recognition');
    if(planner==='openrouter')expected.push('svg-director');
    if(planner==='agent'){
      expected.push('agent-director');
      assert.deepEqual([recognizer,driver],['structure','rig']);
    }
    assert.deepEqual(services,expected);
    assert.equal(hint.startsWith('全程本地'),!expected.length);
  }
  const available = await tab.evalJson(`(()=>{
    svgEl('planner').value='basic';
    const rows = [];
    for(const kind of ['animal','human','object']) {
      svgEl('kind').value=kind;
      svgSettings();
      rows.push([...svgEl('preset').options].filter(o=>!o.disabled).map(o=>o.value));
    }
    svgEl('preset').value='float';
    svgEl('kind').value='animal';
    svgSettings();
    rows.push(svgEl('preset').value, svgEl('kind').options[3].disabled);
    svgEl('planner').value='local';
    svgSettings();
    rows.push(svgEl('kind').options[3].disabled);
    return rows;
  })()`);
  assert.deepEqual(available, [['hop','tilt','nod'],['hop','tilt','wave'],['hop','sway','float'],'hop',true,false]);
  console.log('SVG form and live preflight OK for', matrix.length, 'combinations');
} finally {
  await tab.close();
}
