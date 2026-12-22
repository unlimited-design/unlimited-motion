// Use a loopback Studio. No generation requests leave this browser.
import assert from 'node:assert/strict';
import {launchBrowser} from '../runtime/js/cdp.mjs';
const base = process.argv[2] || 'http://127.0.0.1:8765';
assert.match(base, /^http:\/\/127\.0\.0\.1:\d+$/);
const tab = await launchBrowser({width:1260,height:920});
const evaluate = expression => tab.evalJson(expression);
async function waitFor(expression) {
  for (let i=0; i<100; i++) {
    if (await evaluate(expression)) return;
    await new Promise(resolve=>setTimeout(resolve, 50));
  }
  assert.fail('Timed out waiting for '+expression);
}
try {
  await tab.send('Page.navigate', {url:base + '/create?mode=normal'});
  await waitFor('document.readyState==="complete" && !!document.getElementById("provider-note")?.textContent');
  const missing = await evaluate(`document.documentElement.dataset.missingConfig.split(' ').filter(Boolean)`);
  if (process.argv.includes('--empty')) assert.ok(missing.includes('OPENROUTER_API_KEY'));
  await evaluate(`
    window.elById = id=>document.getElementById(id);
    window.changeField = (id,value)=>{
      const el=elById(id);
      if (typeof value==='boolean') el.checked=value;
      else el.value=value;
      el.dispatchEvent(new Event('change'));
    };
    window.calls = [];
    const realFetch=window.fetch;
    window.fetch=(url,init)=>{
      if(init?.method==='POST'){
        calls.push([url,init.body.includes?.('image_b64') ?? true]);
        if(!url.endsWith('/preflight')) throw Error('unexpected submission');
      }
      return realFetch(url,init);
    };
    changeField('in-tts','edge');
  `);
  async function checkHint(mode,keys) {
    const shown = await evaluate(`elById('${mode}-config').textContent`);
    const absent = keys.filter(key=>missing.includes(key));
    assert.equal(await evaluate(`elById('${mode}-config').hidden`), !absent.length);
    assert.deepEqual(shown.match(/[A-Z_]+_(?:KEY|ENDPOINT)/g)||[], absent);
    if (absent.length) assert.match(shown,/\.env.*重启/);
  }
  async function review(button) {
    await evaluate(`elById('${button}').click()`);
    await waitFor('elById("cloud-review").open');
    if (missing.includes('OPENROUTER_API_KEY')) {
      assert.equal(await evaluate('elById("cloud-accept").hidden'),true);
      assert.match(await evaluate('elById("cloud-errors").textContent'),/\.env.*OPENROUTER_API_KEY/);
    } else {
      assert.equal(await evaluate('elById("cloud-accept").hidden'),false);
      assert.equal(await evaluate('elById("cloud-accept").disabled'),true);
    }
    await evaluate(`new Promise(done=>{
      elById('cloud-review').addEventListener('close',()=>done(true),{once:true});
      elById('cloud-cancel').click();
    })`);
    await waitFor(`!elById('${button}').disabled`);
  }
  await checkHint('normal',['OPENROUTER_API_KEY']);
  await evaluate("elById('in-topic').value='test'");
  await review('btn-submit');
  await evaluate("changeField('in-tts','minimax');changeField('in-image-mode','illustrate_svg')");
  await checkHint('normal',['OPENROUTER_API_KEY','QIANFAN_API_KEY','MINIMAX_API_KEY']);
  await evaluate(`elById('mode-creative').click();
    const files = new DataTransfer();
    files.items.add(new File(['fixture'],'input.png',{type:'image/png'}));
    elById('creative-file').files=files.files;
    elById('creative-file').dispatchEvent(new Event('change'));`);
  await checkHint('creative',['OPENROUTER_API_KEY']);
  await review('creative-submit');
  await evaluate("elById('paper-portrait').click()");
  await review('portrait-start');
  await evaluate("elById('mode-svg').click()");
  await checkHint('svg',[]);
  await evaluate("changeField('svg-engine','qianfan');changeField('svg-planner','openrouter')");
  await checkHint('svg',['QIANFAN_API_KEY','OPENROUTER_API_KEY']);
  await evaluate("changeField('svg-stylize',true)");
  await checkHint('svg',['OPENROUTER_API_KEY','QIANFAN_API_KEY']);
  await evaluate("changeField('svg-engine','mlx-q8');changeField('svg-planner','local')");
  await checkHint('svg',['OPENROUTER_API_KEY']);
  await evaluate("changeField('svg-engine','mlx-q8');changeField('svg-planner','local');changeField('svg-stylize',false)");
  await checkHint('svg',[]);
  await evaluate("changeField('rig-provider','openai')");
  await checkHint('rig',['OPENAI_API_KEY']);
  await evaluate("changeField('rig-provider','local')");
  await checkHint('rig',[]);
  assert.deepEqual(await evaluate('calls'),[
    ['/api/generate/preflight',false], ['/api/creative/preflight',false], ['/api/creative/preflight',false]
  ]);
  if (!missing.includes('OPENROUTER_API_KEY')) {
    // Exercise both consent paths with simulated submissions. No file reaches the server.
    await evaluate(`
      window.submissions=[];
      const preflightOnly=window.fetch;
      window.fetch=(url,init)=>{
        if(init?.method!=='POST' || url.endsWith('/preflight')) return preflightOnly(url,init);
        const {provider,cloud_consent,approved_services,image_b64}=JSON.parse(init.body);
        submissions.push([url,provider,cloud_consent,approved_services,!!image_b64]);
        return Response.json({error:'fixture stop'},{status:400});
      };
      elById('mode-creative').click();
      elById('paper-direct').click();
    `);
    for (const [button,path] of [['creative-submit','/api/creative'],['portrait-start','/api/paper-portrait/start']]) {
      await evaluate(`elById('${button}').click()`);
      await waitFor('elById("cloud-review").open');
      await evaluate(`document.querySelector('#cloud-items input').click();elById('cloud-accept').click()`);
      await waitFor('submissions.length>0');
      assert.deepEqual(await evaluate('submissions.shift()'),[path,'OpenRouter',true,['creative'],true]);
      if (button==='creative-submit') await evaluate("elById('paper-portrait').click()");
    }
  }
  console.log('Cloud checks OK: generation, creative, portrait, SVG, voice, rig. No uploads or jobs.');
} finally { await tab.close(); }
