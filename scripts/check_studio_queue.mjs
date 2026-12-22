// Run with Node 22+ and Chrome. Only the loopback fixture accepts submissions and deletes.
import assert from 'node:assert/strict';
import {readFile, writeFile} from 'node:fs/promises';
import {createServer} from 'node:http';
import {once} from 'node:events';
import {launchBrowser} from '../runtime/js/cdp.mjs';

const html = await readFile(process.argv[2] || new URL('../studio/static/index.html', import.meta.url));
let submitted;
let preflight;
const jobs = Array.from({length: 123}, (_, i) => ({
  id: 'job-' + i, topic: '测试任务 ' + i, status: 'ok', kind: 'generate',
  created_at: '2026-12-21 16:32:53', mp4_url: '/video/' + i, stage_seconds: {render: 9},
}));
Object.assign(jobs[7], {status:'failed', provider:'retired', mp4_url:null});
Object.assign(jobs[8], {status:'failed', provider:'openrouter', mp4_url:null});
Object.assign(jobs[9], {status:'failed', provider:'local', mp4_url:null});
const requests = [];
let failNextPage = false;
const server = createServer(async (req, res) => {
  const json = data => res.writeHead(200, {'Content-Type': 'application/json'}).end(JSON.stringify(data));
  if (req.url === '/create') return res.writeHead(200, {'Content-Type':'text/html; charset=utf-8'}).end(html);
  const {pathname, searchParams} = new URL(req.url, 'http://localhost');
  if (pathname === '/api/jobs') {
    requests.push(Object.fromEntries(searchParams));
    if (failNextPage) {
      failNextPage = false;
      return res.writeHead(503).end();
    }
    const size = Number(searchParams.get('page_size'));
    if (!searchParams.has('page') || size !== 10) return res.writeHead(400).end();
    const pages = Math.max(1, Math.ceil(jobs.length / size));
    const focus = jobs.findIndex(j => j.id === searchParams.get('focus_id'));
    const page = focus < 0 ? Math.min(pages, Number(searchParams.get('page'))) : Math.floor(focus / size) + 1;
    return json({jobs:jobs.slice((page-1)*size, page*size), total:jobs.length, page, pages, page_size:size, illustrate_svg:true});
  }
  if (req.url === '/api/jobs/delete' && req.method === 'POST') {
    let body = '';
    for await (const chunk of req) body += chunk;
    const {id} = JSON.parse(body);
    const index = jobs.findIndex(j => j.id === id);
    if (index < 0) return res.writeHead(404).end();
    jobs.splice(index, 1);
    return json({ok:true});
  }
  if (req.url === '/api/generate/preflight') {
    let raw = '';
    for await (const chunk of req) raw += chunk;
    preflight = JSON.parse(raw);
    const services = ['director','illustration','vector','edge'].map(id=>({id,name:id,data:'本次服务范围'}));
    return json({services,errors:preflight.tts==='minimax' ? ['缺少 MINIMAX_API_KEY'] : []});
  }
  if (req.url === '/api/generate' && req.method === 'POST') {
    let raw = '';
    for await (const chunk of req) raw += chunk;
    submitted = JSON.parse(raw);
    const job = {id:'new-job', status:'running', topic:'新任务', kind:'generate'};
    jobs.unshift(job);
    return json({job});
  }
  if (req.url === '/api/runs') return json({});
  res.writeHead(404).end();
});

const tab = await launchBrowser({width:1320, height:940});
const evaluate = expression => tab.evalJson(expression);
async function waitFor(expression) {
  for (let i = 0; i < 175; i++) {
    if (await evaluate(expression)) return;
    await new Promise(resolve => setTimeout(resolve, 40));
  }
  assert.fail('Timed out waiting for ' + expression);
}
try {
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  await tab.send('Page.navigate', {url:'http://127.0.0.1:' + server.address().port + '/create'});
  await waitFor('document.querySelector("#jobs-list video") !== null');
  await evaluate(`
    const pagers = [...document.querySelectorAll('.queue-pager')];
    const list = document.getElementById('jobs-list');
    const jump = n => {
      const menu = pagers[0].querySelector('select');
      menu.value = n;
      menu.dispatchEvent(new Event('change'));
    };
    window.confirm = () => true;
  `);
  async function checkPage(n) {
    await waitFor('!queueLoading');
    const last = Math.max(1, Math.ceil(jobs.length / 10));
    const shown = jobs.slice((n-1)*10, n*10);
    assert.deepEqual(await evaluate('[...list.children].map(c => c.dataset.id)'), shown.map(j => j.id));
    assert.equal(await evaluate('list.querySelectorAll("video").length'), shown.filter(j => j.mp4_url).length);
    assert.deepEqual(await evaluate(`pagers.map(p => {
      const [prev, select, next] = p.children;
      return [p.hidden, prev.disabled, +select.value, select.length, next.disabled];
    })`), Array(2).fill([last === 1, n === 1, n, last, n === last]));
  }
  await checkPage(1);
  assert.match(await evaluate('list.children[7].textContent'), /旧版模型（已停用）/);
  assert.match(await evaluate('list.children[9].textContent'), /历史本地任务/);
  assert.deepEqual(await evaluate('Array.from(list.querySelectorAll("[data-resume-job]"), b => b.dataset.resumeJob)'),
                   ['job-8']);
  assert.deepEqual(requests[0], {page:'1', page_size:'10'});
  async function checkScrollEdges() {
    const styles = await evaluate(`(() => {
      const page = getComputedStyle(document.scrollingElement);
      return [page.backgroundColor, getComputedStyle(document.body).backgroundColor, page.overscrollBehaviorY];
    })()`);
    assert.deepEqual(styles, ['rgb(11, 16, 27)', 'rgb(11, 16, 27)', 'auto']);
  }
  await checkScrollEdges();
  if (process.argv[3]) await writeFile(process.argv[3] + '-desktop.png', await tab.screenshotPng());

  // Simulate the extra height of an image preview without picking or submitting a file.
  await evaluate(`
    const panel = document.getElementById('create-panel');
    const preview = document.getElementById('upload-preview');
    const panelTop = () => panel.getBoundingClientRect().top;
    const headerBottom = () => document.querySelector('header').getBoundingClientRect().bottom;
    preview.style.height = '120px';
  `);
  for (const [width, height] of [[1490, 846], [1024, 650]]) {
    await tab.send('Emulation.setDeviceMetricsOverride', {width, height, deviceScaleFactor:1, mobile:false});
    await evaluate('scrollTo(0, 0); panel.scrollTop = 0');
    await waitFor('Math.abs(panelTop() - headerBottom() - 24) <= 1 && panel.getBoundingClientRect().bottom <= innerHeight - 23');
    const initialTop = await evaluate('panelTop()');
    for (const y of ['900', 'document.documentElement.scrollHeight']) {
      await evaluate('scrollTo(0, ' + y + ')');
      assert.ok(await evaluate('scrollY > 800 && panel.scrollTop === 0'));
      assert.ok(Math.abs(await evaluate('panelTop()') - initialTop) <= 1);
    }
    const queueY = await evaluate('scrollY');
    await tab.send('Input.dispatchMouseEvent', {
      type:'mouseWheel', x:width - 160, y:height - 80, deltaX:0, deltaY:500,
    });
    await evaluate('new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done(true))))');
    assert.ok(await evaluate('Math.abs(scrollY + innerHeight - document.scrollingElement.scrollHeight) <= 1'));
    assert.equal(await evaluate('getComputedStyle(panel).overscrollBehaviorY'), 'contain');
    await evaluate('panel.scrollTop = panel.scrollHeight');
    assert.ok(await evaluate(`panel.scrollTop > 0 &&
      document.getElementById('btn-submit').getBoundingClientRect().bottom <= panel.getBoundingClientRect().bottom`));
    assert.equal(await evaluate('scrollY'), queueY);
    if (process.argv[3]) await writeFile(process.argv[3] + '-scroll-' + width + '.png', await tab.screenshotPng());
  }
  await evaluate('preview.style.height = ""; panel.scrollTop = 0; scrollTo(0, 0)');
  await tab.send('Emulation.setDeviceMetricsOverride', {width:1320, height:940, deviceScaleFactor:1, mobile:false});
  await evaluate('pagers[0].lastElementChild.click()');
  await checkPage(2);
  failNextPage = true;
  await evaluate('jump(3)');
  await checkPage(2);
  assert.match(await evaluate('queueCount.textContent'), /读取失败/);
  await waitFor('!queueLoading && queueCount.textContent.includes("11–20")');
  assert.deepEqual(requests.at(-1), {page:'2', page_size:'10'});
  await evaluate('const player = list.querySelector("video"); const details = list.querySelector("details"); details.open = true;');
  jobs[0].topic = '另一页任务更新';
  Object.assign(jobs[11], {status:'running', mp4_url:null, progress_pct:18});
  await evaluate('refreshJobs()');
  jobs[11].progress_pct = 42;
  jobs.unshift({id:'other', status:'running', topic:'其他人提交'});
  await evaluate('refreshJobs()');
  await checkPage(2);
  assert.equal(await evaluate('player.isConnected && details.isConnected && details.open'), true);
  assert.equal(await evaluate('list.querySelector(".job-progress-pct").textContent'), '42%');
  await evaluate('jump(13)');
  await checkPage(13);
  await evaluate('pagers[1].firstElementChild.click()');
  await checkPage(12);
  await evaluate('jump(13)');
  jobs.length = 121;
  await evaluate('refreshJobs()');
  await checkPage(13);
  await evaluate('list.querySelector("[data-remove-job]").click()');
  await waitFor('list.children.length === 10');
  await checkPage(12);
  assert.deepEqual(await evaluate(`(() => {
    selectedNormal = new File(['test'], 'example.png', {type:'image/png'});
    audit.checked = true;
    speech.value='edge';
    imageStrategy.value='original';
    imageStrategy.dispatchEvent(new Event('change'));
    const state = [audit.checked, audit.disabled, speech.value, imageStrategy.disabled, speech.disabled];
    imageStrategy.value='illustrate_svg';
    imageStrategy.dispatchEvent(new Event('change'));
    return [...state, speech.value, imageStrategy.value, audit.disabled];
  })()`), [false,true,'edge',false,false,'edge','illustrate_svg',false]);
  await evaluate('document.getElementById("in-topic").value="测试"; speech.value="minimax"; document.getElementById("btn-submit").click()');
  await waitFor('document.getElementById("cloud-review").open');
  assert.equal(await evaluate('document.getElementById("cloud-accept").hidden'),true);
  assert.match(await evaluate('document.getElementById("cloud-errors").textContent'),/MINIMAX_API_KEY/);
  assert.equal(preflight.image_b64,undefined);
  await evaluate('document.getElementById("cloud-cancel").click()');
  await waitFor('!document.getElementById("btn-submit").disabled');
  assert.equal(submitted,undefined);
  await evaluate('speech.value="edge"; document.getElementById("btn-submit").click()');
  await waitFor('document.getElementById("cloud-review").open');
  await evaluate('document.querySelector("#cloud-items input").click()');
  assert.equal(await evaluate('document.getElementById("cloud-accept").disabled'),true);
  await evaluate('document.getElementById("cloud-cancel").click()');
  await waitFor('!document.getElementById("btn-submit").disabled');
  assert.equal(submitted,undefined);
  await evaluate('document.getElementById("btn-submit").click()');
  await waitFor('document.getElementById("cloud-review").open');
  assert.equal(await evaluate('document.querySelectorAll("#cloud-items input:checked").length'),0);
  await evaluate('document.querySelectorAll("#cloud-items input").forEach(item=>item.click()); document.getElementById("cloud-accept").click()');
  await waitFor('list.firstElementChild?.dataset.id === "new-job"');
  await checkPage(1);
  assert.deepEqual([submitted.provider,submitted.tts,submitted.cloud_consent,submitted.l3_audit,submitted.image_mode],
    ['openrouter','edge',true,false,'illustrate_svg']);
  assert.deepEqual(submitted.approved_services,['director','illustration','vector','edge']);
  assert.ok(submitted.image_b64.startsWith('data:image/png;base64,'));
  assert.ok(requests.some(q => q.focus_id === 'new-job'));
  await evaluate('refreshJobs("job-99")');
  await checkPage(11);
  await evaluate('document.querySelector("header [data-tab=rig]").click()');
  await waitFor('document.querySelector("#view-rig.active") !== null');
  await evaluate('document.querySelector("header [data-tab=create]").click()');
  await checkPage(11);

  await tab.send('Emulation.setDeviceMetricsOverride', {width:390, height:844, deviceScaleFactor:1, mobile:true});
  await checkScrollEdges();
  assert.ok(await evaluate('getComputedStyle(panel).position === "static" && panel.scrollHeight <= panel.clientHeight + 1'));
  await evaluate('jump(2); document.querySelector(".queue-head").scrollIntoView(); jump(3)');
  await checkPage(3);
  assert.equal(await evaluate(`pagers.every(p => p.getBoundingClientRect().right <= innerWidth &&
    p.getBoundingClientRect().left >= 0) && pagers[0].getBoundingClientRect().top >= document.querySelector('header').offsetHeight`), true);
  if (process.argv[3]) await writeFile(process.argv[3] + '-mobile.png', await tab.screenshotPng());
  for (const count of [10, 0]) {
    jobs.length = count;
    await evaluate('refreshJobs()');
    await checkPage(1);
  }
  assert.equal(await evaluate('document.getElementById("queue-empty").hidden'), false);
  assert.ok(requests.every(q => q.page && q.page_size === '10'));
  console.log('Queue OK: sticky form, independent scrolling, paged polling, retry, progress, players, delete, focus, tab switching, mobile, empty');
} finally {
  await tab.close();
  server.close();
}
