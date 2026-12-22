import assert from 'node:assert/strict';
import {writeFile} from 'node:fs/promises';
import {launchBrowser} from '../runtime/js/cdp.mjs';

const base = process.argv[2] || 'http://127.0.0.1:8765';
assert.match(base, /^http:\/\/127\.0\.0\.1:\d+$/);
const tab = await launchBrowser({width:1440, height:940});
const check = expression => tab.evalJson(expression);
const pages = ['create', 'library', 'rig'];

async function waitFor(expression) {
  for (let i=0; i<130; i++) {
    if (await check(expression)) return;
    await new Promise(resolve => setTimeout(resolve, 60));
  }
  assert.fail('Timed out waiting for ' + expression);
}

async function checkNavigation() {
  assert.deepEqual(await check(`[...document.querySelectorAll('header nav a')]
    .filter(a => a.getClientRects().length).map(a => a.pathname)`), pages.map(id => '/' + id));
  for (const id of ['library', 'rig', 'create']) {
    await check(`document.querySelector('nav [data-tab="${id}"]').click()`);
    assert.deepEqual(await check(`[location.pathname, document.querySelector('nav [aria-current="page"]').dataset.tab,
      ...Array.from(document.querySelectorAll('.view.active'), view => view.id)]`), ['/' + id, id, 'view-' + id]);
    assert.ok(await check("document.documentElement.scrollWidth <= innerWidth"));
  }
}

try {
  await tab.send('Page.navigate', {url:base + '/create'});
  await waitFor("document.querySelector('#queue-count')?.textContent.length > 0");
  assert.equal(await check('document.querySelector("h1").textContent'), 'Open Motion Studio');
  assert.equal(await check('document.querySelectorAll("input[type=password]").length'), 0);
  assert.equal(await check("document.querySelector('#in-provider') === null"), true);
  assert.match(await check("document.querySelector('#provider-note').textContent"), /OpenRouter/);
  assert.deepEqual(await check("Array.from(document.querySelectorAll('#in-tts option'), o=>o.value)"),
                   ['system', 'minimax', 'edge']);
  assert.deepEqual(await check("Array.from(document.querySelectorAll('#svg-planner option'), o=>o.value)"),
                   ['basic', 'agent', 'local', 'openrouter']);
  for (const mode of ['svg','creative','normal']) {
    await check(`document.querySelector('#mode-${mode}').click()`);
    assert.equal(await check(`document.getElementById('${mode}-form').hidden`), false);
  }
  await checkNavigation();
  if (process.argv[3]) await writeFile(process.argv[3] + '/desktop.png', await tab.screenshotPng());
  await tab.send('Emulation.setDeviceMetricsOverride', {width:390, height:844, deviceScaleFactor:1, mobile:true});
  await checkNavigation();
  if (process.argv[3]) await writeFile(process.argv[3] + '/mobile.png', await tab.screenshotPng());
  await tab.send('Page.navigate', {url:base + '/#tech'});
  await waitFor("location.hash === '#tech' && !!document.querySelector('nav [data-tab=create][aria-current=page]')");
  assert.equal(await check("document.querySelector('.view.active').id"), 'view-create');
  console.log('Open Motion Studio OK: desktop, mobile, creation modes, library, rig, legacy link fallback');
} finally {
  await tab.close();
}
