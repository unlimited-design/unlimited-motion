/** One bounded, sequential worker per shot. The browser and encoder stay in the parent. */
import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {fileURLToPath} from 'node:url';
import fs from 'node:fs';
import path from 'node:path';

const entry = fileURLToPath(new URL('./shot_worker.mjs', import.meta.url));
const root = path.dirname(entry);

export function shotClient(code, sharedBaseCode, ctx, actorFrames = null) {
  let child, output, closed = false;
  let tail = Promise.resolve();
  function close() {
    closed = true;
    if (child) child.kill('SIGKILL');
  }
  function start() {
    const args = ['--permission', '--max-old-space-size=384', '--allow-fs-read='+root];
    if (actorFrames?.dir) {
      const directory = fs.realpathSync(actorFrames.dir);
      if (path.basename(path.dirname(directory)) !== 'actor_frames' || directory.includes('*')) {
        throw new Error('Unexpected actor frame directory');
      }
      args.push('--allow-fs-read='+directory);
    }
    args.push(entry);
    let exe = process.execPath;
    if (process.platform === 'darwin') {
      args.unshift('-p', '(version 1)(allow default)(deny network*)(deny file-write*)', exe);
      exe = '/usr/bin/sandbox-exec';
    }
    child = spawn(exe, args, {cwd:root, env:{}, stdio:['pipe','pipe','ignore']});
    child.on('error', close);
    child.stdin.on('error', close);
    output = createInterface({input:child.stdout, crlfDelay:Infinity})[Symbol.asyncIterator]();
  }
  async function next(t) {
    if (closed) throw new Error('Shot worker stopped');
    let init;
    if (!child) {
      start();
      init = {code, sharedBaseCode, ctx, actorFrames};
    }
    const timer = setTimeout(close, 6500);
    try {
      child.stdin.write(JSON.stringify({init,t})+'\n');
      const line = await output.next();
      if (line.done) throw new Error('Shot worker failed or exceeded its time limit');
      const {error,svg} = JSON.parse(line.value);
      if (error) throw new Error(error);
      if (typeof svg !== 'string' || /<\s*(script|foreignObject|iframe|embed|object)\b|\son[a-z]+\s*=/i.test(svg)) {
        throw new Error('Unsupported active SVG content');
      }
      return svg;
    } finally {
      clearTimeout(timer);
    }
  }
  return {close, render(t) { return tail = tail.then(()=>next(t)); }};
}

export async function offlineStage(browser, html) {
  await browser.send('Network.enable');
  await browser.send('Network.setBlockedURLs', {urls:['http://*','https://*','ws://*','wss://*','file://*']});
  const csp = '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:; style-src \'unsafe-inline\'; font-src data:">';
  await browser.setHtml(html.replace(/<head\b[^>]*>/i, tag => tag+csp));
}
