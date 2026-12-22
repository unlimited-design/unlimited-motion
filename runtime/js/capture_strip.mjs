import {shotClient, offlineStage} from './shot_client.mjs';
/**
 * L3 Keyframe Strip Capturer: renders 4 representative timestamps of a single shot
 * (with its real subtitle text overlay) inside headless Chromium for visual semantic auditing.
 */
import fs from 'node:fs';
import path from 'node:path';
import { launchBrowser } from './cdp.mjs';

function readStdin() {
  return fs.readFileSync(0, 'utf-8');
}

function findActiveSubtitle(cues, localT) {
  for (const cue of cues || []) {
    if (localT >= cue.start - 0.04 && localT <= cue.end + 0.08) {
      return cue.text;
    }
  }
  return '';
}

function pickFourTimes(ctx) {
  const dur = Math.max(Number(ctx.duration) || 4, 0.8);
  const anchorStarts = Object.values(ctx.anchors || {})
    .map((a) => (a && typeof a.start === 'number' ? Math.min(dur - 0.15, Math.max(0.15, a.start + 0.25)) : null))
    .filter((v) => v !== null)
    .sort((a, b) => a - b);

  if (anchorStarts.length >= 2) {
    return [
      Number(Math.min(0.35, dur * 0.1).toFixed(2)),
      Number(anchorStarts[0].toFixed(2)),
      Number(anchorStarts[anchorStarts.length - 1].toFixed(2)),
      Number(Math.max(0.2, dur - 0.25).toFixed(2)),
    ];
  }
  return [
    Number((dur * 0.08).toFixed(2)),
    Number((dur * 0.36).toFixed(2)),
    Number((dur * 0.68).toFixed(2)),
    Number(Math.max(0.2, dur - 0.25).toFixed(2)),
  ];
}

const STRIP_HTML = `<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body { margin: 0; padding: 0; width: 1280px; height: 720px; overflow: hidden; background: #0b1220; font-family: 'PingFang SC', sans-serif; }
  #root { position: relative; width: 1280px; height: 720px; }
  #stage { position: absolute; inset: 0; width: 1280px; height: 720px; }
  #stage > svg { display: block; width: 1280px; height: 720px; }
  #tc { position: absolute; top: 14px; left: 18px; padding: 5px 12px; border-radius: 8px; background: rgba(0,0,0,0.72); color: #fde047; font-size: 20px; font-weight: 700; z-index: 20; }
  #sub { position: absolute; left: 60px; right: 60px; bottom: 24px; text-align: center; z-index: 20; }
  #sub span { display: inline-block; padding: 10px 24px; border-radius: 12px; background: rgba(10,14,24,0.86); color: #fff; font-size: 26px; font-weight: 600; }
</style>
</head>
<body><div id="root"><div id="stage"></div><div id="tc"></div><div id="sub"><span></span></div></div></body>
</html>`;

async function main() {
  const { code, ctx, cues, sharedBaseCode, outDir } = JSON.parse(readStdin());
  fs.mkdirSync(outDir, { recursive: true });

  const worker = shotClient(code, sharedBaseCode, ctx);
  const times = pickFourTimes(ctx);
  const browser = await launchBrowser({ width: 1280, height: 720 });
  const frames = [];

  try {
    await offlineStage(browser, STRIP_HTML);
    for (let i = 0; i < times.length; i++) {
      const t = times[i];
      const svg = await worker.render(t);
      const sub = findActiveSubtitle(cues, t);
      await browser.evalJson(`(() => {
        document.getElementById('stage').innerHTML = ${JSON.stringify(svg)};
        document.getElementById('tc').textContent = ${JSON.stringify(`t=${t.toFixed(2)}s`)};
        const sp = document.querySelector('#sub span');
        sp.textContent = ${JSON.stringify(sub || '(无字幕)')};
      })()`);
      const png = await browser.screenshotPng();
      const outPath = path.join(outDir, `k_${i + 1}.png`);
      fs.writeFileSync(outPath, png);
      frames.push({ t, subtitle: sub, path: outPath });
    }
  } finally {
    worker.close();
    await browser.close();
  }

  process.stdout.write(JSON.stringify({ ok: true, frames }));
}

main().catch((err) => {
  process.stderr.write(String(err.stack || err));
  process.exit(1);
});
