import {shotClient} from './shot_client.mjs';
import { makeEyeLens } from './eye_lens.mjs';
/**
 * L1 Sandbox Gate: executes renderShot(t, ctx) (with optional sharedBaseCode) inside an isolated Node vm.
 * Detects syntax errors, runtime exceptions, NaN/undefined attributes, external URLs, and invalid SVG.
 */
import { checkBoundActor } from './walk.mjs';
import fs from 'node:fs';

function readStdin() {
  return fs.readFileSync(0, 'utf-8');
}

function validateSvgString(svg, t) {
  const errors = [];
  if (typeof svg !== 'string') {
    return [`At t=${t.toFixed(2)}s: renderShot did not return a string (got ${typeof svg}).`];
  }
  const trimmed = svg.trim();
  if (!trimmed.startsWith('<svg') || !trimmed.endsWith('</svg>')) {
    errors.push(`At t=${t.toFixed(2)}s: return value must be a complete <svg ...>...</svg> string.`);
  }
  if (/\b(?:NaN|Infinity)\b/.test(trimmed)) {
    errors.push(`At t=${t.toFixed(2)}s: SVG contains NaN or Infinity values.`);
  }
  if (/=\s*["'][^"']*\bundefined\b[^"']*["']/.test(trimmed)) {
    errors.push(`At t=${t.toFixed(2)}s: SVG attribute contains 'undefined'.`);
  }
  const extUrls = [...trimmed.matchAll(/\b(?:href|xlink:href|src)\s*=\s*["'](https?:\/\/[^"']+)["']/gi)];
  if (extUrls.length > 0) {
    errors.push(`At t=${t.toFixed(2)}s: external network resource not allowed (${extUrls[0][1]}).`);
  }
  if (trimmed.length < 120) {
    errors.push(`At t=${t.toFixed(2)}s: SVG output is suspiciously short (${trimmed.length} chars).`);
  }
  return errors;
}

async function main() {
  const { code, ctx, sharedBaseCode } = JSON.parse(readStdin());
  const errors = [];

  if (/\bMath\.random\s*\(/.test(code)) {
    errors.push('Code uses Math.random(); animations must be deterministic functions of t.');
  }
  if (/\b(?:window|document|fetch|require)\b/.test(code)) {
    errors.push('Code references browser/Node globals (window/document/fetch/require); must be pure offline JS.');
  }

  const worker = shotClient(code, sharedBaseCode, ctx);
  try {
    const lens = makeEyeLens(ctx.assets, ctx.duration);
    const dur = Math.max(Number(ctx.duration) || 4, 0.5);
    const sampleTimes = Array.from({ length: 12 }, (_, i) => (i === 11 ? Math.max(0, dur - 0.04) : (dur * i) / 11));
    for (const t of sampleTimes) {
      try {
        const svg = await worker.render(t);
        if (lens && ['zoom', 'pixels'].includes(ctx.eyeView)
            && !svg.includes(`data-eye="${ctx.eyeView}"`)) {
          throw new Error(`Include ctx.renderEyeLens(t, '${ctx.eyeView}', ctx.width/2, ctx.height*.44, Math.min(ctx.width,ctx.height)*.35) every frame`);
        }
        if (lens && Math.abs(t/dur-.5) < .06 && !svg.includes(ctx.assets.subject.data_uri)) {
          throw new Error('Missing photo. Embed ctx.assets.subject.data_uri directly in image href; #subject is undefined.');
        }
        checkBoundActor(ctx.assets, svg);
        const svgErrs = validateSvgString(svg, t);
        errors.push(...svgErrs);
        if (errors.length >= 6) {
          break;
        }
      } catch (err) {
        errors.push(`Runtime error at t=${t.toFixed(2)}s: ${err.message}`);
        break;
      }
    }
  } finally {
    worker.close();
  }

  process.stdout.write(JSON.stringify({ ok: errors.length === 0, errors }));
}

await main();
