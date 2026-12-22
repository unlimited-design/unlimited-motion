import { auditTracks, readTracks, readTransfer, auditTransfer } from './track_audit.mjs';
import {shotClient, offlineStage} from './shot_client.mjs';
/**
 * L2 Layout Audit: renders key timestamps of a shot inside real headless Chromium
 * and inspects DOM getBoundingClientRect() on all visible <text> elements.
 */
import fs from 'node:fs';
import { launchBrowser } from './cdp.mjs';

function readStdin() {
  return fs.readFileSync(0, 'utf-8');
}

function buildSampleTimes(ctx, pickup) {
  const dur = Math.max(Number(ctx.duration) || 4, 0.5);
  const times = new Set([0.2, dur * 0.35, dur * 0.65, Math.max(0.1, dur - 0.35)]);
  for (const span of Object.values(ctx.anchors || {})) {
    if (span && typeof span.start === 'number') {
      times.add(Math.min(dur - 0.1, Math.max(0.05, span.start + 0.35)));
    }
  }
  if (!ctx.trackSpec && !pickup) {
    return [...times].sort((a, b) => a - b).slice(0, 6);
  }
  // Only count contacts on the renderer's global frame grid. A word anchor
  // between two frames can otherwise make a near miss look like an impact.
  if (pickup || ctx.trackSpec.contacts?.length || ctx.trackSpec.interactions?.length) {
    const fps = ctx.fps || 24;
    const start = ctx.shotStart || 0;
    const first = Math.ceil(start * fps);
    const end = (start + ctx.duration) * fps;
    const limit = ctx.lastShot === false ? Math.ceil(end) : Math.round(end);
    const count = Math.max(1, limit - first);
    const n = Math.min(count, 720);
    return Array.from({length: n}, (_, i) => {
      const f = first + Math.round(i * (count - 1) / Math.max(1, n - 1));
      return Math.max(0, f / fps - start);
    });
  }
  // No interactions: include endpoints, cues and up to 12 samples per second.
  const last = dur - 1 / (ctx.fps || 24);
  const count = Math.min(180, Math.ceil(dur * 12));
  for (let i = 0; i <= count; i++) {
    times.add(i * last / count);
  }
  for (const span of Object.values(ctx.anchors || {})) {
    if (span) {
      times.add(span.start);
      times.add(span.end);
    }
  }
  return [...times].filter(t => Number.isFinite(t) && t >= 0 && t <= last).sort((a, b) => a - b);
}

const AUDIT_HTML = `<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body { margin: 0; padding: 0; width: 1280px; height: 720px; overflow: hidden; background: #000; }
  #stage { width: 1280px; height: 720px; position: relative; }
  #stage > svg { display: block; width: 1280px; height: 720px; }
</style>
</head>
<body><div id="stage"></div></body>
</html>`;

async function main() {
  const { code, ctx, sharedBaseCode } = JSON.parse(readStdin());
  const worker = shotClient(code, sharedBaseCode, ctx);
  const safe = ctx.safeArea || { top: 74, bottom: 584, left: 45, right: 1235 };
  const rig = ctx.assets?.subject?.auto_stride;
  const pickup = rig?.requiresGrip || (rig?.kind === 'layered_human' && /\binteraction\b/.test(code));
  const sampleTimes = buildSampleTimes(ctx, pickup);

  const browser = await launchBrowser({ width: 1280, height: 720 });
  const errors = [];
  const warnings = [];
  const samples = [];
  const trackFrames = [];
  const transfers = [];

  try {
    await offlineStage(browser, AUDIT_HTML);

    for (const t of sampleTimes) {
      const svg = await worker.render(t);
      const report = await browser.evalJson(`(() => {
        const stage = document.getElementById('stage');
        stage.innerHTML = ${JSON.stringify(svg)};
        const svgEl = stage.querySelector('svg');
        if (!svgEl) return { missingSvg: true };

        const graphicCount = svgEl.querySelectorAll('path,rect,circle,ellipse,polygon,polyline,line,image').length;
        const texts = [];
        for (const el of svgEl.querySelectorAll('text')) {
          const content = (el.textContent || '').trim();
          if (!content) continue;
          const style = getComputedStyle(el);
          const ownOpacity = parseFloat(style.opacity || '1');
          let effOpacity = ownOpacity;
          let cur = el.parentElement;
          while (cur && cur !== stage) {
            const pOp = parseFloat(getComputedStyle(cur).opacity || '1');
            effOpacity *= isNaN(pOp) ? 1 : pOp;
            cur = cur.parentElement;
          }
          if (style.display === 'none' || style.visibility === 'hidden' || effOpacity <= 0.08) continue;
          const r = el.getBoundingClientRect();
          if (r.width < 1 || r.height < 1) continue;
          texts.push({
            text: content.slice(0, 30),
            x: Math.round(r.left),
            y: Math.round(r.top),
            w: Math.round(r.width),
            h: Math.round(r.height),
            right: Math.round(r.right),
            bottom: Math.round(r.bottom),
            opacity: Number(effOpacity.toFixed(2)),
          });
        }
        const items = ${ctx.trackSpec ? '(' + readTracks.toString() + ')(svgEl)' : '[]'};
        const transfer = svgEl.querySelector('[data-transfer]') ? (${readTransfer.toString()})(svgEl) : null;
        return { missingSvg: false, graphicCount, texts, items, transfer };
      })()`);

      if (report.missingSvg) {
        errors.push(`At t=${t.toFixed(2)}s: SVG failed to mount in Chromium DOM (possible malformed XML).`);
        continue;
      }
      transfers.push({t, transfer: report.transfer});
      if (ctx.trackSpec) {
        trackFrames.push({t, items: report.items});
      }
      if (report.graphicCount < 2) {
        warnings.push(`At t=${t.toFixed(2)}s: very few graphic primitives (${report.graphicCount}).`);
      }

      // Scrolling scenery may contain labels well beyond the viewport.
      // Keep partially visible glyphs in both clipping and overlap checks.
      const boxes = report.texts.filter(b => b.right > 0 && b.bottom > 0 && b.x < 1280 && b.y < 720);
      const outside = report.texts.length - boxes.length;
      if (outside) {
        warnings.push(`At t=${t.toFixed(2)}s: ${outside} fully offscreen text(s).`);
      }
      let frameOverlaps = 0;

      for (const b of boxes) {
        if (b.x < 4 || b.right > 1276 || b.y < 4 || b.bottom > 716) {
          errors.push(
            `At t=${t.toFixed(2)}s: text "${b.text}" is clipped/out-of-bounds [${b.x},${b.y},${b.right},${b.bottom}].`
          );
        } else if (b.bottom > safe.bottom + 14) {
          errors.push(
            `At t=${t.toFixed(2)}s: text "${b.text}" intrudes into bottom subtitle zone (bottom=${b.bottom} > ${safe.bottom + 14}).`
          );
        } else if (b.y < safe.top - 16) {
          warnings.push(
            `At t=${t.toFixed(2)}s: text "${b.text}" is close to top header bar (y=${b.y}).`
          );
        }
      }

      for (let i = 0; i < boxes.length; i++) {
        for (let j = i + 1; j < boxes.length; j++) {
          const a = boxes[i];
          const b = boxes[j];
          const ox = Math.min(a.right, b.right) - Math.max(a.x, b.x);
          const oy = Math.min(a.bottom, b.bottom) - Math.max(a.y, b.y);
          if (ox > 4 && oy > 4) {
            const inter = ox * oy;
            const minArea = Math.min(a.w * a.h, b.w * b.h);
            if (minArea > 0 && inter / minArea > 0.16) {
              frameOverlaps++;
              errors.push(
                `At t=${t.toFixed(2)}s: overlapping texts "${a.text}" [${a.x},${a.y},${a.right},${a.bottom}] and "${b.text}" [${b.x},${b.y},${b.right},${b.bottom}].`
              );
            }
          }
        }
      }

      samples.push({ t: Number(t.toFixed(2)), textCount: boxes.length, outside, graphicCount: report.graphicCount, overlaps: frameOverlaps });
    }
  } finally {
    worker.close();
    await browser.close();
  }

  const audit = ctx.trackSpec ? auditTracks(ctx.trackSpec, trackFrames) : null;
  const grip = ctx.assets?.subject?.auto_stride?.requiresGrip || transfers.some(f => f.transfer)
    ? auditTransfer(transfers) : null;
  if (grip) {
    errors.unshift(...grip.errors);
  }
  if (audit) {
    errors.unshift(...audit.errors);
  }
  const uniqueErrors = [...new Set(errors)].slice(0, 12);
  const uniqueWarnings = [...new Set(warnings)].slice(0, 8);
  process.stdout.write(JSON.stringify({ ok: uniqueErrors.length === 0, errors: uniqueErrors, warnings: uniqueWarnings, samples, tracks: audit?.tracks, transfer: grip?.stats }));
}

main().catch((err) => {
  process.stderr.write(String(err.stack || err));
  process.exit(1);
});
