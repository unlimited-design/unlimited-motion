import {shotClient, offlineStage} from './shot_client.mjs';
/**
 * Stage 4 Dual-Layer Hybrid Renderer (HTML/CSS Chrome + GPT-6.3 SVG Stage + SharedBase) at 24/30 fps.
 * Captures frames via headless Chromium CDP and pipes directly to FFmpeg with master WAV audio.
 */
import { checkBoundActor } from './walk.mjs';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import { launchBrowser } from './cdp.mjs';

function readStdin() {
  return fs.readFileSync(0, 'utf-8');
}

function buildStageHtml(theme, genre) {
  const font = theme?.font || "'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', sans-serif";
  const bg = theme?.bg || '#0b1220';
  const primary = theme?.primary || '#38bdf8';
  const isStory = genre === 'storybook';

  const badgeBg = isStory ? 'rgba(44, 34, 24, 0.52)' : 'rgba(15, 23, 42, 0.72)';
  const badgeBorder = isStory ? 'rgba(255, 244, 228, 0.28)' : 'rgba(148, 163, 184, 0.25)';
  const subBg = isStory ? 'rgba(38, 28, 20, 0.78)' : 'rgba(8, 13, 24, 0.84)';
  const subBorder = isStory ? 'rgba(255, 243, 224, 0.24)' : 'rgba(255, 255, 255, 0.16)';
  const subRadius = isStory ? '18px' : '14px';
  const subColor = isStory ? '#fffaf0' : '#ffffff';

  return `<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    width: 1280px; height: 720px;
    overflow: hidden;
    background: ${bg};
    font-family: ${font};
    -webkit-font-smoothing: antialiased;
  }
  #root {
    position: relative;
    width: 1280px; height: 720px;
    overflow: hidden;
  }
  #stage {
    position: absolute;
    inset: 0;
    width: 1280px; height: 720px;
  }
  #stage > svg {
    display: block;
    width: 1280px; height: 720px;
  }
  #topbar {
    position: absolute;
    top: 16px; left: 32px; right: 32px;
    height: 40px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    pointer-events: none;
    z-index: 10;
  }
  #shot-badge {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    padding: 6px 15px;
    border-radius: 999px;
    background: ${badgeBg};
    border: 1px solid ${badgeBorder};
    color: ${subColor};
    font-size: 16px;
    font-weight: 600;
    letter-spacing: 0.3px;
    backdrop-filter: blur(8px);
  }
  #shot-index {
    color: ${primary};
    font-variant-numeric: tabular-nums;
    font-weight: 700;
  }
  #film-title {
    padding: 6px 14px;
    border-radius: 999px;
    background: ${badgeBg};
    border: 1px solid ${badgeBorder};
    color: ${subColor};
    opacity: 0.9;
    font-size: 15px;
    font-weight: 500;
  }
  #subtitle-wrap {
    position: absolute;
    left: 60px; right: 60px; bottom: 26px;
    min-height: 76px;
    display: flex;
    align-items: center;
    justify-content: center;
    pointer-events: none;
    z-index: 20;
  }
  #subtitle {
    max-width: 1080px;
    padding: 12px 28px;
    border-radius: ${subRadius};
    background: ${subBg};
    border: 1px solid ${subBorder};
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.36);
    color: ${subColor};
    font-size: 27px;
    font-weight: 600;
    line-height: 1.38;
    text-align: center;
    letter-spacing: 0.4px;
    opacity: 0;
  }
  #progress-track {
    position: absolute;
    left: 0; right: 0; bottom: 0;
    height: 4px;
    background: rgba(255, 255, 255, 0.10);
    z-index: 30;
  }
  #progress-bar {
    height: 100%;
    width: 0%;
    background: ${primary};
  }
  #fade-veil {
    position: absolute;
    inset: 0;
    background: ${bg};
    opacity: 0;
    pointer-events: none;
    z-index: 15;
  }
</style>
</head>
<body>
  <div id="root">
    <div id="stage"></div>
    <div id="fade-veil"></div>
    <div id="topbar">
      <div id="shot-badge"><span id="shot-index">01</span><span id="shot-title"></span></div>
      <div id="film-title"></div>
    </div>
    <div id="subtitle-wrap"><div id="subtitle"></div></div>
    <div id="progress-track"><div id="progress-bar"></div></div>
  </div>
</body>
</html>`;
}

function findActiveSubtitle(cues, localT) {
  for (const cue of cues || []) {
    if (localT >= cue.start - 0.04 && localT <= cue.end + 0.08) {
      return cue.text;
    }
  }
  return '';
}

async function main() {
  const { timelinePath, emitProgress } = JSON.parse(readStdin());
  const timeline = JSON.parse(fs.readFileSync(timelinePath, 'utf-8'));

  const width = timeline.width || 1280;
  const height = timeline.height || 720;
  const fps = timeline.fps || 24;
  const totalDuration = timeline.total_duration;
  const totalFrames = Math.max(1, Math.round(totalDuration * fps));
  const sharedBaseCode = timeline.shared_base_path
    ? fs.readFileSync(timeline.shared_base_path, 'utf-8')
    : null;

  const compiledShots = timeline.shots.map((shot, idx) => {
    const code = fs.readFileSync(shot.code_path, 'utf-8');
    const ctx = {
      duration: shot.duration,
      width,
      height,
      safeArea: timeline.safeArea,
      theme: timeline.theme,
      anchors: shot.anchors,
      words: shot.words || [],
      assets: shot.use_input_image ? (timeline.assets || {}) : {},
      speechDrive: shot.speech_drive, fps,
    };
    const worker = shotClient(code, sharedBaseCode, ctx, shot.actor_frames);
    // The previous lens owns the exit. Skip a second generated eye intro
    // on comparison shots and ease back onto the narration clock.
    const repeatsLens = timeline.shots[idx-1]?.eye_view === 'pixels'
      && !shot.eye_view && /eye_focus|renderEyeLens/.test(code);
    return { shot, idx, worker, ctx, repeatsLens };
  });

  const ffArgs = [
    '-y',
    '-loglevel', 'error',
    '-f', 'image2pipe',
    '-vcodec', 'png',
    '-framerate', String(fps),
    '-i', 'pipe:0',
    '-i', timeline.master_wav,
    '-c:v', 'libx264',
    '-preset', 'medium',
    '-crf', '18',
    '-pix_fmt', 'yuv420p',
    '-c:a', 'aac',
    '-b:a', '192k',
    '-shortest',
    '-movflags', '+faststart',
    timeline.out_mp4,
  ];

  const ffmpeg = spawn('ffmpeg', ffArgs, { stdio: ['pipe', 'ignore', 'pipe'] });
  let ffErr = '';
  ffmpeg.stderr.on('data', (d) => {
    ffErr += d.toString();
  });

  const workers = Math.min(totalFrames, Number(process.env.OM_FRAME_WORKERS) === 1 ? 1 : 2);
  // Send the lossless photo once per browser. Reconstruct exactly the same SVG
  // inside the page without passing megabytes of base64 over CDP every frame.
  const photo = timeline.assets?.subject?.data_uri;
  const reusePhoto = typeof photo === 'string' && photo.length > 8192;
  const browsers = [];
  const t0 = Date.now();
  const exit = new Promise(resolve => ffmpeg.once('close', resolve));
  let pipeError;
  ffmpeg.stdin.on('error', err => {
    pipeError = err;
  });
  try {
    for (let i = 0; i < workers; i++) {
      const browser = await launchBrowser({width, height});
      browsers.push(browser);
      await offlineStage(browser, buildStageHtml(timeline.theme, timeline.genre));
      if (reusePhoto) {
        await browser.evalJson(`(() => { window.__studioPhoto = ${JSON.stringify(photo)}; })()`);
      }
      await browser.evalJson(`document.getElementById('film-title').textContent = ${JSON.stringify(timeline.title || '')}`);
    }

    const progressStep = Math.max(1, Math.min(12, Math.floor(totalFrames / 40) || 1));
    // Run scene logic in order. Each browser owns only one outstanding frame.
    const capture = async (f, browser) => {
      const globalT = f / fps;
      let active = compiledShots[compiledShots.length - 1];
      for (const item of compiledShots) {
        if (globalT < item.shot.start_s + item.shot.duration) {
          active = item;
          break;
        }
      }
      const localT = Math.max(0, Math.min(active.shot.duration, globalT - active.shot.start_s));
      const lead = active.repeatsLens ? Math.min(.5, active.shot.duration/4) : 0;
      const sceneT = localT + lead * Math.max(0, 1-localT/Math.max(4*lead, .001))**2;
      const svg = await active.worker.render(sceneT);
        checkBoundActor(active.ctx.assets, svg);
      const subText = findActiveSubtitle(active.shot.cues, localT);

      const fadeDur = timeline.continuous_camera === true ? 0 : 0.16;
      let veilOpacity = 0;
      const joinsEye = i => timeline.shots[i]?.eye_view === 'zoom' && timeline.shots[i+1]?.eye_view === 'pixels';
      if (active.idx > 0 && !joinsEye(active.idx-1) && localT < fadeDur) {
        veilOpacity = 1 - localT / fadeDur;
      } else if (active.idx < compiledShots.length - 1 && !joinsEye(active.idx) && active.shot.duration - localT < fadeDur) {
        veilOpacity = 1 - (active.shot.duration - localT) / fadeDur;
      }

      const progressPct = ((f + 1) / totalFrames) * 100;
      const idxLabel = `${String(active.idx + 1).padStart(2, '0')}/${String(compiledShots.length).padStart(2, '0')}`;

      const markup = reusePhoto
        ? `${JSON.stringify(svg.split(photo))}.join(window.__studioPhoto)`
        : JSON.stringify(svg);
      await browser.evalJson(`(() => {
        document.getElementById('stage').innerHTML = ${markup};
        document.getElementById('shot-index').textContent = ${JSON.stringify(idxLabel)};
        document.getElementById('shot-title').textContent = ${JSON.stringify(active.shot.title || '')};
        document.getElementById('fade-veil').style.opacity = ${JSON.stringify(veilOpacity.toFixed(3))};
        document.getElementById('progress-bar').style.width = ${JSON.stringify(progressPct.toFixed(2) + '%')};
        const subEl = document.getElementById('subtitle');
        const txt = ${JSON.stringify(subText)};
        if (txt) {
          subEl.textContent = txt;
          subEl.style.opacity = '1';
        } else {
          subEl.style.opacity = '0';
        }
      })()`);

      return {pngBuf: await browser.screenshotPng(true), active};
    };
    const pending = [];
    function dispatch(f) {
      pending.push(capture(f, browsers[f % workers]).catch(error => ({error})));
    }
    for (let f = 0; f < workers; f++) {
      dispatch(f);
    }
    for (let f = 0; f < totalFrames; f++) {
      const {pngBuf, active, error} = await pending.shift();
      if (error) {
        throw error;
      }
      if (pipeError) {
        throw pipeError;
      }
      if (f + workers < totalFrames) {
        dispatch(f + workers);
      }
      if (!ffmpeg.stdin.write(pngBuf)) {
        await new Promise((resolve, reject) => {
          const clean = () => {
            ffmpeg.stdin.off('error', fail);
            ffmpeg.stdin.off('drain', done);
          };
          const fail = err => {
            clean();
            reject(err);
          };
          const done = () => {
            clean();
            resolve();
          };
          ffmpeg.stdin.once('error', fail);
          ffmpeg.stdin.once('drain', done);
        });
      }
      if (emitProgress && (f === 0 || (f + 1) % progressStep === 0 || f === totalFrames - 1)) {
        process.stderr.write(
          `__OM_PROGRESS__:${JSON.stringify({
            frame: f + 1,
            totalFrames,
            shotIdx: active.idx + 1,
            totalShots: compiledShots.length,
          })}\n`
        );
      }
    }

    if (emitProgress) {
      process.stderr.write(
        `__OM_PROGRESS__:${JSON.stringify({
          frame: totalFrames,
          totalFrames,
          muxing: true,
        })}\n`
      );
    }
    ffmpeg.stdin.end();
    const exitCode = await exit;
    if (exitCode !== 0) {
      throw new Error(`FFmpeg failed (exit ${exitCode}): ${ffErr}`);
    }
  } finally {
    for (const item of compiledShots) item.worker.close();
    if (ffmpeg.exitCode === null) {
      ffmpeg.kill();
    }
    await Promise.all(browsers.map(browser => browser.close()));
  }

  const elapsedSec = Number(((Date.now() - t0) / 1000).toFixed(2));
  process.stdout.write(
    JSON.stringify({
      ok: true,
      totalFrames,
      fps,
      elapsedSec,
      workers,
      outMp4: timeline.out_mp4,
    }),
    // All children have been closed. Do not hold a slot for idle CDP sockets.
    () => process.exit(0)
  );
}

main().catch((err) => {
  process.stderr.write(String(err.stack || err));
  process.exit(1);
});
