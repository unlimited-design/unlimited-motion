import { quadruped, heavyLegs } from './stride.mjs';
import { walkSubject, locomotion, boundActor } from './walk.mjs';
import fs from 'node:fs';
import path from 'node:path';

/**
 * Shared runtime helpers mounted onto ctx:
 * 1) ctx.renderSubjectSvg(cx, cy, targetSize, opts) for Unlimited-SVG vector assets
 * 2) ctx.speechActivity(t) for word-timestamp-driven lip-sync mouth openness
 * 3) ctx.renderAnimatedSubject(t, x, y, width, height, opts) for living RGBA illustrations/portraits
 *    - When pre-rendered DWPose-133 + deform.py articulated frames are available (actorFrames),
 *      streams per-frame transparent PNGs with full arm gestures, head nods, lip-sync, and blink.
 *    - Otherwise falls back to lightweight SVG lip-sync + blink overlay for fast L1/L2 audits.
 */
export function makeRenderSubjectSvg(assets) {
  const s = assets && assets.subject_svg;
  if (!s || !s.inner) {
    return undefined;
  }
  const vbX = Number(s.vbX || 0);
  const vbY = Number(s.vbY || 0);
  const vbW = Math.max(Number(s.vbW || 1024), 1);
  const vbH = Math.max(Number(s.vbH || 1024), 1);
  const maxSide = Math.max(vbW, vbH);
  const halfX = vbX + vbW / 2;
  const halfY = vbY + vbH / 2;

  const faceRig = s.face_rig || null;

  function renderSvgFaceOverlay(opts) {
    if (!faceRig) {
      return '';
    }
    const hasLook = opts.lookX !== undefined || opts.lookY !== undefined;
    const hasMood = typeof opts.mood === 'string' && opts.mood !== '' && opts.mood !== 'smile';
    const openness = Math.max(0, Math.min(1, Number(opts.openness ?? 0)));
    const blink = Math.max(0, Math.min(1, Number(opts.blink ?? 0)));
    if (!hasLook && !hasMood && openness <= 0.04 && blink <= 0.04) {
      return '';
    }
    const lookX = Math.max(-1, Math.min(1, Number(opts.lookX ?? 0)));
    const lookY = Math.max(-1, Math.min(1, Number(opts.lookY ?? 0)));
    const mood = String(opts.mood || 'smile');
    const skin = faceRig.skin_color || '#fbd4bd';
    const ink = '#2d1e1b';
    const parts = [];

    // Eyes: cover static eye area cleanly with skin patch, then draw expressive eyes & gaze
    if ((hasLook || hasMood || blink > 0.04) && faceRig.left_eye && faceRig.right_eye) {
      const droop = mood === 'pensive' ? 0.55 : 0;
      const lidClose = Math.max(blink, droop);
      for (const eye of [faceRig.left_eye, faceRig.right_eye]) {
        const ex = vbX + Number(eye.x) * vbW;
        const ey = vbY + Number(eye.y) * vbH;
        const erx = Math.max(Number(eye.rx) * vbW, vbW * 0.042);
        const ery = Math.max(Number(eye.ry) * vbH * 1.45, vbH * 0.026);
        // Skin patch cleanly hides the static underlying SVG eye
        parts.push(`<ellipse cx="${ex.toFixed(1)}" cy="${ey.toFixed(1)}" rx="${(erx * 1.32).toFixed(1)}" ry="${(ery * 1.38).toFixed(1)}" fill="${skin}"/>`);
        if (lidClose >= 0.82) {
          // Closed / softly lowered eye arc
          const arcY = ey + ery * 0.15;
          parts.push(`<path d="M ${(ex - erx * 0.85).toFixed(1)} ${arcY.toFixed(1)} Q ${ex.toFixed(1)} ${(arcY + ery * 0.55).toFixed(1)} ${(ex + erx * 0.85).toFixed(1)} ${arcY.toFixed(1)}" fill="none" stroke="${ink}" stroke-width="${Math.max(4, erx * 0.14).toFixed(1)}" stroke-linecap="round"/>`);
        } else {
          // Sclera + shifted iris/pupil + catchlight
          const openRatio = Math.max(0.28, 1 - lidClose * 0.72);
          const curRy = ery * openRatio;
          const pupilR = Math.min(erx * 0.62, ery * 0.92);
          const px = ex + lookX * erx * 0.42;
          const py = ey + lookY * ery * 0.48 + lidClose * ery * 0.18;
          parts.push(`<ellipse cx="${ex.toFixed(1)}" cy="${ey.toFixed(1)}" rx="${(erx * 0.95).toFixed(1)}" ry="${curRy.toFixed(1)}" fill="#ffffff" stroke="${ink}" stroke-width="${Math.max(3, erx * 0.08).toFixed(1)}"/>`);
          parts.push(`<ellipse cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" rx="${pupilR.toFixed(1)}" ry="${Math.min(pupilR, curRy * 0.96).toFixed(1)}" fill="${ink}"/>`);
          parts.push(`<circle cx="${(px + pupilR * 0.32).toFixed(1)}" cy="${(py - Math.min(pupilR, curRy) * 0.34).toFixed(1)}" r="${Math.max(3, pupilR * 0.28).toFixed(1)}" fill="#ffffff"/>`);
          // Upper eyelid contour (lowered for pensive, lifted for awe/curious)
          const lidY = ey - curRy * 0.92;
          parts.push(`<path d="M ${(ex - erx * 1.02).toFixed(1)} ${(ey - curRy * 0.15).toFixed(1)} Q ${ex.toFixed(1)} ${(lidY - ery * 0.25).toFixed(1)} ${(ex + erx * 1.02).toFixed(1)} ${(ey - curRy * 0.15).toFixed(1)}" fill="none" stroke="${ink}" stroke-width="${Math.max(4.5, erx * 0.15).toFixed(1)}" stroke-linecap="round"/>`);
        }
        // Expressive eyebrow cue for awe / curious / pensive
        if (mood === 'awe' || mood === 'curious' || mood === 'pensive') {
          const isLeft = eye === faceRig.left_eye;
          const browBaseY = ey - ery * (mood === 'pensive' ? 1.55 : 2.05);
          if (mood === 'pensive') {
            const innerLift = -ery * 0.32;
            const outerLift = ery * 0.24;
            const x1 = ex - erx * 0.85;
            const x2 = ex + erx * 0.85;
            const y1 = browBaseY + (isLeft ? outerLift : innerLift);
            const y2 = browBaseY + (isLeft ? innerLift : outerLift);
            parts.push(`<path d="M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${ex.toFixed(1)} ${(browBaseY - ery * 0.15).toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}" fill="none" stroke="${ink}" stroke-width="${Math.max(4, erx * 0.12).toFixed(1)}" stroke-linecap="round" opacity="0.88"/>`);
          } else {
            // Open, gentle arched brow for awe / curious (never sad/worried slanted brows)
            const x1 = ex - erx * 0.82;
            const x2 = ex + erx * 0.82;
            const arch = mood === 'awe' ? ery * 0.65 : ery * 0.45;
            parts.push(`<path d="M ${x1.toFixed(1)} ${browBaseY.toFixed(1)} Q ${ex.toFixed(1)} ${(browBaseY - arch).toFixed(1)} ${x2.toFixed(1)} ${browBaseY.toFixed(1)}" fill="none" stroke="${ink}" stroke-width="${Math.max(4, erx * 0.12).toFixed(1)}" stroke-linecap="round" opacity="0.88"/>`);
          }
        }
      }
    }

    // Mouth: cover static smile cleanly and render lip-sync or mood-matched expression
    if ((openness > 0.04 || hasMood) && faceRig.mouth) {
      const m = faceRig.mouth;
      const mx = vbX + Number(m.x) * vbW;
      const my = vbY + Number(m.y) * vbH;
      const mrx = Math.max(Number(m.rx) * vbW, vbW * 0.045);
      const mry = Math.max(Number(m.ry) * vbH * 2.2, vbH * 0.016);
      parts.push(`<ellipse cx="${mx.toFixed(1)}" cy="${my.toFixed(1)}" rx="${(mrx * 1.48).toFixed(1)}" ry="${(mry * 1.85).toFixed(1)}" fill="${skin}"/>`);
      if (openness > 0.06) {
        const orx = mrx * (0.48 + 0.34 * openness);
        const ory = mry * (0.45 + 1.15 * openness);
        parts.push(`<ellipse cx="${mx.toFixed(1)}" cy="${(my + ory * 0.1).toFixed(1)}" rx="${orx.toFixed(1)}" ry="${ory.toFixed(1)}" fill="#8b3b3b" stroke="${ink}" stroke-width="${Math.max(3, mrx * 0.07).toFixed(1)}"/>`);
        if (openness > 0.35) {
          parts.push(`<ellipse cx="${mx.toFixed(1)}" cy="${(my + ory * 0.45).toFixed(1)}" rx="${(orx * 0.58).toFixed(1)}" ry="${(ory * 0.36).toFixed(1)}" fill="#e38282"/>`);
        }
      } else if (mood === 'pensive') {
        // Gentle wistful/thoughtful mouth (no frozen grin)
        parts.push(`<path d="M ${(mx - mrx * 0.55).toFixed(1)} ${(my + mry * 0.12).toFixed(1)} Q ${mx.toFixed(1)} ${(my - mry * 0.22).toFixed(1)} ${(mx + mrx * 0.55).toFixed(1)} ${(my + mry * 0.12).toFixed(1)}" fill="none" stroke="${ink}" stroke-width="${Math.max(4, mrx * 0.1).toFixed(1)}" stroke-linecap="round"/>`);
      } else if (mood === 'curious') {
        parts.push(`<ellipse cx="${mx.toFixed(1)}" cy="${my.toFixed(1)}" rx="${(mrx * 0.32).toFixed(1)}" ry="${(mry * 0.55).toFixed(1)}" fill="#9d4c4c" stroke="${ink}" stroke-width="${Math.max(3, mrx * 0.08).toFixed(1)}"/>`);
      } else if (mood === 'awe') {
        parts.push(`<ellipse cx="${mx.toFixed(1)}" cy="${my.toFixed(1)}" rx="${(mrx * 0.38).toFixed(1)}" ry="${(mry * 0.48).toFixed(1)}" fill="#b65b5b" stroke="${ink}" stroke-width="${Math.max(3, mrx * 0.08).toFixed(1)}"/>`);
      }
    }
    return parts.join('');
  }

  return function renderSubjectSvg(cx, cy, targetSize = 320, opts = {}) {
    const baseScale = Number(targetSize) / maxSide;
    const sx = Number(opts.scaleX ?? 1) * baseScale;
    const sy = Number(opts.scaleY ?? 1) * baseScale;
    const rot = Number(opts.rotateDeg ?? 0);
    const skewX = Number(opts.skewXDeg ?? 0);
    const groundFeet = Boolean(opts.groundFeet) || Math.abs(skewX) > 1e-4;
    const op = opts.opacity === undefined ? 1 : Number(opts.opacity);
    const px = Number(opts.pivotOffsetX ?? 0);
    const py = Number(opts.pivotOffsetY ?? 0);
    const tx = Number(cx);
    const ty = Number(cy);
    const clip = opts.clipPath ? ` clip-path="${opts.clipPath}"` : '';
    const filter = opts.filter ? ` filter="${opts.filter}"` : '';
    const faceOverlay = renderSvgFaceOverlay(opts);
    if (groundFeet) {
      // Anchor scale and horizontal shear at the bottom edge (feet) so both feet
      // stay flat on the floor line with zero tilting or lift-off.
      // Guardrail: keep feet + shadow cleanly inside the 720px canvas above the progress bar.
      const footY = (vbH / 2) * baseScale;
      const footScreenY = Math.min(ty + footY, 615);
      const parts = [
        `translate(${tx.toFixed(2)},${footScreenY.toFixed(2)})`,
      ];
      if (Math.abs(skewX) > 1e-4) {
        parts.push(`skewX(${skewX.toFixed(2)})`);
      }
      if (Math.abs(rot) > 1e-4) {
        parts.push(`rotate(${rot.toFixed(2)},${px.toFixed(2)},${py.toFixed(2)})`);
      }
      parts.push(`scale(${sx.toFixed(4)},${sy.toFixed(4)})`);
      parts.push(`translate(${(-halfX).toFixed(2)},${(-(vbY + vbH)).toFixed(2)})`);
      const drawShadow = opts.shadow !== false && op > 0.05;
      const shadowRx = Math.max(24, (vbW * baseScale) * 0.22);
      const shadowRy = Math.max(7, shadowRx * 0.15);
      const shadowSvg = drawShadow
        ? `<ellipse cx="${tx.toFixed(2)}" cy="${(footScreenY - shadowRy * 0.2).toFixed(2)}" rx="${shadowRx.toFixed(2)}" ry="${shadowRy.toFixed(2)}" fill="#08121f" opacity="${(0.38 * op).toFixed(3)}"/>`
        : '';
      return `${shadowSvg}<g transform="${parts.join(' ')}" opacity="${op.toFixed(3)}"${clip}${filter}>${s.inner}${faceOverlay}</g>`;
    }
    return `<g transform="translate(${tx.toFixed(2)},${ty.toFixed(2)}) rotate(${rot.toFixed(2)},${px.toFixed(2)},${py.toFixed(2)}) scale(${sx.toFixed(4)},${sy.toFixed(4)}) translate(${(-halfX).toFixed(2)},${(-halfY).toFixed(2)})" opacity="${op.toFixed(3)}"${clip}${filter}>${s.inner}${faceOverlay}</g>`;
  };
}

export function makeSpeechActivity(words) {
  const list = Array.isArray(words) ? words : [];
  return function speechActivity(t) {
    const sec = Number(t) || 0;
    for (const w of list) {
      if (sec >= w.start && sec <= w.end) {
        const dur = Math.max(w.end - w.start, 0.04);
        const u = Math.max(0, Math.min(1, (sec - w.start) / dur));
        const charCount = Math.max(1, String(w.word || '').replace(/[^\w\u4e00-\u9fff]/g, '').length);
        // Smooth syllable envelope: 0 at word edges, pulsing once per character
        const env = Math.sin(Math.PI * u);
        const pulse = 0.45 + 0.55 * Math.abs(Math.sin(Math.PI * u * charCount));
        const openness = Math.max(0, Math.min(1, env * pulse));
        return { speaking: true, openness: Number(openness.toFixed(3)), word: w.word || '' };
      }
    }
    return { speaking: false, openness: 0, word: '' };
  };
}

export function makeRenderAnimatedSubject(assets, speechDrive = null, fps = 24, actorFrames = null) {
  const subj = assets && assets.subject;
  if (!subj || !subj.data_uri) {
    return undefined;
  }
  const rig = subj.face_rig || null;
  const drive = Array.isArray(speechDrive) ? speechDrive : [];
  const rate = Math.max(1, Number(fps) || 24);
  let lastFrameIdx = -1;
  let lastFrameUri = '';

  return function renderAnimatedSubject(t, x, y, width, height, opts = {}) {
    const time = Math.max(0, Number(t) || 0);
    const rx = Number(x) || 0;
    const ry = Number(y) || 0;
    const w = Math.max(10, Number(width) || 240);
    const h = Math.max(10, Number(height) || (w / Math.max(Number(subj.aspect) || 0.6, 0.2)));
    const op = opts.opacity === undefined ? 1 : Number(opts.opacity);
    if (subj.auto_stride) {
      return boundActor(subj, time, rx, ry, w, h, opts);
    }
    if (opts.locomotion) {
      return locomotion(subj, time, rx, ry, h, opts.locomotion);
    }
    if (opts.heavyLegs) {
      return heavyLegs(opts.heavyLegs);
    }
    if (opts.quadruped) {
      return quadruped(subj, time, opts.quadruped);
    }
    if (opts.walk) {
      return walkSubject(subj, time, rx, ry, w, h, opts.walk);
    }

    // Preferred path: pre-rendered DWPose-133 + MaskAwareSkinner articulated RGBA frames
    if (actorFrames && actorFrames.dir && Number(actorFrames.n_frames) > 0) {
      const afRate = Math.max(1, Number(actorFrames.fps) || rate);
      const nFrames = Math.max(1, Number(actorFrames.n_frames));
      const idx = Math.min(nFrames - 1, Math.max(0, Math.round(time * afRate)));
      if (idx !== lastFrameIdx) {
        const fname = `f_${String(idx).padStart(4, '0')}.png`;
        const fpath = path.join(actorFrames.dir, fname);
        if (fs.existsSync(fpath)) {
          lastFrameUri = `data:image/png;base64,${fs.readFileSync(fpath).toString('base64')}`;
          lastFrameIdx = idx;
        }
      }
      if (lastFrameUri) {
        const subjAspect = Math.max(Number(subj.aspect) || 0.55, 0.15);
        let fitW = w;
        let fitH = w / subjAspect;
        if (fitH > h) {
          fitH = h;
          fitW = h * subjAspect;
        }
        const fitX = rx + (w - fitW) * 0.5;
        const fitY = ry + (h - fitH) * 0.5;
        const px = fitX - Number(actorFrames.pad_left_frac || 0) * fitW;
        const py = fitY - Number(actorFrames.pad_top_frac || 0) * fitH;
        const pw = Number(actorFrames.pad_w_frac || 1) * fitW;
        const ph = Number(actorFrames.pad_h_frac || 1) * fitH;
        const rot = Number(opts.rotateDeg || 0);
        const pivotX = fitX + fitW * 0.5;
        const pivotY = fitY + fitH;
        const tf = Math.abs(rot) > 0.01 ? ` transform="rotate(${rot.toFixed(2)},${pivotX.toFixed(2)},${pivotY.toFixed(2)})"` : '';
        return `<g opacity="${op.toFixed(3)}"${tf}><image href="${lastFrameUri}" x="${px.toFixed(2)}" y="${py.toFixed(2)}" width="${pw.toFixed(2)}" height="${ph.toFixed(2)}" preserveAspectRatio="none"/></g>`;
      }
    }

    // Sample audio-driven mouth openness & width
    let open = 0;
    let wide = 1;
    if (drive.length > 0) {
      const idx = Math.min(drive.length - 1, Math.max(0, Math.round(time * rate)));
      const item = drive[idx] || {};
      open = Math.max(0, Math.min(1, Number(item.o) || 0));
      wide = Math.max(0.75, Math.min(1.25, Number(item.w) || 1));
    }

    // Gentle organic breathing & emphasis head tilt anchored at bottom center
    const breathY = Math.sin(time * 2.1) * 2.6;
    const tiltDeg = Math.sin(time * 1.45) * 1.1 + open * Math.sin(time * 5.2) * 1.35 + Number(opts.rotateDeg || 0);
    const pivotX = rx + w * 0.5;
    const pivotY = ry + h;

    // Periodic natural blink (~every 3.4s, duration 0.14s)
    const blinkCycle = (time + 0.9) % 3.4;
    const isBlinking = blinkCycle > 3.24 && blinkCycle < 3.38;

    let overlay = '';
    if (rig) {
      const skin = rig.skin_color || '#f0d4c4';
      const lip = rig.lip_color || '#d88a7e';

      if (isBlinking && rig.left_eye && rig.right_eye) {
        for (const eye of [rig.left_eye, rig.right_eye]) {
          const ex = rx + eye.x * w;
          const ey = ry + eye.y * h;
          const erx = Math.max(3, eye.rx * w * 1.38);
          const ery = Math.max(2, eye.ry * h * 1.55);
          const sw = Math.max(1.4, w * 0.0085);
          overlay += `<ellipse cx="${ex.toFixed(2)}" cy="${ey.toFixed(2)}" rx="${erx.toFixed(2)}" ry="${ery.toFixed(2)}" fill="${skin}" opacity="0.96"/>`;
          overlay += `<path d="M ${(ex - erx * 0.72).toFixed(2)} ${(ey + ery * 0.08).toFixed(2)} Q ${ex.toFixed(2)} ${(ey + ery * 0.58).toFixed(2)} ${(ex + erx * 0.72).toFixed(2)} ${(ey + ery * 0.08).toFixed(2)}" fill="none" stroke="#3b2720" stroke-width="${sw.toFixed(2)}" stroke-linecap="round"/>`;
        }
      }

      if (open >= 0.08 && rig.mouth) {
        const mx = rx + rig.mouth.x * w;
        const my = ry + rig.mouth.y * h;
        const baseRx = Math.max(5.0, rig.mouth.rx * w);
        const mrx = baseRx * wide * (0.86 + 0.16 * open);
        const mry = Math.max(2.2, baseRx * (0.18 + 0.52 * open));
        const coverRx = baseRx * 1.28;
        const coverRy = Math.max(mry * 1.22, baseRx * 0.48);
        const lipW = Math.max(1.2, w * 0.007);

        // Softly mask closed smile before drawing open mouth
        overlay += `<ellipse cx="${mx.toFixed(2)}" cy="${(my + mry * 0.12).toFixed(2)}" rx="${coverRx.toFixed(2)}" ry="${coverRy.toFixed(2)}" fill="${skin}" opacity="0.94"/>`;
        // Open mouth cavity with warm lip rim
        overlay += `<ellipse cx="${mx.toFixed(2)}" cy="${(my + mry * 0.18).toFixed(2)}" rx="${mrx.toFixed(2)}" ry="${mry.toFixed(2)}" fill="#6f282c" stroke="${lip}" stroke-width="${lipW.toFixed(2)}"/>`;
        // Subtle upper teeth highlight when mouth opens moderately wide
        if (open > 0.35) {
          const tw = mrx * 0.68;
          const th = Math.min(mry * 0.34, 3.2);
          overlay += `<rect x="${(mx - tw).toFixed(2)}" y="${(my + mry * 0.18 - mry * 0.78).toFixed(2)}" width="${(tw * 2).toFixed(2)}" height="${th.toFixed(2)}" rx="${(th * 0.45).toFixed(2)}" fill="#fff8f2" opacity="0.88"/>`;
        }
        // Subtle tongue warm glow at lower cavity
        overlay += `<ellipse cx="${mx.toFixed(2)}" cy="${(my + mry * 0.52).toFixed(2)}" rx="${(mrx * 0.56).toFixed(2)}" ry="${(mry * 0.36).toFixed(2)}" fill="#cf6c6b" opacity="0.82"/>`;
      }
    }

    return `<g opacity="${op.toFixed(3)}" transform="translate(0,${breathY.toFixed(2)}) rotate(${tiltDeg.toFixed(2)},${pivotX.toFixed(2)},${pivotY.toFixed(2)})"><image href="${subj.data_uri}" x="${rx.toFixed(2)}" y="${ry.toFixed(2)}" width="${w.toFixed(2)}" height="${h.toFixed(2)}" preserveAspectRatio="xMidYMid meet"/>${overlay}</g>`;
  };
}
