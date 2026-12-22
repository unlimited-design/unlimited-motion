// Inspect the two independently transformed SVG layers, including actual strokes.
// This runs in Chromium; keep it free of dependencies on the Node module scope.
export function readTransfer(svg) {
  const prop = svg.querySelector('[data-transfer]');
  const arm = svg.querySelector('[data-palm]');
  if (!prop || !arm) {
    return null;
  }
  const grip = new DOMPoint().matrixTransform(prop.getScreenCTM());
  const hand = new DOMPoint(0, Number(arm.dataset.palm)).matrixTransform(arm.getScreenCTM());
  function painted(group, point) {
    for (const el of group.querySelectorAll('path,rect,ellipse,circle,line,polygon,polyline')) {
      if (el.closest('defs,clipPath,mask,symbol,pattern')) {
        continue;
      }
      const style = getComputedStyle(el);
      if (style.visibility !== 'visible') {
        continue;
      }
      let alpha = 1;
      for (let p = el; p && p !== svg; p = p.parentElement) {
        const css = getComputedStyle(p);
        alpha *= css.display === 'none' ? 0 : Number(css.opacity);
      }
      if (alpha < .08) {
        continue;
      }
      // Older Chromium hit-test bindings require a native SVGPoint.
      const xy = point.matrixTransform(el.getScreenCTM().inverse());
      const local = svg.createSVGPoint();
      local.x = xy.x;
      local.y = xy.y;
      if ((style.fill !== 'none' && Number(style.fillOpacity) > 0 && el.isPointInFill(local)) ||
          (style.stroke !== 'none' && Number(style.strokeOpacity) > 0 && el.isPointInStroke(local))) {
        return true;
      }
    }
    return false;
  }
  return {
    phase: prop.dataset.transfer, plan: prop.dataset.stop, hasPlace: prop.dataset.place === 'true',
    gap: Math.hypot(hand.x - grip.x, hand.y - grip.y),
    onHandle: painted(prop, grip), onPalm: painted(arm, hand),
    bottomError: prop.getBoundingClientRect().bottom - grip.y - Number(prop.dataset.bottom),
    clearance: Number(prop.dataset.clearance),
  };
}

export function auditTransfer(frames) {
  const errors = new Set();
  const stats = {samples: frames.length, phases: {}, contactFrames: 0, maxGapPx: 0};
  const plan = frames[0]?.transfer?.plan;
  let last = -1;
  for (const {t, transfer: q} of frames) {
    if (!q || q.plan !== plan) {
      errors.add('Missing or changing interaction. Keep one constant plan throughout the shot.');
      continue;
    }
    const phase = ['rest', 'grasp', 'held', 'release', 'placed'].indexOf(q.phase);
    if (phase < 0 || phase < last) {
      errors.add('Invalid pickup/placement sequence.');
    }
    last = phase;
    const interval = stats.phases[q.phase] ??= {first: t, frames: 0};
    interval.frames++;
    if (!q.onHandle) {
      errors.add('Draw the prop grip through its local origin (0,0).');
    }
    if (q.phase !== 'held' && Math.abs(q.bottomError) > 3)
    {
      errors.add('The prop bottom must match interaction.bottom on the support surface.');
    }
    if (phase >= 1 && phase <= 3) {
      stats.contactFrames++;
      stats.maxGapPx = Math.max(stats.maxGapPx, q.gap);
      if (!q.onPalm || !Number.isFinite(q.gap) || q.gap > 1)
      {
        errors.add('Grip misses the painted palm. Align nearSleeve and nearGrip at y=forearm-10.');
      }
    }
    if (phase === 2 && q.clearance > 3) {
      stats.lifted = true;
    }
  }
  if (!stats.phases.grasp || !stats.lifted) {
    errors.add('Show a supported grasp followed by a visible lift.');
  }
  if (frames[0]?.transfer?.hasPlace && (!stats.phases.release || !stats.phases.placed))
  {
    errors.add('Finish the placement and release within the shot.');
  }
  return {errors: [...errors], stats};
}

// Runs in the same Chromium document as the layout audit. A box is a
// necessary condition for contact, never proof that two contours touch.
export function readTracks(svg) {
  const result = [];
  for (const el of svg.querySelectorAll('[data-track],[data-motion]')) {
    if (el.closest('defs,clipPath,mask,symbol,pattern')) {
      continue;
    }
    const matrix = el.getScreenCTM?.();
    if (!matrix) {
      continue;
    }
    const shapes = 'rect,circle,ellipse,line,path,polygon,polyline,image,use,text';
    let left = Infinity;
    let top = Infinity;
    let right = -Infinity;
    let bottom = -Infinity;
    for (const part of el.matches(shapes) ? [el] : el.querySelectorAll(shapes)) {
      if (part.closest('defs,clipPath,mask,symbol,pattern')) {
        continue;
      }
      let opacity = 1;
      for (let p = part; p; p = p.parentElement) {
        const css = getComputedStyle(p);
        if (css.display === 'none' || css.visibility === 'hidden') {
          opacity = 0;
        }
        opacity *= Number(css.opacity);
      }
      if (opacity < 0.08) {
        continue;
      }
      // Chromium excludes the stroke from SVG client rects. Include the
      // projected stroke radius even for horizontal or vertical paths.
      const style = getComputedStyle(part);
      const stroke = style.stroke !== 'none' && Number(style.strokeOpacity) > 0
        ? parseFloat(style.strokeWidth) / 2 : 0;
      if (!stroke && (style.fill === 'none' || Number(style.fillOpacity) === 0) &&
          !part.matches('use,image')) {
        continue;
      }
      const m = part.getScreenCTM();
      if (!m) {
        continue;
      }
      const uniform = style.vectorEffect === 'non-scaling-stroke';
      const dx = stroke * (uniform ? 1 : Math.hypot(m.a, m.c));
      const dy = stroke * (uniform ? 1 : Math.hypot(m.b, m.d));
      const r = part.getBoundingClientRect();
      if (r.width + 2 * dx <= 0 || r.height + 2 * dy <= 0) {
        continue;
      }
      left = Math.min(left, r.left - dx);
      right = Math.max(right, r.right + dx);
      top = Math.min(top, r.top - dy);
      bottom = Math.max(bottom, r.bottom + dy);
    }
    if (right <= 0 || bottom <= 0 || left >= 1280 || top >= 720) {
      continue;
    }
    result.push({
      id: el.getAttribute('data-track'),
      motion: el.getAttribute('data-motion'),
      x: (left + right) / 2,
      y: (top + bottom) / 2,
      w: right - left,
      h: bottom - top,
      angle: Math.atan2(matrix.b, matrix.a),
    });
  }
  return result;
}

// These checks use the visible horizontal support edge, not the distance
// between two full bounding boxes (which is also zero during penetration).
function auditInteractions(checks, frames, errors) {
  const events = {};
  const point = (frame, key) => frame?.items.find(p => p.motion === key);
  const bottom = p => p.y + p.h / 2;
  const top = p => p.y - p.h / 2;
  function gap(a, b) {
    return a && b && Math.abs(a.x - b.x) <= b.w / 2 ? top(b) - bottom(a) : Infinity;
  }
  if (checks.includes('bounce')) {
    const gaps = frames.map(f => gap(point(f, 'ball'), point(f, 'ground')));
    const clear = d => Number.isFinite(d) && d > 5;
    const i = gaps.findIndex(d => Math.abs(d) <= 0.5);
    if (i < 0 || !gaps.slice(0, i).some(clear) || !gaps.slice(i + 1).some(clear)) {
      errors.push('Use data-motion="ball" and "ground". Show descent, rest ball bottom exactly on ground top (incl. strokes) for 0.06s, then rebound visibly.');
    } else {
      events.bounce = frames[i].t;
    }
    const below = gaps.findIndex(d => d < -0.5);
    if (below >= 0) {
      errors.push('Ball penetrates ground at ' + frames[below].t.toFixed(3) + 's. Include stroke widths.');
    }
  }
  if (checks.includes('unhook')) {
    for (const n of [1, 2]) {
      const load = 'load' + n;
      const hook = 'hook' + n;
      const pad = 'pad' + n;
      const atRest = f => Math.abs(gap(point(f, load), point(f, pad))) <= 0.5;
      const released = f => atRest(f) && point(f, hook) && top(point(f, load)) - bottom(point(f, hook)) >= 6;
      const carried = frames.findIndex(f => {
        const h = point(f, hook);
        const l = point(f, load);
        return h && l && !atRest(f) && Math.abs(h.x - l.x) <= l.w / 2 &&
          bottom(h) >= top(l) - 0.5 && top(h) < bottom(l);
      });
      const landed = frames.findIndex((f, i) => i > carried && atRest(f) && !released(f) && point(f, hook));
      const end = frames.at(-1);
      if (carried < 0 || landed < 0 || !frames.slice(landed).some(f => f.t <= end.t - 0.2 && released(f)) ||
          !frames.filter(f => f.t > end.t - 0.2).every(released)) {
        errors.push('Use data-motion="' + hook + '", "' + load + '", "' + pad +
          '". Carry attached, land on target top (incl. strokes, <=0.5px), THEN withdraw hook up 20px. Hold both visible for 0.5s.');
      } else {
        events[load] = {carried: frames[carried].t, landed: frames[landed].t};
      }
    }
  }
  return events;
}

export function auditTracks(spec, frames) {
  const errors = [];
  const tracks = {samples: frames.length, objects: {}, contacts: []};
  if (spec.interactions?.length) {
    tracks.events = auditInteractions(spec.interactions, frames, errors);
  }
  for (const [id, role] of Object.entries(spec.roles)) {
    const points = [];
    let duplicate;
    for (const frame of frames) {
      const hits = frame.items.filter(el => el.id === id);
      if (hits.length > 1) {
        duplicate ??= frame.t;
      }
      if (hits.length) {
        points.push(hits[0]);
      }
    }
    if (duplicate !== undefined) {
      errors.push(`t=${duplicate.toFixed(2)}s: duplicate data-track="${id}". Wrap the object only once.`);
    }
    if (!points.length) {
      errors.push(`Missing visible data-track="${id}" (${role}). Wrap the actual object in one labelled <g>.`);
      continue;
    }
    const ref = points[0];
    const travel = Math.max(...points.map(p => Math.hypot(p.x - ref.x, p.y - ref.y)));
    const angle = Math.max(...points.map(p => Math.acos(Math.cos(p.angle - ref.angle)))) * 180 / Math.PI;
    tracks.objects[id] = {role, seen: points.length, travelPx: +travel.toFixed(1), turnDeg: +angle.toFixed(1)};
    if (role === 'fixed' && travel > 3) {
      errors.push(`data-track="${id}" should stay fixed, center moved ${travel.toFixed(1)}px. Separate moving children.`);
    }
    if (role === 'move' && travel < 3) {
      errors.push(`data-track="${id}" needs visible movement, center moved only ${travel.toFixed(1)}px.`);
    }
    if (role === 'turn' && angle < 2) {
      errors.push(`data-track="${id}" must rotate. Put transform="rotate(...)" on the tracked group itself.`);
    }
  }
  for (const [a, b] of spec.contacts) {
    let gap = Infinity;
    let when = null;
    for (const {t, items} of frames) {
      const u = items.find(p => p.id === a);
      const v = items.find(p => p.id === b);
      if (!u || !v) {
        continue;
      }
      const d = Math.hypot(
        Math.max(0, Math.abs(u.x - v.x) - (u.w + v.w) / 2),
        Math.max(0, Math.abs(u.y - v.y) - (u.h + v.h) / 2),
      );
      if (d < gap) {
        gap = d;
        when = +t.toFixed(3);
      }
    }
    tracks.contacts.push({pair: [a, b], minBoxGapPx: when === null ? null : +gap.toFixed(1), at: when});
    // The boxes now include the painted stroke. Allow half a pixel for
    // subpixel edge rounding, but reject visible air between the objects.
    if (gap > 0.5) {
      errors.push(`Expected contact between data-track="${a}" and "${b}": ${when === null ? 'never visible together' : 'closest sampled boxes ' + gap.toFixed(1) + 'px apart at ' + when + 's'}. Align the painted edges and hold contact for at least one output frame before response.`);
    }
  }
  return {errors, tracks};
}
