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

function marker(frame, key) {
  const hits = frame.items.filter(p => p.motion === key);
  return hits.length === 1 ? hits[0] : null;
}

// Check the projection of the two real palms, not an authored "handed over"
// flag. A wide reach is most conspicuous when compared with the face in view.
function auditGift(frames, errors) {
  let held;
  let shared;
  let received;
  let wide;
  let maxReach = 0;
  for (const frame of frames) {
    const gift = marker(frame, 'gift');
    if (!gift) {
      continue;
    }
    const hands = ['giver', 'receiver'].map(side => {
      const face = marker(frame, side + 'Face');
      const palm = marker(frame, side + 'Palm');
      if (!face || !palm) {
        return null;
      }
      const reach = Math.abs(face.x - palm.x) / face.w;
      maxReach = Math.max(maxReach, reach);
      if (reach > 1.1 && !wide) {
        wide = {side, t: frame.t};
      }
      return Math.hypot(Math.max(0, Math.abs(gift.x - palm.x) - (gift.w + palm.w)/2),
                        Math.max(0, Math.abs(gift.y - palm.y) - (gift.h + palm.h)/2)) <= 2;
    });
    if (hands[0] && !hands[1]) {
      held ??= frame.t;
    }
    if (held != null && hands.every(Boolean)) {
      shared ??= frame.t;
    }
    if (shared != null && hands[0] === false && hands[1]) {
      received ??= frame.t;
    }
  }
  if (wide) {
    errors.push('At ' + wide.t.toFixed(2) + 's move ' + wide.side +
      ' closer before reaching. Keep the horizontal palm-to-face distance within one face width.');
  }
  if (received == null) {
    errors.push('Mark visible faces, palms and gift with data-motion="giverFace", "receiverFace", "giverPalm", "receiverPalm", "gift". Keep the gift touching giver palm alone, then both palms together, then receiver palm alone. Retract the giver palm.');
  }
  return {held, shared, received, maxReach};
}

function auditStrike(frames, errors) {
  let hit;
  let wet;
  let ring;
  let closest = Infinity;
  for (const frame of frames) {
    const head = marker(frame, 'mallet');
    const arm = marker(frame, 'prong');
    const water = marker(frame, 'waterline');
    if (arm && head && Math.abs(arm.y - head.y) < arm.h / 2) {
      const gap = Math.abs(arm.x - head.x) - (arm.w + head.w) / 2;
      closest = Math.min(closest, Math.abs(gap));
      if (Math.abs(gap) <= 1) {
        hit ??= frame.t;
      }
    }
    if (arm && water && Math.abs(arm.x - water.x) <= water.w / 2 &&
        arm.y + arm.h / 2 >= water.y - 0.5) {
      wet ??= frame.t;
    }
    if (marker(frame, 'ripples')) {
      ring ??= frame.t;
    }
  }
  if (hit == null) {
    errors.push('Place data-motion="mallet" on the head only, "prong" on the struck tine. Hold side edges tangent incl. stroke for 0.09s. Closest edge error: ' + closest.toFixed(2) + 'px.');
  }
  if (wet == null || (hit != null && wet <= hit)) {
    errors.push('After impact bring the lower end of "prong" to the center of the thin data-motion="waterline" surface stroke.');
  }
  if (ring == null || (wet != null && (ring < wet || ring - wet > 0.09))) {
    errors.push('Start a visible data-motion="ripples" group on first water contact, no fade-in. First contact: ' +
      wet + 's, first rings: ' + ring + 's. Use a single contact time for both.');
  }
  return {hit, wet, ring, closest};
}

function auditBranches(frames, errors) {
  const opened = {};
  for (const key of ['series', 'branch', 'live']) {
    const states = frames.map(frame => ({
      t: frame.t, light: !!marker(frame, key + 'Light'), flow: !!marker(frame, key + 'Flow')
    }));
    const mismatch = states.find(s => s.light !== s.flow);
    if (mismatch) {
      errors.push('At ' + mismatch.t.toFixed(3) + 's switch ' + key +
        'Flow and ' + key + 'Light together. Omit flow entirely on an open circuit, no fade.');
    }
    const off = states.find(s => !s.light);
    if (!states[0]?.light || (key === 'live' ? !!off : !off || states.at(-1).light)) {
      errors.push('Mark the actual lit filament and current with data-motion="' + key +
        'Light" and "' + key + 'Flow". ' + (key === 'live' ? 'Keep both visible.' :
          'Show both initially and remove both on disconnection.'));
    }
    if (off) {
      opened[key] = off.t;
    }
  }
  return opened;
}

function auditPassing(frames, errors) {
  const rows = frames.map(f => ({
    ...f, near: marker(f, 'nearCart'), far: marker(f, 'farCart'),
  }));
  const last = rows.at(-1);
  const missing = rows.find(r => !r.near || !r.far);
  if (missing || !last) {
    errors.push('Keep exactly one visible data-motion="nearCart" and "farCart" throughout. Check t=' + (missing?.t ?? 0) + 's.');
    return;
  }
  // Projection overlap and painter order are necessary, not sufficient, for occlusion.
  const clearance = ({near: a, far: b}) => Math.max(
    Math.abs(a.x - b.x) - (a.w + b.w) / 2, Math.abs(a.y - b.y) - (a.h + b.h) / 2,
  );
  const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const overlap = rows.filter(r => clearance(r) < -0.08 * Math.min(r.near.h, r.far.h));
  // The reference may already show overlapping parked carts.
  const passing = overlap.find(r => distance(r.near, rows[0].near) > 5 && distance(r.far, rows[0].far) > 5);
  const reversed = overlap.find(r => r.items.indexOf(r.near) < r.items.indexOf(r.far));
  if (!passing || reversed) {
    errors.push('Show partial overlap during passing, painting nearCart AFTER farCart.' +
      (reversed ? ' Wrong order at ' + reversed.t.toFixed(2) + 's.' : ''));
  }
  const settled = rows.filter(r => r.t >= last.t - 0.2);
  if (settled.some(r => clearance(r) < 4 || distance(r.near, last.near) > 3 || distance(r.far, last.far) > 3)) {
    errors.push('After passing, leave a visible gap between full cart bounds and hold still for 0.5s. Final gap: ' +
      clearance(last).toFixed(1) + 'px.');
  }
  for (const side of ['near', 'far']) {
    const wheel = side + 'Wheel';
    const start = marker(rows[0], wheel);
    if (!start || !rows.some(r => {
      const p = marker(r, wheel);
      return p && distance(r[side], rows[0][side]) > 5 && Math.acos(Math.cos(p.angle - start.angle)) > 0.4;
    })) {
      errors.push('Move ' + side + 'Cart and rotate visible spokes on data-motion="' + wheel + '" from the first frame.');
    }
  }
  return {overlap: passing?.t, finalGapPx: +clearance(last).toFixed(1)};
}

function auditDeparture(frames, errors) {
  const starts = [];
  for (const n of [1, 2]) {
    const hull = 'hull' + n;
    const wake = 'wake' + n;
    const data = frames.map(f => ({t: f.t, boat: marker(f, hull), wave: marker(f, wake)}));
    const origin = data[0]?.boat;
    const end = data.filter(r => r.boat).at(-1)?.boat;
    if (!origin || Math.abs(end.x - origin.x) < origin.w * 0.5) {
      errors.push('Label the visible boat data-motion="' + hull + '" from frame 0 and travel at least half its length.');
      continue;
    }
    const sign = Math.sign(end.x - origin.x);
    const progress = r => sign * (r.boat.x - origin.x);
    const start = data.findIndex(r => r.boat && progress(r) >= origin.w * 0.04);
    starts.push(start);
    // Measure the wake behind the moving stern, excluding launch and braking.
    const run = Math.abs(end.x - origin.x);
    const moving = data.filter(r => r.boat && progress(r) >= run * 0.15 && progress(r) <= run * 0.9);
    const trailing = moving.filter(({boat: b, wave: w}) => {
      if (!w) {
        return false;
      }
      const behind = sign * (b.x - w.x) - b.w / 2;
      // A splash at the bow may share the wake group. Require the rear
      // edge to trail the stern and reject a detached or oversized effect.
      const front = behind - w.w / 2;
      return w.h >= 2 && behind + w.w / 2 >= b.w * 0.1 && front <= b.w * 0.3 &&
        front >= -1.15 * b.w && w.w <= 2 * b.w &&
        Math.abs(b.y - w.y) <= b.h + w.h / 2;
    });
    if (trailing.length < Math.max(2, moving.length / 2) || trailing.at(-1).t - trailing[0].t < 0.2 ||
        sign * (trailing.at(-1).wave.x - trailing[0].wave.x) < run * 0.2) {
      errors.push('Show a visible V wake data-motion="' + wake + '" attached behind the moving stern of ' + hull + ' throughout travel.');
    }
  }
  if (starts.length === 2) {
    const first = marker(frames[0], 'hull1');
    const lead = marker(frames[starts[1]], 'hull1');
    if (starts[0] >= starts[1] || (lead && Math.abs(lead.x - first.x) < first.w * 0.15)) {
      errors.push('Delay hull2 until hull1 has a clear head start.');
    }
    return starts.map(i => frames[i].t);
  }
}

// These checks use the visible horizontal support edge, not the distance
// between two full bounding boxes (which is also zero during penetration).
function auditInteractions(checks, frames, errors) {
  const events = {};
  if (checks.includes('gift')) {
    events.gift = auditGift(frames, errors);
  }
  if (checks.includes('strike')) {
    events.strike = auditStrike(frames, errors);
  }
  if (checks.includes('branches')) {
    events.branches = auditBranches(frames, errors);
  }
  if (checks.includes('passing')) {
    events.passing = auditPassing(frames, errors);
  }
  if (checks.includes('departure')) {
    events.departure = auditDeparture(frames, errors);
  }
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
