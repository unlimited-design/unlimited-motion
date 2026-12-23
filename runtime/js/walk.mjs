import { hinge, smooth, mix, unit, printAt } from './stride.mjs';
import { renderLayeredHuman, renderLayeredQuadruped } from './layered_rig.mjs';
import {renderWave} from './standing_wave.mjs';
// Right-facing walk in a 400-unit rig. Contact positions are world coordinates.
const {sin, cos, PI, hypot, sqrt, abs} = Math;
const clamp = x => Math.max(0, Math.min(1, x));
const ease = x => x * x * (3 - 2 * x);
export function gait(t, distance, start, stop) {
  if (!(distance > 0 && stop > start)) {
    throw Error('Walk needs positive distance and duration');
  }
  const n = Math.max(1, Math.ceil(distance / 100));
  const d = distance / n;
  const phase = clamp((t - start) / (stop - start)) * (n + 1);
  const i = Math.min(n, Math.floor(phase));
  const u = phase - i;
  // First and last steps cover half the usual travel. Finish with a short stance.
  const root = d * (i === 0 ? u * u / 2 : i === n ? n - (1 - u) ** 2 / 2 : i + u - .5);
  const feet = [0, 1].map(side => {
    const swing = i % 2 === side;
    const land = k => (k < 0 ? (side ? 8 : -8) : k >= n - 1 ?
      distance + (k === n ? -10 : 10) : (k + 1) * d);
    const a = land(swing ? i - 2 : i - 1);
    const b = swing ? land(i) : a;
    const p = swing ? clamp((u - .055) / .89) : 0;
    const lift = sin(PI * p) ** 2;
    const amp = Math.min(1, abs(b - a) / 170);
    return {
      x: a + (b - a) * ease(p),
      y: 382 - 26 * lift * amp,
      angle: amp * lift * (11 + 40 * cos(PI * p)),
      swing,
    };
  });
  const weight = Math.min(1, phase, n + 1 - phase);
  return {
    root,
    feet,
    hip: 202.4 + weight * (5.6 + 4.6 * cos(2 * PI * u)),
    swing: cos(PI * phase) * weight,
    weight,
  };
}

export function walkSubject(asset, t, x, y, w, h, walk) {
  const scale = h / 400;
  const dir = Math.sign(walk.toX - x);
  const pose = walk.pickup ? pickup(t, walk.pickup, scale) : walk.run ? runner(t, walk.run, scale) : walk.pose || {};
  const {root, feet, hip, swing, weight} = pose.feet ? pose : gait(t, abs(walk.toX - x) / scale, walk.start, walk.stop);
  const yellow = walk.jacket || '#ffdb73';
  const edge = '#885528';
  const dark = '#413942';
  const skin = asset.face_rig?.skin_color || '#ffdab6';
  const path = (d, fill, stroke = edge, width = 1.3) => `<path d="${d}" fill="${fill}" stroke="${stroke}" stroke-width="${width}"/>`;
  const group = (tr, body) => `<g transform="${tr}">${body}</g>`;
  const segment = (x0, y0, X, Y, r, R, c, border) => group(
    `translate(${x0} ${y0}) rotate(${-Math.atan2(X - x0, Y - y0) * 180 / PI})`,
    path(`M-${r} 0 A${r} ${r} 0 0 1 ${r} 0 L${R} ${hypot(X - x0, Y - y0)} q-${R} 5 -${2 * R} 0Z`, c, border),
  );
  const bendDown = pose.bend || 0;
  const dxHip = -24 * bendDown;
  const front = pose.front || 0;
  const run = pose.run || 0;
  function leg(side) {
    const f = feet[side];
    const ax = f.x - root;
    const ay = f.y;
    const hx = dxHip + (side ? -1 : 1) * (3 + front * 12);
    const dx = ax - hx;
    const dy = ay - hip;
    const len = hypot(dx, dy);
    const bend = sqrt(Math.max(0, 90 ** 2 - len ** 2 / 4)) / len;
    const kx = hx + dx / 2 + dy * bend;
    const ky = hip + dy / 2 - dx * bend;
    const cloth = side ? '#514950' : '#383440';
    const shoe = group(`translate(${ax} ${ay}) rotate(${f.angle}) scale(${1 - .38 * front} 1)`,
      path('M-15 -9 L10 -9 Q17 1 32 4 Q40 6 38 15 Q25 20 -15 16Z', side ? '#f6e4c9' : '#d8c2ab', dark) +
      path('M-16 11 Q20 15 38 10 L38 16 Q25 20 -16 17Z', '#fff3dc', dark) +
      path('M10 0 l8 -4 M15 4 l8 -4 M-10 2 l10 3', 'none', '#a7876a', 2));
    return shoe + segment(hx, hip, kx, ky, 21, 17, cloth, dark) +
      segment(kx, ky, ax, ay - 6, 17, 19, cloth, dark) +
      path(`M${ax - 17} ${ay - 11} l33 0`, 'none', '#766871');
  }
  function arm(side) {
    const angle = (side ? 1 : -1) * (swing * (30 + 15 * run) + 15 * front) + run * 31;
    const c = side ? yellow : (pose.shade || '#dba34e');
    return group(`translate(${side ? -17 - 16 * front : 19 + 15 * front} -94) rotate(${angle + 5})`,
      segment(0, 0, 0, 49, 15, 12, c, edge) + group(`translate(0 48) rotate(${-18 - 66 * run})`,
        path('M-7 42 Q-12 68 0 69 Q8 70 7 56 Q15 63 9 49 L5 41Z', skin) +
        segment(0, 0, 0, 46, 12, 10, c, edge) + path('M-10 41h20v6h-20Z', pose.shade || '#edb74b')));
  }
  const lean = 1 + weight * (5 + 6 * run) + swing * 1.2 + 65 * bendDown;
  const hair = '#452c25';
  const ink = '#36211d';
  const blink = [1.12, 3.75, 5.43].some(at => abs(t - at) < .055);
  const profile = group(`translate(6 -122) rotate(${-lean * (.75 - .42 * bendDown) + 1.5 * sin(3 * t)})`,
    (pose.shortHair ? path('M-30 -59 Q-50 -28 -45 -1 Q-47 7 -55 7 Q-39 18 -12 4 L-6 -36Z', hair, ink) :
    group(`translate(-32 -37) rotate(${swing * 8})`,
      path('M0 0 C-24 -10 -19 31 -34 48 Q-15 49 -10 38 L-13 45 Q7 32 8 3Z', hair, ink) +
      path('M-9 2 Q-7 -4 4 -3 L5 4 L-9 7Z', '#b44d38'))) +
    path('M-10 11 L-9 -24 L10 -24 L10 11Z', skin) +
    path('M-23 -56 Q-26 -79 8 -78 Q37 -75 35 -37 L41 -29 Q42 -26 35 -25 Q34 -3 18 -4 Q0 -4 -14 -22Z', skin, '#a06145') +
    path('M-14 -11 C-50 -19 -51 -76 -12 -85 Q24 -95 40 -60 L39 -42 Q30 -56 19 -60 Q14 -45 -7 -36 L-2 -43 Q-14 -36 -14 -11Z', hair, ink) +
    path('M-34 -54 Q-25 -81 3 -80 M-29 -54 Q-17 -73 -5 -74 M13 -63 Q8 -50 -5 -46', 'none', '#754b38', 2) +
    path('M-4 -32 C-19 -46 -22 -19 -5 -20', skin, '#ac674c') +
    path('M15 -45 Q22 -49 28 -45 M24 -16 Q29 -14 34 -18', 'none', ink, 1.6) +
    '<ellipse cx="13" cy="-24" rx="7" ry="3" fill="#f39980" opacity=".55"/>' +
    (blink ? path('M17 -34 Q23 -30 28 -35', 'none', ink, 2) :
      '<ellipse cx="23" cy="-35" rx="4" ry="6" fill="#43251c"/><circle cx="24" cy="-38" r="1.6" fill="white"/>'));
  const head = front < .42 ? profile : group(`translate(0 -122) rotate(${-lean})`,
    path('M-31 -14 Q-51 -35 -35 -69 Q-16 -101 21 -84 Q51 -74 33 -13 Z', hair, ink) +
    path('M-10 13 V-30 H10 V13Z', skin) +
    path('M-34 -42 Q-30 -75 12 -69 Q16 -52 34 -46 Q35 -7 0 -4 Q-32 -6 -34 -42Z', skin) +
    group(`translate(${(1 - front) * 14} 0)`, '<ellipse cx="-13" cy="-35" rx="4" ry="6" fill="#43251c"/><ellipse cx="14" cy="-35" rx="4" ry="6" fill="#43251c"/>' +
      path('M-6 -18 q6 5 12 0 M-21 -46 q6 -4 13 -1 M8 -47 q6 -3 13 1', 'none', ink, 1.6)));
  const coat = path('M-26 -107 Q-15 -126 17 -116 Q38 -106 34 -63 L31 -40 L35 -9 Q7 1 -34 -7 L-30 -55Z', yellow) +
    path('M-31 -110 Q-46 -123 -41 -132 L-9 -129 L17 -123 L27 -101 Q-1 -114 -31 -110Z', yellow) +
    path('M23 -102 Q32 -64 25 -10 M16 -46 L6 -24 M-31 -13 Q6 -6 34 -15', 'none', pose.shade || '#c88a36', 1.6);
  let hand = '';
  if (pose.grip) {
    const a = lean * PI / 180;
    const sx = dxHip - 17 * cos(a) + 94 * sin(a);
    const sy = hip - 17 * sin(a) - 94 * cos(a);
    const [gx, gy] = pose.grip;
    const [ex, ey] = hinge(sx, sy, gx, gy, 58, 59, -1);
    hand = segment(sx, sy, ex, ey, 15, 12, yellow, edge) + segment(ex, ey, gx, gy - 6, 12, 10, yellow, edge) +
      group(`translate(${gx} ${gy})`, path('M-9 -8Q-13 10 0 9Q11 9 9 -8Z', skin));
  }
  const upper = group(`translate(${dxHip} ${hip}) rotate(${lean})`, arm(0) +
    group(`scale(${1 + front * .19} 1)`, coat) + head + (pose.grip ? '' : arm(1)));
  const shadow = pose.airY || 0;
  return group(`translate(${x + w / 2 + dir * root * scale} ${y + h}) scale(${dir * scale} ${scale}) translate(0 -400)`,
    `<g stroke-linejoin="round" stroke-linecap="round"><ellipse cx="7" cy="400" rx="${72 - shadow * .22}" ry="8" fill="#58432b" opacity="${.15 - shadow * .0009}"/>` +
    group(`translate(0 ${-shadow})`, leg(0) + leg(1) + upper + (pose.prop || '') + hand) + '</g>');
}

// Pick-up is solved in body units. The handle and wrist share a world point.
export function pickup(t, w, scale) {
  const carrying = t >= w.grasp;
  const leaving = t >= w.depart;
  const pose = leaving ? gait(t, (w.end - w.stopX) / scale, w.depart, w.finish) :
    gait(t, (w.stopX - w.startX) / scale, w.start, w.arrive);
  const bend = smooth((t - w.arrive) / (w.grasp - w.arrive)) * (1 - smooth((t - w.grasp - .22) / (w.rise - w.grasp - .22)));
  const rest = (w.bagX - w.stopX) / scale;
  const height = w.bagHeight / scale;
  const gripX = mix(37 - 6 * pose.swing, rest, bend);
  pose.hip += 70 * bend;
  const gripY = mix(pose.hip + 4, 400 - height, bend);
  const hand = [gripX, gripY];
  const handle = carrying ? hand : [(w.bagX - (leaving ? w.stopX : w.startX)) / scale - pose.root, 400 - height];
  const angle = carrying ? 7 * pose.swing + 4 * sin(PI * bend) : 0;
  return {
    ...pose,
    shortHair: true,
    shade: '#c05e49',
    bend,
    grip: t > w.arrive - .02 ? hand : null,
    prop: `<g transform="translate(${handle}) rotate(${angle}) scale(${1 / scale})">${w.bag}</g>`,
  };
}

// World displacement drives footfall phase even when the camera moves backwards.
export function runner(t, p, scale) {
  const {distance, total, turn, obstacle} = p;
  const edge = Math.min(distance, total - distance);
  const weight = smooth(edge / 85);
  const front = sin(PI * turn);
  const phase = distance / (scale * 248);
  const air = unit((distance - obstacle + 225) / 450);
  const lift = 4 * air * (1 - air);
  const leap = lift;
  const sideSign = turn >= .5 ? -1 : 1;
  const feet = [0, 1].map(side => {
    const off = side * .5;
    const foot = printAt(phase + off, z => (z - off) * 248, .39, 64);
    const sign = side === 0 ? 1 : -1;
    const reach = sign * (74 + 37 * sin(PI * air)) + (air - .5) * 48;
    const local = mix(sideSign * sign * (12 + 14 * front), foot.x - distance / scale, weight);
    return {
      x: mix(local, reach, leap),
      y: 382 - mix(foot.lift * weight, side ? 70 - 38 * air : 56 - 40 * air, leap),
      angle: mix((9 + 45 * cos(PI * foot.u)) * foot.lift / 64 * weight, side ? 46 : -13, leap),
    };
  });
  return {
    root: 0,
    feet,
    hip: 204 + weight * (10 + 8 * cos(4 * PI * phase)) + 10 * leap + 8 * front,
    swing: mix(-cos(2 * PI * (phase + .055)) * weight, -.9, leap),
    weight,
    front,
    run: weight,
    airY: lift * 90,
    shade: '#68427a',
  };
}

// Screen anchor follows the camera. Distance always increases along each leg
// of the route, never derive gait from a camera-relative translation.
// Quantize a finite walk to half cycles. Adjust the first/last footprints, never
// the stance offset: moving a grounded shoe with the decelerating torso causes slip.
export function plantedStep(distance, total, naturalStride, side) {
  const steps = Math.max(2, Math.round(2*total/naturalStride));
  const stride = 2*total/steps;
  const off = side*.5;
  const rest = side ? -10 : 10;
  const contact = z => {
    const x = (z-off)*stride;
    if (x <= .28*stride) return rest;
    if (x >= total-.28*stride) return total+rest;
    return x;
  };
  return printAt(distance/stride+off,contact,.55,58);
}

export function locomotion(asset, t, cx, floor, height, p) {
  const s = height / 400;
  const dir = p.direction === -1 ? -1 : 1;
  let pose;
  if (p.pickup) {
    const w = p.pickup;
    pose = pickup(t, w, s);
    cx = t < w.depart ? w.startX : w.stopX;
  } else {
    if (![cx, floor, height, p.distance, p.total].every(Number.isFinite) ||
      !(height > 0 && p.total > 0 && p.distance >= 0 && p.distance <= p.total + 1e-4)) {
      throw Error('Invalid locomotion track');
    }
    const d = p.distance / s;
    const total = p.total / s;
    const nominal = p.stride || 248;
    const stride = p.plantEnds ? 2*total/Math.max(2, Math.round(2*total/nominal)) : nominal;
    const speed = smooth(d / 95) * smooth((total - d) / 95);
    const run = smooth((d - (p.walkUntil || 0) / s) / 115);
    const phase = d / stride;
    const turn = p.turn || 0;
    const front = sin(PI * turn);
    const u = p.flight === undefined ? 0 : unit(p.flight);
    const arc = 4 * u * (1 - u);
    const tuck = smooth(Math.min(u, 1 - u) * 5);
    const feet = [0, 1].map(i => {
      const off = i * .5;
      const sign = i ? -1 : 1;
      const foot = p.plantEnds ? plantedStep(d,total,nominal,i)
        : printAt(phase + off, z => Math.max(0, Math.min(total, (z - off) * stride)), .44, 58);
      const rest = dir * sign * (10 + 15 * front);
      const rel = foot.x - d + (p.plantEnds ? 0 : rest * (1 - speed));
      const lift = foot.lift * (p.plantEnds ? 1 : speed) * (.55 + .45 * run);
      return {
        x: mix(rel, sign * 88 + 42 * (u - .5), tuck),
        y: 382 - mix(lift, i ? 75 - 38 * u : 52 - 28 * u, tuck),
        angle: mix((7 + 42 * cos(PI * foot.u)) * lift / 58, i ? 44 : -12, tuck),
      };
    });
    const hip = Math.max(202 + speed * (11 + 7 * cos(4 * PI * phase)) + 12 * arc + 9 * front,
      ...feet.map(f => f.y - sqrt(Math.max(0, 180 ** 2 - (abs(f.x) + 3 + front * 12) ** 2))));
    pose = {
      root: 0,
      feet,
      hip,
      front,
      weight: speed,
      run: run * speed,
      swing: mix(-cos(2 * PI * (phase + .03)) * speed, -.95, tuck),
      airY: arc * (p.clearance || 94) + (1 - arc) * run * speed * 14 * Math.max(0, cos(4 * PI * (phase - .47))) ** 2,
    };
  }
  pose.shade = p.shade || pose.shade || p.jacket;
  pose.shortHair = p.shortHair ?? pose.shortHair;
  return walkSubject(asset, t, cx - height / 4, floor - height, height / 2, height,
    {pose, toX: cx - height / 4 + dir, jacket: p.jacket});
}

// Single subject contract shared by Studio validation, thumbnails and export.
export function boundActor(asset, t, x, y, w, h, opts) {
  const rig = asset.auto_stride;
  const p = opts?.locomotion;
  if (!p || ![x, y, w, h, p.distance, p.total].every(Number.isFinite) ||
     h <= 0 || w <= 0 || p.total <= 0 || p.distance < 0 || p.distance > p.total + 1e-4) {
    throw Error('auto_stride requires locomotion.distance and total in world pixels');
  }
  const dir = p.direction === -1 ? -1 : 1;
  let body;
  if (rig.kind === 'standing_wave') {
    body = renderWave(asset, t, x, y, h);
  } else if (rig.kind === 'layered_human') {
    body = renderLayeredHuman(rig, t, x, y, h, p);
  } else if (rig.kind === 'layered_quadruped') {
    body = renderLayeredQuadruped(rig, t, x, y, h, p);
  } else if (rig.kind === 'human') {
    body = locomotion(asset, t, x, y, h, {
      ...p,
      jacket: rig.jacket,
      shade: rig.shade,
      stride: rig.stride,
      walkUntil: p.walkUntil ?? (rig.run ? 0 : p.total),
    });
  } else {
    const scale = h / rig.height;
    const mirror = (rig.view === 'left' ? -1 : 1) * dir;
    const phase = p.distance / (rig.stride * h);
    const idx = Math.round(phase * rig.frames.length) % rig.frames.length;
    const frame = Math.min(p.distance, p.total - p.distance) < .04 * rig.stride * h ? rig.rest : rig.frames[idx];
    const air = unit(p.flight || 0);
    const lift = 4 * air * (1 - air) * (p.clearance || h * .36);
    body = `<g transform="translate(${x} ${y}) scale(${mirror * scale} ${scale})">
      <ellipse rx="127" ry="7" fill="#493827" opacity=".16"/>
      <image x="-240" y="${-360 - lift / scale}" width="480" height="400" href="${frame}"/></g>`;
  }
  return `<g data-studio-stride="${rig.kind}">${body}</g>`;
}

export function checkBoundActor(assets, svg) {
  if (assets?.subject?.auto_stride && (svg.match(/data-studio-stride="/g) || []).length !== 1) {
    throw Error('Auto-bound actor missing or duplicated. Use ctx.renderAnimatedSubject once with locomotion.');
  }
  if (assets?.subject?.auto_stride?.requiresGrip && (svg.match(/data-transfer="/g) || []).length !== 1) {
    throw Error('Pickup requires locomotion.interaction on every frame. Do not animate the prop separately.');
  }
}
