// Side-view feline. Trunk, head, tail and neck retain their supplied artwork.
// A continuous skin connects the planted paw, carpus/hock and elbow/stifle.
// The coat fades into the torso in body space, so there is no spinning hip disk.
import {mix, smooth, unit, printAt} from './stride.mjs';

const {PI, sin, cos} = Math;
const f = (n) => n.toFixed(2);
const ease = (a, b, t) => smooth((t - a) / (b - a));
const group = (x, y, angle, body) => `<g transform="translate(${f(x)} ${f(y)}) rotate(${f(angle)})">${body}</g>`;

export function tigerPose(asset, t, s, p) {
  const {rig} = asset;
  const stride = asset.stride_per_height * 400;
  const {takeoff, land, landingDistance, clearance} = p.leap;
  if (
    ![takeoff, land, landingDistance, clearance].every(Number.isFinite) ||
    takeoff < 0 ||
    land - takeoff < 0.35 ||
    landingDistance <= 0 ||
    landingDistance >= p.total ||
    clearance <= 0 ||
    clearance > s * 240
  ) {
    throw Error('leap requires takeoff, land, landingDistance between 0 and total, and clearance in px');
  }
  const phase = (p.distance - landingDistance) / (s * stride);
  const cycle = phase * 2 * PI;
  const u = unit((t - takeoff) / (land - takeoff));
  const air = 4 * u * (1 - u);
  const jump = ease(takeoff - 0.2, takeoff + 0.05, t) * (1 - ease(land, land + 0.19, t));
  const speed = smooth(p.distance / (s * 60)) * (p.through ? 1 : smooth((p.total - p.distance) / (s * 60)));
  const crouch = sin(PI * unit((t - takeoff + 0.29) / 0.29));
  const compress = sin(PI * unit((t - land) / 0.35)) ** 2;
  const dy = (-air * clearance) / s + 14 * crouch + 18 * compress + (1 - jump) * speed * 6 * cos(2 * cycle - 0.4);
  const angle = jump * mix(-8, 8, smooth(u)) + (1 - jump) * speed * 1.9 * sin(2 * cycle);
  const a = (angle * PI) / 180;
  const joint = ([x, y]) => [
    x * cos(a) - (y - rig.bodyY) * sin(a),
    rig.bodyY + dy + x * sin(a) + (y - rig.bodyY) * cos(a),
  ];
  function leg(front, near) {
    const root = front ? rig.frontHip : rig.hindHip;
    const [hx, hy] = joint(root);
    const offset = near === front ? 0 : 0.5;
    const foot = printAt(phase + offset, (n) => n * stride, 0.45, 50);
    const gaitX = speed * (foot.x - (phase + offset) * stride);
    const gaitY = speed * foot.lift;
    const side = near ? 1 : -1;
    // Front legs fold before takeoff and reach for landing. The back legs
    // finish pushing off, then tuck under the hips until after front contact.
    const liftAt = takeoff + (front ? -0.19 : -0.045);
    const hit = land + (front ? (near ? 0 : 0.055) : near ? 0.14 : 0.19);
    const inAir = ease(liftAt, takeoff + 0.16, t) * (1 - ease(hit - (front ? 0.25 : 0.34), hit, t));
    // Each limb has its own recovery phase. The trailing pair pushes back
    // while the leading pair folds, then swings through under the pelvis.
    const extend = near ? ease(0.15, 0.62, u) : ease(0.39, 0.86, u);
    const gather = near ? ease(0.20, 0.74, u) : ease(0.38, 0.94, u);
    const push = sin(PI * unit(u / (near ? 0.39 : 0.50)));
    const unfold = ease(near ? .57 : .75, 1, u);
    const reach = front
      ? mix(near ? 16 : -26, near ? 157 : 109, extend) - 53 * unfold
      : mix(-97, 83, gather) - 47 * push + side * 17;
    const tuck = front
      ? mix(near ? 87 : 68, near ? 61 : 49, extend) + 19 * push - 42 * unfold
      : 19 + 66 * gather + side * 5 + 21 * sin(PI * gather) - 12 * push;

    const dx = mix(gaitX, reach, inAir);
    const height = mix(gaitY, tuck, inAir) + (air * clearance) / s;
    const fold = front ? mix(1.18, 0.12, extend) : mix(0.10, 1.12, gather);
    const flex = mix(gaitY / 50, fold, inAir);
    const x = root[0] + side * 5 + dx;
    const y = -height;
    const ankleX = x - (front ? 7 : 28) - flex * (front ? -5 : 19)
      + inAir * (front ? -15 * extend : 39 * (1 - gather));
    const ankleY = y - (front ? 43 : 57) + flex * 10;
    // Front elbow bends back, rear stifle forward and hock behind the paw.
    const kx = mix(hx, ankleX, 0.46) + (front ? -1 : 1) * (19 + flex * 16 + (front ? 0 : 17));
    const ky = mix(hy, ankleY, 0.49);
    const pitch = flex * (front ? 32 : 19) + inAir * (front
      ? -20 * extend + 18 * unfold
      : 49 * (1 - gather) + 8 * push - 17 * unfold);
    return {front, near, hx, hy, kx, ky, ankleX, ankleY, x, y, pitch};
  }
  return {
    dy,
    angle,
    joint,
    cycle,
    air,
    legs: [leg(true, false), leg(false, false), leg(true, true), leg(false, true)],
  };
}

function skin(leg) {
  const {near, front, hx, hy, kx, ky, ankleX, ankleY, x, y, pitch} = leg;
  const k = kx - hx;
  const j = ky - hy;
  const a = ankleX - hx;
  const b = ankleY - hy;
  const px = x - hx;
  const py = y - hy;
  const w = front ? 46 : 59;
  // Offset the shin across its own normal. Horizontal offsets alone collapse
  // the leg to a thin line during extension over an obstacle.
  const shin = Math.max(1, Math.hypot(a - k, b - j));
  const nx = (b - j) / shin;
  const ny = (k - a) / shin;
  const across = (u, r) => f(mix(k, a, u) + nx * r) + ' ' + f(mix(j, b, u) + ny * r);
  const hip = `M${-w} -57 C${-w - 6} -4 ${k - 42} ${j - 26} ${k - 32} ${j + 6}
    Q${k - 30} ${j + 21} ${k - 6} ${j + 26} Q${k + 22} ${j + 30} ${k + 33} ${j + 4}
    C${k + 40} ${j - 22} ${w + 4} -17 ${w} -57Z`;
  const shank = `M${across(0, -29)} Q${across(0.43, -25)} ${across(1, -20)}
    A20 20 0 0 0 ${across(1, 20)} Q${across(0.45, 21)} ${across(0, 29)} A29 29 0 0 0 ${across(0, -29)}Z`;
  const ankle = `M${a - 20} ${b} Q${a - 16} ${b + 20} ${px - 19} ${py - 13}
    Q${px - 12} ${py + 3} ${px + 20} ${py - 13} Q${a + 17} ${b + 12} ${a + 20} ${b}Z`;
  const id = (near ? 'near' : 'far') + (front ? 'Fore' : 'Hind');
  const fill = near ? 'url(#catFur)' : '#bcb9b5';
  const stripe = near ? '#504644' : '#716b69';
  // Draw each bone directly. In Chromium the union of near-tangent clip paths
  // can drop an entire ankle for a single frame. Only markings need a mask.
  const shapes = [hip, shank, ankle].map((d) => `<path d="${d}"/>`).join('');
  // Start the marking roots inside the coat. Only their tapered distal
  // ends follow the knee, so the entire rump never rotates with the femur.
  const r = front ? 1 : -0.12;
  let marks = !front && near ? '' : `<path d="M${-w + 4} -40 Q${-w - 4} -3 ${k * 0.37 - 12} ${j * 0.38}
    Q${-w * 0.51} 2 ${-w + 19} -44Z
    M${r * w * 0.27} -51 Q${-w * 0.43} -10 ${k * 0.24 - 5} ${j * 0.3} Q-12 -9 ${r * w * 0.27 + 15} -52Z
"/>`;
  if (!front && near) {
    marks += `<path d="M-42 -55 C-55 -30 -46 4 ${k*.19 - 9} ${j*.27}
      C-44 14 -62 -20 -42 -55Z
      M-17 -55 C-30 -25 -21 -10 ${k*.26 + 14} ${j*.29}
      C-20 9 -38 -16 -17 -55Z
      M14 -56 C-1 -26 22 -18 ${k*.19 + 33} ${j*.20}
      C${k*.1 + 4} -3 -10 -24 14 -56Z
      M-58 -3 Q${k*.29 - 29} ${j*.43} ${k*.49 + 18} ${j*.53}
      Q${k*.29 - 32} ${j*.56} -55 14Z"/>`;
  }
  for (const q of near && front ? [0.54, 0.84] : [0.76]) {
    const m = mix(0, k, q);
    const n = mix(0, j, q);
    const width = mix(w, 32, q);
    marks += `<path d="M${m - width - 6} ${n - 19} Q${m - 7} ${n + 10} ${m + width * (q < 0.6 ? 0.85 : 0.55)} ${n + 4}
      Q${m - 6} ${n + 19} ${m - width - 7} ${n - 6}Z"/>`;
  }
  for (const q of [0.28, 0.59]) {
    marks += `<path d="M${across(q - 0.12, -32)} Q${across(q + 0.04, -11)} ${across(q, 19)}
      Q${across(q + 0.15, -6)} ${across(q + 0.06, -31)}Z"/>`;
  }
  const fur = `<defs><linearGradient id="paw${id}" gradientUnits="userSpaceOnUse" x1="0" x2="0" y1="${b - 10}" y2="${py - 12}"><stop stop-color="#f8f5ee" stop-opacity="0"/><stop offset="1" stop-color="#f8f5ee"/></linearGradient><mask id="fur${id}" maskUnits="userSpaceOnUse" x="-360" y="-100" width="720" height="520"><g fill="white">${shapes}</g></mask></defs>
    <g fill="${fill}">${shapes}</g>
    ${near ? `<g fill="url(#paw${id})">${shapes}</g>` : ''}
    <g mask="url(#fur${id})" fill="${stripe}">${marks}</g>`;
  const toes = `<path fill="${near ? '#f8f5ee' : '#bcb9b5'}" d="M-19 -18 Q-12 -36 8 -27 C21 -24 44 -26 47 -8 Q48 0 39 0 H-9 Q-23 0 -19 -18Z"/>
    <path stroke="#837975" stroke-width="2" fill="none" d="M-16 -2 Q20 0 41 -1 M5 -13 Q12 -10 10 -1 M18 -17 Q27 -11 25 -1 M33 -17 Q42 -11 39 -1"/>`;
  const blend = near && !front ? 'haunchBlend' : 'catBlend';
  return group(hx, hy, 0, `<g mask="url(#${blend})">${fur}</g>`) + group(x, y, pitch, toes);
}

export function tigerBody(asset, t, s, p) {
  const {rig, layers} = asset;
  const {dy, angle, joint, cycle, air, legs} = tigerPose(asset, t, s, p);
  const [nx, ny] = joint(rig.neckBase);
  const headAngle = angle * 0.45 + 1.6 * sin(cycle);
  const a = (headAngle * PI) / 180;
  const [dx, dyHead] = rig.headOffset;
  const [tx, ty] = joint(rig.tailBase);
  const start = p.leap.takeoff;
  const elevate = 27 * ease(start - 0.34, start + 0.12, t) * (1 - ease(start + 0.2, start + 0.9, t));
  const defs = `<defs>
    <linearGradient id="haunchFade" gradientUnits="userSpaceOnUse" x1="0" x2="0" y1="-57" y2="-14">
      <stop stop-color="white" stop-opacity="0"/><stop offset=".66" stop-color="white" stop-opacity=".91"/><stop offset="1" stop-color="white"/>
    </linearGradient>
    <mask id="haunchBlend" maskUnits="userSpaceOnUse" x="-400" y="-100" width="800" height="560">
      <rect x="-400" y="-100" width="800" height="560" fill="url(#haunchFade)"/>
    </mask>
    <linearGradient id="catFur" gradientUnits="userSpaceOnUse" x1="-51" x2="54"><stop stop-color="#c4c0bc"/><stop offset=".47" stop-color="#eeeae2"/><stop offset="1" stop-color="#fffdf7"/></linearGradient>
    <linearGradient id="catFade" gradientUnits="userSpaceOnUse" x1="0" y1="-51" x2="0" y2="21"><stop stop-color="white" stop-opacity="0"/><stop offset="1" stop-color="white"/></linearGradient>
    <mask id="catBlend" maskUnits="userSpaceOnUse" x="-400" y="-100" width="800" height="560"><rect x="-400" y="-100" width="800" height="560" fill="url(#catFade)"/></mask>
  </defs>`;
  return (
    defs +
    `<ellipse rx="220" ry="11" opacity="${f(0.16 - 0.11 * air)}" fill="#332526"/>` +
    skin(legs[0]) +
    skin(legs[1]) +
    group(tx, ty, angle + air * 23 + 3 * sin(t * 6) + elevate, layers.tail) +
    group(0, rig.bodyY + dy, angle, layers.body) +
    group(nx, ny, headAngle, layers.neck) +
    group(nx + dx * cos(a) - dyHead * sin(a), ny + dx * sin(a) + dyHead * cos(a), headAngle * 0.45, layers.head) +
    skin(legs[2]) +
    skin(legs[3])
  );
}
