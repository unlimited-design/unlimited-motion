// Positions inside the actor are in the rig's 400-unit space, facing right.
// Obstacle intervals, like locomotion.distance, are measured along the route.
import {mix, smooth} from './stride.mjs';

const {sin, PI, min, max, hypot} = Math;
const f = (x) => x.toFixed(2);
const ease = (a, b, x) => smooth((x - a) / (b - a));

export function duckAngle(rig, pass, scale, distance, total, pitch) {
  const {entry, exit, gap} = pass;
  const [x, y] = rig.neckBase;
  const [dx, dy] = rig.headOffset;
  const reach = hypot(dx, dy);
  // Include ears/horns and the highest point of the shoulder bob.
  const margin = (rig.crown ?? 44) + 16;
  const headroom = gap / scale + y - margin;
  if (![entry, exit, gap].every(Number.isFinite) || exit <= entry || headroom < 0 || dy >= 0) {
    throw Error('underpass: raise obstacle above the shoulders and check entry/exit');
  }
  const enter = entry / scale - x - reach - margin;
  const leave = exit / scale - x + margin;
  if (enter <= 0 || leave >= total / scale) {
    throw Error('underpass: leave more room before and after the entire low branch');
  }
  const d = distance / scale;
  const lower = ease(max(0, enter - 84), enter, d);
  const lift = ease(leave, min(total / scale, leave + 76), d);
  const minimum = ((Math.acos(min(1, headroom / reach)) - Math.atan2(dx, -dy)) * 180) / PI;
  if (minimum > 85) {
    throw Error('underpass: unreachable neck angle');
  }
  return mix(pitch, max(pitch, minimum), lower * (1 - lift));
}

function trunkSkin([x, y], [tx, ty], radius, color, curl) {
  // Sample a tapered tube along a cubic. The last tangent turns up on the flick.
  const len = ty - y;
  const p1 = [x + radius * 1.7, y + len * 0.31];
  const p2 = [tx - 22 - curl * 83, ty - len * 0.25 + curl * 139];
  function section(i) {
    const u = i / 32;
    const v = 1 - u;
    const point = (a, b, c, d) => a * v ** 3 + 3 * b * v * v * u + 3 * c * v * u * u + d * u ** 3;
    const tangent = (a, b, c, d) => (b - a) * v * v + 2 * (c - b) * v * u + (d - c) * u * u;
    const xs = [x, p1[0], p2[0], tx];
    const ys = [y, p1[1], p2[1], ty];
    const dx = tangent(...xs);
    const dy = tangent(...ys);
    const r = (radius * (1 - 0.62 * u ** 0.65)) / max(0.01, hypot(dx, dy));
    return (side) => f(point(...xs) + side * dy * r) + ' ' + f(point(...ys) - side * dx * r);
  }
  const rows = Array.from({length: 33}, (_, i) => section(i));
  const strip = (a, b, fill, opacity) =>
    `<path d="M${rows.map((s) => s(a)).join(' L')} L${rows
      .map((s) => s(b))
      .reverse()
      .join(' L')}Z" fill="${fill}" opacity="${opacity}"/>`;
  let svg = strip(-1, 1, color, 1) + strip(-1, -0.45, '#201b20', 0.28) + strip(0.48, 0.91, '#f9d8b4', 0.2);
  for (let i = 3; i < 32; i += 1) {
    const row = rows[i];
    svg += `<path d="M${row(-0.84)} Q${rows[i + 1](0)} ${row(0.79)}" stroke="#291d1a" fill="none" opacity=".33" stroke-width="1.4"/>`;
  }
  const r = radius * 0.38;
  return (
    svg +
    `<ellipse cx="${f(tx)}" cy="${f(ty)}" rx="${f(r)}" ry="${f(r * 0.65)}" fill="${color}"/>` +
    `<ellipse cx="${f(tx + 1)}" cy="${f(ty)}" rx="${f(r * 0.56)}" ry="3" fill="#332a29"/>`
  );
}

function ripple(x, y, age, size) {
  if (age < 0 || age >= 1.1) {
    return '';
  }
  const radius = size * (0.13 + 0.87 * Math.sqrt(age / 1.1));
  return `<ellipse cx="${f(x)}" cy="${f(y)}" rx="${f(radius)}" ry="${f(radius * 0.21)}" fill="none" stroke="#e5ffff" stroke-width="2.7" opacity="${f(0.98 - age * 0.88)}"/>`;
}

export function splashPose(t, cue, attach, base) {
  const {start, touch, lift, release} = cue;
  if (
    ![start, touch, lift, release].every(Number.isFinite) ||
    start < 0 ||
    touch - start < 0.2 ||
    lift - touch < 0.12 ||
    release - lift < 0.35
  ) {
    throw Error('splash requires ordered start, touch, lift and release in seconds');
  }
  const [x, y] = base;
  const dip = ease(start, touch, t);
  const flick = ease(lift, release, t) * (1 - ease(release + 0.24, release + 1.5, t));
  const reach = dip * (1 - ease(release + 0.32, release + 1.5, t));
  const rest = [attach[0] - 17 + 8 * sin(3 * t), attach[1] * 0.18];
  const contact = [x + 32, 0];
  const launch = [x + min(204, -y * 0.68), y * 0.52];
  const tip = rest.map((v, i) => mix(mix(v, contact[i], reach), launch[i], flick));
  return {tip, contact, launch, flick};
}

export function renderSplash(t, cue, trunk, attach, base) {
  const {tip, contact, launch, flick} = splashPose(t, cue, attach, base);
  const [x, y] = contact;
  let svg =
    ripple(x, y, t - cue.touch, 52) + ripple(x, y, t - cue.touch - 0.18, 36) + ripple(x, y, t - cue.lift, 31);
  svg += trunkSkin(attach, tip, trunk.radius, trunk.color, flick);
  if (tip[1] > -5) {
    svg += ripple(x, y, 0, 103);
  }
  for (let i = 0; i < 7; i++) {
    const age = t - cue.release - i * 0.032;
    if (age < 0) {
      continue;
    }
    // The tip holds still over the emission interval. Integrate until each
    // drop meets the very same plane that produced the contact ripple.
    const gravity = 970;
    const vy = 195 + ((i * 53) % 117);
    const vx = 88 + ((i * 79) % 170);
    const end = (vy + Math.sqrt(vy * vy - 2 * gravity * launch[1])) / gravity;
    const px = launch[0] + vx * min(age, end);
    if (age >= end) {
      svg += ripple(px, 0, age - end, 28 + i * 2);
      continue;
    }
    const py = launch[1] - vy * age + 0.5 * gravity * age * age;
    const r = 4.2 + ((i * 17) % 4);
    const tilt = (Math.atan2(vx, vy - gravity * age) * 180) / PI;
    svg += `<g transform="translate(${f(px)} ${f(py)}) rotate(${f(tilt)})"><ellipse rx="${r}" ry="${f(r * 1.34)}" fill="#41b9ce" stroke="#e6ffff" stroke-width="1.6"/><circle cx="-1.2" cy="-2.7" r="1.8" fill="white"/></g>`;
  }
  return `<g data-trunk-tip="${tip.map(f).join(' ')}">${svg}</g>`;
}
