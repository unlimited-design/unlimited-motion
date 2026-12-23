// Single-hand transfers. Stop coordinates are relative to the route, never the camera.
import {hinge, smooth} from './stride.mjs';

const rad = Math.PI / 180;
const {sin, cos, hypot, min, max, abs, sqrt} = Math;
const angle = ([x, y], [X, Y]) => Math.atan2(x - X, Y - y) / rad;

function checkStop(stop, total, placing) {
  const {at, offset, surface = 0, start, touch, end} = stop || {};
  const unlock = placing ? stop?.release : stop?.lift;
  if (![at, offset, surface, start, touch, unlock, end].every(Number.isFinite) ||
      at < 0 || at > total || offset <= 0 || surface < 0 || start < 0 ||
      touch - start < .25 - 1e-6 || unlock - touch < .1 - 1e-6 || end - unlock < .25 - 1e-6) {
    throw Error('interaction: invalid stop. Need at, offset, start < touch < ' +
      (placing ? 'release' : 'lift') + ' < end with a contact pause of at least 0.1 s.');
  }
}

// Find a low-effort combination of hip drop and forward lean. Then solve the
// two-link arm exactly to the grip. A failed reach must never pull the prop closer.
function reachPose(rig, hipY, palm, x, y) {
  const [sx, sy] = rig.shoulder;
  const reach = rig.upperArm + palm - 1.5;
  let best;
  for (let lean = 0; lean <= 74; lean++) {
    const a = lean * rad;
    const shift = -25 * sin(a);
    const X = shift + (sx - 3) * cos(a) - sy * sin(a);
    const Y = hipY + (sx - 3) * sin(a) + sy * cos(a);
    const dx = x - X;
    if (abs(dx) >= reach) {
      continue;
    }
    const drop = max(0, y - Y - sqrt(reach ** 2 - dx ** 2));
    const length = hypot(dx, y - Y - drop);
    if (drop > .64 * (rig.thigh + rig.shin) || length > reach + .001 ||
        length < abs(rig.upperArm - palm) + 8 || y < Y + drop - 5) {
      continue;
    }
    const cost = (lean / 55) ** 2 + (drop / 70) ** 2 + (dx / 105) ** 2;
    if (!best || cost < best.cost) {
      const shoulder = [X, Y + drop];
      const elbow = hinge(...shoulder, x, y, rig.upperArm, palm, -1);
      best = {cost, lean, shift, drop, upper: angle(shoulder, elbow), lower: angle(elbow, [x, y])};
    }
  }
  if (!best) {
    throw Error('interaction: unreachable grip. Move the stop closer or change support height.');
  }
  return best;
}

export function transferAt(rig, p, t, scale) {
  const {svg, bottom, radius, pick, place} = p.interaction;
  if (typeof svg !== 'string' || !svg.trim() || ![bottom, radius].every(n => Number.isFinite(n) && n > 0))
  {
    throw Error('interaction: supply local svg, positive bottom and radius in pixels.');
  }
  if (p.flight || (p.walkUntil != null && p.walkUntil < p.total))
  {
    throw Error('interaction: use walking and planted stops, without flight.');
  }
  checkStop(pick, p.total, false);
  if (place) {
    checkStop(place, p.total, true);
    if (place.start < pick.end || place.at < pick.at) {
      throw Error('interaction: place must follow pickup.');
    }
  }
  let from = 0;
  let to = p.total;
  for (const stop of place ? [pick, place] : [pick]) {
    if (t < stop.start) {
      to = stop.at;
      break;
    }
    from = stop.at;
    if (t <= stop.end) {
      to = from;
      break;
    }
  }
  if (p.distance < from - .001 || p.distance > to + .001)
  {
    throw Error('interaction: freeze distance at each stop from start through end.');
  }

  const placing = place && t >= place.start;
  const stop = placing ? place : pick;
  const unlock = placing ? stop.release : stop.lift;
  const down = smooth((t - stop.start) / (stop.touch - stop.start));
  const up = smooth((t - unlock) / (stop.end - unlock));
  const bend = down * (1 - up);
  const held = t >= pick.touch && (!place || t < place.release);
  const close = smooth((t - pick.touch) / (pick.lift - pick.touch)) *
    (place ? 1 - smooth((t - place.touch) / (place.release - place.touch)) : 1);
  const resting = t <= pick.lift || Boolean(place && t >= place.touch);
  const phase = t < pick.touch ? 'rest' : t <= pick.lift ? 'grasp' :
    !place || t < place.touch ? 'held' : t < place.release ? 'release' : 'placed';
  const palm = rig.forearm - 10;
  const height = bottom + (stop.surface ?? 0);
  const hip = -(rig.shoeBottom ?? 17) - rig.thigh - rig.shin + 3;
  const pose = reachPose(rig, hip, palm, stop.offset / scale, -height / scale);
  const rest = [(stop.at - p.distance + stop.offset) / scale, -height / scale];
  return {from, to, palm, bend, held, resting, phase, close, rest, pose, svg, bottom, radius,
    hasPlace: Boolean(place),
    stopKey: [bottom, radius, p.total, p.direction ?? 1, scale, ...[pick, place].filter(Boolean)
      .flatMap(k => [k.at, k.offset, k.surface ?? 0, k.start, k.touch, k.lift ?? k.release, k.end])].join(',')};
}

// The grip is the origin of the artwork. Only rotate around that origin.
export function transferArt(q, hand, scale, dir, sway) {
  if (q.resting && q.held && hypot(hand[0] - q.rest[0], hand[1] - q.rest[1]) * scale > .1)
  {
    throw Error('interaction: hand missed the supported grip.');
  }
  const [x, y] = q.resting ? q.rest : hand;
  const gap = -y * scale - q.bottom;
  if (gap < -.1) {
    throw Error('interaction: prop crosses the floor. Reduce bottom or use a taller actor.');
  }
  const angle = q.resting ? 0 : 5 * sway * (1 - q.bend) * min(1, max(0, gap) / q.radius);
  const alpha = .23 - .14 * min(1, max(0, gap) / q.radius);
  const shadow = `<ellipse cx="${x}" cy="0" rx="${q.radius / scale}" ry="${q.radius * .13 / scale}" fill="#452916" opacity="${alpha}"/>`;
  const art = `<g data-transfer="${q.phase}" data-stop="${q.stopKey}" data-clearance="${gap}" data-bottom="${q.bottom}" data-place="${q.hasPlace}" transform="translate(${x} ${y}) rotate(${angle}) scale(${dir / scale} ${1 / scale})">${q.svg}</g>`;
  return {art, shadow};
}
