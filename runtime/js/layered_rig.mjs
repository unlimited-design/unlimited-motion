// Generalized layered SVG actor IK renderer for human & quadruped locomotion.
// Joint-local SVG layers stay rigid; the world-space footprint solver plants feet with zero slip.
import {hinge, mix, smooth, unit} from './stride.mjs';
import {pivot} from './turn.mjs';
import {runRoute} from './running.mjs';
import {transferAt, transferArt} from './interaction.mjs';
import {tigerBody} from './tiger.mjs';
import {duckAngle, renderSplash} from './animal_contact.mjs';

const {PI, sin, cos, atan2, sqrt, abs, min, max} = Math;
const rad = PI / 180;
const fmt = n => (Number.isFinite(n) ? Number(n).toFixed(2) : '0.00');
const angle = ([x, y], [X, Y]) => atan2(x - X, Y - y) / rad;
const at = ([x, y], a, [dx, dy]) => [
  x + dx * cos(a * rad) - dy * sin(a * rad),
  y + dx * sin(a * rad) + dy * cos(a * rad),
];
const clamp = (v, lo, hi) => min(hi, max(lo, v));

const HUMAN_ORDER = [
  'farArm',
  'farSleeve',
  'farThigh',
  'farShoe',
  'farShin',
  'nearThigh',
  'nearShoe',
  'nearShin',
  'hairBack',
  'torso',
  'head',
  'nearArm',
  'nearSleeve',
];

const QUADRUPED_ORDER = [
  'farFrontUpper',
  'farFrontLower',
  'farHindUpper',
  'farHindLower',
  'tail',
  'body',
  'neck',
  'head',
  'nearFrontUpper',
  'nearFrontLower',
  'nearHindUpper',
  'nearHindLower',
];

function wrapLayer(content, [x, y, deg]) {
  if (!content) {
    return '';
  }
  return `<g transform="translate(${fmt(x)} ${fmt(y)}) rotate(${fmt(deg)})">${content}</g>`;
}

/**
 * Render a GPT-6.3 layered human SVG at (cx, floorY) driven by world-space locomotion.
 * Supports standing, walking, walk->run acceleration (walkUntil), jumping (flight), and left/right facing.
 */
export function renderLayeredHuman(rigAsset, t, cx, floorY, height, p = {}) {
  const rig = rigAsset.rig;
  const layers = rigAsset.layers || {};
  const dir = p.direction === -1 ? -1 : 1;
  const s = height / 400;
  if (!p.interaction && p.turn > 0 && p.turn < 1) {
    return pivot(rigAsset, p.turn, dir, cx, floorY, s);
  }
  const transfer = p.interaction ? transferAt(rig, p, t, s) : null;
  // Fit complete steps between transfer stations, so neither foot freezes in swing.
  const distPx = max(0, (Number(p.distance) || 0) - (transfer?.from ?? 0));
  const totalPx = max(1e-4, transfer ? transfer.to - transfer.from : Number(p.total) || 1);
  const stridePx = max(1, (rigAsset.stride_per_height || 0.56) * height);

  const walkUntil = transfer ? totalPx : p.walkUntil === undefined ? (rigAsset.run ? 0 : totalPx) : Number(p.walkUntil);
  const walk = walkUntil >= totalPx;
  const route = walk ? null : runRoute(distPx, totalPx, stridePx, walkUntil, p.through === true);
  const rampPx = min(0.24 * stridePx, 0.14 * totalPx);
  const wStart = rampPx > 1e-3 ? smooth(unit(distPx / rampPx)) : 1;
  const wEnd = rampPx > 1e-3 ? smooth(unit((totalPx - distPx) / rampPx)) : 1;
  const w = route?.weight ?? (distPx <= 1e-3 || distPx >= totalPx - 1e-3 ? 0 : min(wStart, wEnd));
  const runBlend = route?.run ?? 0;
  const air = unit(p.flight || 0);
  const airArc = 4 * air * (1 - air);
  const airY = airArc * ((Number(p.clearance) || height * 0.24) / s);

  const legLen = rig.thigh + rig.shin;
  const shoeBottom = rig.shoeBottom ?? 17;
  const toeX = rig.toeX ?? 39;
  const heelX = abs(rig.heelX ?? -15);

  // Fit whole steps to the route. Only the first and final swings are half
  // length. During support, subtract the EXACT travelled distance from a
  // fixed footprint, including while the torso is slowing to a stop.
  const steps = max(1, Math.round(totalPx / (stridePx * 0.5)));
  const stepPx = totalPx / steps;
  // Match arm travel and vertical excursion to short walking strides.
  const relaxed = walk && rigAsset.relaxed_walk === true && !transfer;
  const amplitude = relaxed ? clamp(stridePx / (0.56 * height), 0.55, 1) : 1;
  const progress = min(steps, distPx / stepPx);
  const cycleAngle = PI * (route?.progress ?? progress);
  const bend = transfer?.bend ?? 0;
  const leap = smooth(airArc * 1.38);
  const leadNear = p.lead !== 'far';
  const ready = route ? unit(Number(p.ready) || 0) * (1 - w) : 0;
  const leanDeg = ready * 13 + w * (mix(3.2, 15, runBlend) + 0.8 * sin(2 * cycleAngle - 0.5))
    + bend * (transfer?.pose.lean ?? 0);
  const bounce = mix(5, 17, runBlend) * cos(2 * cycleAngle);
  let hipY = -shoeBottom - legLen + 3 + 17 * ready + w * mix(8 + bounce, 6, leap);
  if (walk) {
    // Lowest at weight transfer, highest as the free foot passes the ankle.
    const transfer = 1 - cos(2 * cycleAngle - 0.24);
    hipY = -shoeBottom - legLen + (relaxed ? 2.5 : 3) +
      w * ((relaxed ? 0.7 : 1) + 4.5 * amplitude * transfer);
  }
  const feet = {};

  for (const side of ['near', 'far']) {
    let footX;
    let lift;
    let pitch;
    if (walk) {
      // Alternate swing centres at integer steps. The short interval between
      // swings is double support. Both endpoints use the same standing pose.
      const near = side === 'near';
      const offset = near ? 1 : 0;
      const j = 2 * Math.round((progress - offset) / 2) + offset;
      // Put the first support foot ahead and land the last long stride
      // behind the final centre, avoiding a reach-induced dip at either end.
      const first = relaxed ? (near ? 16 : -16) : (near ? 10 : -10);
      const last = relaxed ? (offset === steps % 2 ? 16 : -16) : first;
      const from = j <= 1 ? first : (j - 1) * stepPx / s;
      const to = j >= steps - 1 ? totalPx / s + last : (j + 1) * stepPx / s;
      const start = max(0, j - 0.46);
      const end = min(steps, j + 0.46);
      const swing = j > steps ? 1 : unit((progress - start) / (end - start));
      const arc = sin(PI * swing) ** 2;
      footX = mix(from, to, smooth(swing)) - distPx / s;
      lift = min(relaxed ? 16 : 21, abs(to - from) * 0.125) * arc * (1 + 0.18 * cos(PI * swing));
      pitch = clamp(arc * (5 + 22 * cos(PI * swing)),
        -lift / max(1, heelX * rad), lift / max(1, toeX * rad));
    } else {
      const step = route.foot(side === 'near', s);
      footX = step.x;
      lift = step.lift;
      pitch = clamp(step.pitch, -lift / max(1, heelX * rad), lift / max(1, toeX * rad));
    }
    if (leap > 0) {
      const lead = (side === 'near') === leadNear;
      // Extend the lead shin and bring down the heel on descent.
      footX = mix(footX, (lead ? .31 + .34 * air : -.59 + .12 * air) * legLen, leap);
      lift = mix(lift, lead ? 84 - 65 * air : 58 + 42 * air, leap);
      pitch = mix(pitch, lead ? 12 - 42 * air : 34 + 25 * air, leap);
    }
    const hx = side === 'near' ? -2.2 : 2.2;
    const dx = clamp(footX - hx, -(legLen - 3), legLen - 3);
    const ankleY = -shoeBottom - lift;
    hipY = max(hipY, ankleY - sqrt(max(1, (legLen - 1.5) ** 2 - dx ** 2)));
    feet[side] = {hx, ankle: [hx + dx, ankleY], pitch};
  }

  hipY += bend * (transfer?.pose.drop ?? 0);
  const root = [bend * (transfer?.pose.shift ?? 0), hipY - airY];
  const neck = at(root, leanDeg, rig.neck);
  const headNod = w * (1.2 * sin(2 * cycleAngle - 0.8) + 0.25 * leanDeg) +
    (Number(p.headPitch) || 0) + .63 * leanDeg * bend;
  const tie = at(neck, headNod, rig.hairTie);

  const tf = {
    torso: [...root, leanDeg],
    head: [...neck, headNod],
    hairBack: [...tie, w * (5 + 6 * sin(2 * cycleAngle - 1.2) + 2 * sin(cycleAngle - 0.7)) + w * runBlend * 15],
  };

  const swingAmp = sqrt(amplitude) * mix(22, 47, runBlend);
  const elbowBend = mix(18, 85, runBlend);

  let prop;
  for (const side of ['near', 'far']) {
    const {hx, ankle, pitch} = feet[side];
    const hip = [hx + root[0], hipY - airY];
    const adjAnkle = [ankle[0], ankle[1] - airY];
    const knee = hinge(...hip, ...adjAnkle, rig.thigh, rig.shin);

    const armPhase = (side === 'near' ? -1 : 1) *
      (walk ? sin(cycleAngle - 0.12) : mix(sin(cycleAngle - 0.1), leadNear ? -1 : 1, leap));
    const shoulder = at(root, leanDeg, [
      rig.shoulder[0] + (side === 'near' ? -3 : 3) - 3 * armPhase * w,
      rig.shoulder[1],
    ]);
    let upper = 5 + ready * (side === 'near' ? -17 : 39) + w * (swingAmp * armPhase + 2 + runBlend * 24);
    let lower = upper - (10 + 38 * ready + w * (elbowBend - 10 - 6 * armPhase));
    if (transfer && side === 'near') {
      const sway = w * armPhase;
      upper = mix(transfer.held ? -13 + 4 * sway : upper, transfer.pose.upper, bend);
      lower = mix(transfer.held ? -38 + 3 * sway : lower, transfer.pose.lower, bend);
    } else if (transfer) {
      upper = mix(upper, 34, bend);
      lower = mix(lower, 5, bend);
    }
    const elbow = at(shoulder, upper, [0, rig.upperArm]);
    if (transfer && side === 'near') {
      const hand = at(elbow, lower, [0, transfer.palm]);
      prop = transferArt(transfer, hand, s, dir, w * sin(cycleAngle - .65));
    }

    tf[side + 'Thigh'] = [...hip, angle(hip, knee)];
    tf[side + 'Shin'] = [...knee, angle(knee, adjAnkle)];
    tf[side + 'Shoe'] = [...adjAnkle, pitch];
    tf[side + 'Arm'] = [...shoulder, upper];
    tf[side + 'Sleeve'] = [...elbow, lower];
  }

  const shadowRx = 58 * (1 - 0.22 * airArc);
  const shadowOp = 0.18 * (1 - 0.35 * airArc);
  const parts = HUMAN_ORDER.map(k => {
    let art = layers[k];
    if (transfer && k === 'nearSleeve') {
      if (layers.nearGrip && transfer.close >= .5) {
        art = layers.nearGrip;
      }
      art = `<g data-palm="${transfer.palm}">${art}</g>`;
    }
    return (k === 'nearArm' && prop ? prop.art : '') + wrapLayer(art, tf[k]);
  }).join('');
  return `<g transform="translate(${fmt(cx)} ${fmt(floorY)}) scale(${dir * s} ${s})">`
    + `<ellipse cx="0" cy="0" rx="${fmt(shadowRx)}" ry="8" fill="#1e293b" opacity="${fmt(shadowOp)}"/>`
    + `${prop?.shadow ?? ''}${parts}</g>`;
}

/**
 * Render a GPT-6.3 layered quadruped SVG at (cx, floorY) driven by world-space locomotion.
 * Supports 4-leg planted-paw IK, walk->trot acceleration, flight, and articulated neckPitch / headPitch
 * (e.g. dog sniffing a flower or giraffe ducking under a low branch and reaching upper leaves).
 */
export function renderLayeredQuadruped(rigAsset, t, cx, floorY, height, p = {}) {
  const rig = rigAsset.rig;
  const layers = rigAsset.layers || {};
  const dir = p.direction === -1 ? -1 : 1;
  const s = height / 400;
  if (rigAsset.whiteTigerLeap) {
    if (!p.leap) {
      throw Error('Missing locomotion.leap for white tiger');
    }
    return `<g transform="translate(${fmt(cx)} ${fmt(floorY)}) scale(${fmt(dir * s)} ${fmt(s)})">`
      + tigerBody(rigAsset, t, s, p) + '</g>';
  }
  const distPx = max(0, Number(p.distance) || 0);
  const totalPx = max(1e-4, Number(p.total) || 1);
  const stridePx = max(1, (rigAsset.stride_per_height || 0.48) * height);

  const rampPx = min(0.32 * stridePx, 0.22 * totalPx);
  const wStart = rampPx > 1e-3 ? smooth(unit(distPx / rampPx)) : 1;
  const wEnd = rampPx > 1e-3 ? smooth(unit((totalPx - distPx) / rampPx)) : 1;
  const w = distPx <= 1e-3 || distPx >= totalPx - 1e-3 ? 0 : min(wStart, wEnd);

  const walkUntil = p.walkUntil === undefined ? (rigAsset.run ? 0 : totalPx) : Number(p.walkUntil);
  const runBlend = walkUntil >= totalPx ? 0 : smooth(unit((distPx - walkUntil) / max(1, 0.45 * stridePx)));
  const air = unit(p.flight || 0);
  const airArc = 4 * air * (1 - air);
  const airY = airArc * ((Number(p.clearance) || height * 0.28) / s);

  const cycles = distPx / stridePx;
  const cycleAngle = 2 * PI * cycles;
  const pawBottom = rig.pawBottom ?? 12;

  // 4-beat lateral walk phases shifting smoothly toward diagonal trot.
  // bend: +1 bends joint slightly forward (+x, natural for front carpus/knee),
  //       -1 bends joint slightly backward (-x, natural for hind hock), preventing X-crossed legs.
  const legDefs = [
    {key: 'farFront', hip: rig.frontHip, uLen: rig.frontUpper, lLen: rig.frontLower, ph: 0.50, bend: 1, ox: 4},
    {key: 'nearFront', hip: rig.frontHip, uLen: rig.frontUpper, lLen: rig.frontLower, ph: 0.00, bend: 1, ox: -4},
    {key: 'farHind', hip: rig.hindHip, uLen: rig.hindUpper, lLen: rig.hindLower, ph: 0.25, bend: -1, ox: 4},
    {key: 'nearHind', hip: rig.hindHip, uLen: rig.hindUpper, lLen: rig.hindLower, ph: 0.75, bend: -1, ox: -4},
  ];

  const bobY = w * mix(3.5, 8.0, runBlend) * sin(2 * cycleAngle);
  const bodyPitch = w * mix(1.4, 3.6, runBlend) * cos(2 * cycleAngle - 0.4);
  const bodyOrigin = [0, rig.bodyY + bobY - airY];

  const tf = {
    body: [...bodyOrigin, bodyPitch],
  };

  for (const leg of legDefs) {
    const legLen = leg.uLen + leg.lLen;
    const stanceFrac = mix(0.62, 0.48, runBlend);
    const u = ((cycles + leg.ph) % 1 + 1) % 1;
    const maxReach = min(legLen * mix(0.28, 0.38, runBlend), 72);
    const liftAmp = min(legLen * mix(0.16, 0.26, runBlend), 44);

    const hipWorld = [leg.hip[0] + leg.ox, leg.hip[1] + bobY - airY];
    let pawDx = 0;
    let lift = 0;
    if (w > 1e-4) {
      if (u < stanceFrac) {
        const su = u / stanceFrac;
        pawDx = w * mix(maxReach, -maxReach, su);
      } else {
        const sw = (u - stanceFrac) / (1 - stanceFrac);
        pawDx = w * mix(-maxReach, maxReach, smooth(sw));
        lift = w * liftAmp * sin(PI * sw) ** 2;
      }
    }
    if (airArc > 0.01) {
      const sign = leg.key.includes('Front') ? 1 : -1;
      pawDx = mix(pawDx, sign * maxReach * 0.8, airArc);
      lift = mix(lift, liftAmp * 1.1, airArc);
    }

    const clampedDx = clamp(pawDx, -(legLen - 6), legLen - 6);
    const targetY = -pawBottom - lift - airY;
    const dy = targetY - hipWorld[1];
    const dist = sqrt(clampedDx * clampedDx + dy * dy);
    const maxReachSafe = legLen - 1.5;
    let pawX = hipWorld[0] + clampedDx;
    let pawY = targetY;
    if (dist > maxReachSafe && dist > 1e-4) {
      const ratio = maxReachSafe / dist;
      pawX = hipWorld[0] + clampedDx * ratio;
      pawY = hipWorld[1] + dy * ratio;
    }

    // Use hinge for 2-segment leg IK; flip bend direction for front (elbow) vs hind (knee/hock).
    const joint = leg.bend > 0
      ? hinge(hipWorld[0], hipWorld[1], pawX, pawY, leg.uLen, leg.lLen)
      : hinge(pawX, pawY, hipWorld[0], hipWorld[1], leg.lLen, leg.uLen);

    tf[leg.key + 'Upper'] = [...hipWorld, angle(hipWorld, joint)];
    tf[leg.key + 'Lower'] = [...joint, angle(joint, [pawX, pawY])];
  }

  // Articulated neck & head: supports neckPitch (+ = lower/duck/sniff, - = raise/reach) & headPitch.
  const neckBase = [rig.neckBase[0], rig.neckBase[1] + bobY - airY];
  const requestedPitch = clamp(Number(p.neckPitch) || 0, -40, 85) + w * 2.2 * sin(cycleAngle);
  if (rigAsset.requiresPass && !p.underpass) {
    throw Error('Missing locomotion.underpass');
  }
  const neckPitch = p.underpass
    ? duckAngle(rig, p.underpass, s, distPx, totalPx, requestedPitch)
    : requestedPitch;
  const headPivot = at(neckBase, neckPitch, rig.headOffset);
  const headPitch = clamp(Number(p.headPitch) || 0, -45, 65) + neckPitch * 0.35 + w * 1.5 * cos(cycleAngle);

  const tailBase = [rig.tailBase[0], rig.tailBase[1] + bobY - airY];
  const tailWaveAmp = p.tailWave === undefined ? 1 : Number(p.tailWave);
  const tailDeg = tailWaveAmp * (5 * sin(2 * PI * (t * 1.1) + cycleAngle * 0.5) + w * 4);

  tf.neck = [...neckBase, neckPitch];
  tf.head = [...headPivot, headPitch];
  tf.tail = [...tailBase, tailDeg];

  let spray = '';
  if (rig.trunk) {
    if (!p.splash) {
      throw Error('Missing locomotion.splash for trunk interaction');
    }
    if (t >= p.splash.start && t <= p.splash.release + 1.6 && (distPx < totalPx - .01 || airArc)) {
      throw Error('Finish walking before splash and stay planted through release');
    }
    const attach = at(headPivot, headPitch, rig.trunk.root);
    const neutral = at(at(rig.neckBase, 0, rig.headOffset), 0, rig.trunk.root);
    spray = renderSplash(t, p.splash, rig.trunk, attach, neutral);
  }

  const shadowRx = max(70, abs(rig.frontHip[0] - rig.hindHip[0]) * 0.72) * (1 - 0.2 * airArc);
  const shadowOp = 0.16 * (1 - 0.35 * airArc);
  const parts = QUADRUPED_ORDER.map(k => wrapLayer(layers[k], tf[k])).join('');
  return `<g transform="translate(${fmt(cx)} ${fmt(floorY)}) scale(${fmt(dir * s)} ${fmt(s)})">`
    + `<ellipse cx="0" cy="0" rx="${fmt(shadowRx)}" ry="8" fill="#1e293b" opacity="${fmt(shadowOp)}"/>`
    + `${parts}${spray}</g>`;
}
