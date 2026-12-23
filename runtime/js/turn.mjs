// A stationary half-turn, in the coordinate frame of the incoming run.
// The head leads the shoulder girdle, then the trailing foot closes the step.
import {hinge, mix, smooth} from './stride.mjs';

const {sin, cos, PI, hypot, atan2, abs} = Math;
const deg = PI / 180;
const group = (tr, art) => '<g transform="' + tr + '">' + art + '</g>';
const place = (x, y, a = 0, sx = 1, sy = 1) =>
  'translate(' + x + ' ' + y + ') rotate(' + a + ') scale(' + sx + ' ' + sy + ')';

function limb(art, [x, y], [X, Y], length, facing) {
  return group(place(x, y, atan2(x - X, Y - y) / deg, facing, hypot(X - x, Y - y) / length), art);
}

// The older side-profile drawing format lacks rear views. Match the largest
// coloured shapes on the jacket and hair, never copy arbitrary SVG attributes.
function swatch(art, fallback, dark = false) {
  let best = 0;
  for (const [path] of (art || '').matchAll(/<path\b[^>]*>/gi)) {
    const color = path.match(/\bfill=["'](#[0-9a-f]{6})["']/i)?.[1];
    if (!color || path.length <= best) {
      continue;
    }
    const rgb = color.slice(1).match(/../g).map(c => parseInt(c, 16));
    if (dark && Math.max(...rgb) > 116) {
      continue;
    }
    best = path.length;
    fallback = color;
  }
  return fallback;
}

function backCoat(layers) {
  const outline = swatch(layers.torso, swatch(layers.nearArm, '#424353'));
  const coat = swatch(layers.torso?.replaceAll(outline, 'none'), outline);
  return '<g fill="' + coat + '">' +
    '<path d="M-16-141L-37-128Q-44-121-40-101L-32-58-40 6Q0 19 40 6L32-58 40-101Q44-121 37-128L16-141Z" stroke="#161225" stroke-width="2"/>' +
    '<path d="M-36-116Q0-134 36-116L28-78Q6-92-30-79ZM-29-47Q-25-75 27-68L34 2Q0 13-34 2Z" fill="white" opacity=".14"/>' +
    '<path d="M-37-105Q0-92 37-105M-38 0Q0 11 38 0M-18-133Q0-126 18-133" fill="none" stroke="white" opacity=".24" stroke-width="1.6"/>' +
    '<path d="M-36-90L-21-62-34-75M-34-27L-9-39-34-32M34-5L29-50 19-64 34-56M-18-139L-22-127Q0-114 22-127L18-139Q0-130-18-139" fill="black" opacity=".18"/></g>';
}

function backHair(layers, cover) {
  const hair = swatch(layers.hairBack, swatch(layers.head, '#282124', true), true);
  const edge = mix(-6, 26, cover);
  return '<path fill="' + hair + '" d="M-21-16C-37-58 10-72 22-43Q' +
    edge + '-20 ' + (edge - 6) + '-12Q0 2-21-16Z"/>' +
    '<path d="M-21-24Q-25-51 6-54Q-15-45-21-24M-15-23Q-9-49 14-50Q-3-43-15-23" fill="white" opacity=".075"/>';
}

// Sweep the back panel around the side seam. The profile and zipper
// remain on the outgoing edge until occluded by the rear of the jacket.
function jacket(rig, layers, depth, facing) {
  const extent = 33 + 11 * depth;
  const back = smooth((depth - .08) / .89);
  // The side layer includes its own neck. As the seam rotates, exclude
  // that neck above the collar so it cannot reappear on either shoulder.
  const collar = rig.neck[1] - 28 + 40 * smooth((depth - .23) / .42);
  const side = depth < .23 ? layers.torso :
    '<svg x="-120" y="' + collar + '" width="240" height="260" viewBox="-120 ' +
    collar + ' 240 260" overflow="hidden">' + layers.torso + '</svg>';
  const profile = back >= 1 ? '' : group(
    place(facing * back * 17, 0, 0, facing * (extent - back * 17) / 33), side);
  const panel = back <= .02 ? '' : group(
    place(-facing * extent * (1 - back), 0, 0, extent * back / 40, -rig.neck[1] / 142),
    backCoat(layers));
  return profile + panel;
}

// Rotate the heel and toe around the ankle independently. At 90 degrees
// both contours face the camera. A mirrored profile would jump here.
function pivotShoe(art, ankle, yaw, rig) {
  const yawX = cos(yaw);
  if (abs(yawX) > .98) {
    return group(place(...ankle, 0, Math.sign(yawX)), art);
  }
  const heel = -(abs(rig.heelX ?? -15) - 12) * yawX;
  const toe = ((rig.toeX ?? 39) - 12) * yawX;
  const l = Math.min(heel, toe) - 12;
  const r = Math.max(heel, toe) + 12;
  const left = Math.max(0, -yawX);
  const right = Math.max(0, yawX);
  const fabric = swatch(art, '#2d3548', true);
  const outline = 'M' + l + ' 10Q' + l + ' ' + (-5 + 14 * left) + ' -9 -7Q0 -4 9 -7Q'
    + r + ' ' + (-5 + 14 * right) + ' ' + r + ' 10L' + r + ' 14Q0 18 ' + l + ' 14Z';
  const sole = 'M' + l + ' 10Q0 13 ' + r + ' 10V15Q0 18 ' + l + ' 15Z';
  // Preserve the drawn laces and sole along the visible side of the shoe.
  const detail = smooth((abs(yawX) - .28) / .7);
  const side = group(place(...ankle, 0, Math.sign(yawX) * (.48 + .52 * abs(yawX))),
    '<g opacity="' + detail + '">' + art + '</g>');
  return group(place(...ankle, 0, 1, (rig.shoeBottom ?? 17) / 17),
    '<path d="M-7-16H7V4H-7Z" fill="#c18a70"/>'
    + '<path d="' + outline + '" fill="' + fabric + '" stroke="#1c2031" stroke-width="1.5"/>'
    + '<path d="M-9-4Q0 1 9-4L8 7H-8Z" fill="white" opacity=".14"/>'
    + '<path d="M-5 1L' + (5 + toe * .5) + ' 6" fill="none" stroke="#97a4b7" stroke-width="2"/>'
    + '<path d="' + sole + '" fill="#d8dbdf" stroke="#434a59" stroke-width=".8"/>') + side;
}

// Curve the ponytail from a continuous root to a delayed tip. Its width
// stays positive as it crosses the centre of the back.
function ponytail(layers, turn, x, y) {
  if (!layers.hairBack) {
    return '';
  }
  const trail = cos(PI * smooth((turn - .27) / .65));
  const tip = -18 * trail;
  const mid = -10 * cos(PI * smooth((turn - .18) / .66));
  const dark = swatch(layers.hairBack, '#211c21', true);
  return group(place(x, y),
    '<path d="M-3-3Q' + (mid - 10) + ' 7 ' + (mid - 7) + ' 29T' + (tip - 6) + ' 58L' +
    tip + ' 70Q' + (tip + 10) + ' 59 ' + (mid + 7) + ' 32Q' + (mid + 9) + ' 10 3-3Z" fill="' + dark + '"/>'
    + '<path d="M-2 3Q' + (mid - 6) + ' 13 ' + (mid - 3) + ' 31T' + (tip - 2)
    + ' 59" fill="none" stroke="white" opacity=".115" stroke-width="3"/>'
    + '<path d="M-6 0H6" stroke="#67426e" stroke-width="3"/>');
}

export function pivot(asset, turn, direction, cx, floorY, scale) {
  const {rig, layers} = asset;
  const facing = turn < .5 ? 1 : -1;
  const incoming = facing * direction;
  const phase = (a, b) => smooth((turn - a) / (b - a));
  const yaw = PI * phase(.07, .93);
  const depth = sin(yaw);
  const cross = cos(yaw);
  const shift = 6 * sin(2 * PI * turn) - 8 * depth;
  const base = -(rig.shoeBottom ?? 17);
  const pelvis = base - rig.thigh - rig.shin + 3 + 12 * sin(PI * turn) ** 2;
  const lean = -5 * sin(2 * PI * turn);
  const arm = {};
  const leg = {};
  for (const slot of [-1, 1]) {
    const leading = slot > 0;
    const side = slot * facing > 0 ? 'near' : 'far';
    const hip = [shift + slot * mix(-2.2, 17, depth), pelvis];
    const open = phase(.02, .37) - phase(.66, .98);
    const lift = leading ? 0 : 15 * sin(PI * open);
    const ankle = [leading ? 10 : -10 - 26 * open, base - lift];
    const knee = hinge(...hip, ...ankle, rig.thigh, rig.shin, facing);
    // Project the bent knee into the image plane as the runner turns away.
    knee[0] = mix((hip[0] + ankle[0]) / 2, knee[0], abs(cross));
    const toe = PI * (leading ? phase(.25, .89) : phase(.01, .61));
    leg[side] = limb(layers[side + 'Thigh'], hip, knee, rig.thigh, facing)
      + pivotShoe(layers[side + 'Shoe'], ankle, toe, rig)
      + limb(layers[side + 'Shin'], knee, ankle, rig.shin, facing);

    const sx = shift + rig.shoulder[0] * cross + slot * mix(-3, 36, depth) - rig.shoulder[1] * sin(lean * deg);
    const sy = pelvis + rig.shoulder[1] + slot * 4 * depth;
    const upper = (5 * cross - slot * 22 * depth) * deg;
    const lower = (-5 * cross - slot * 12 * depth) * deg;
    const elbow = [sx - rig.upperArm * sin(upper), sy + rig.upperArm * cos(upper)];
    arm[side] = group(place(sx, sy, upper / deg, facing), layers[side + 'Arm'])
      + group(place(...elbow, lower / deg, facing, 1 - .12 * depth ** 2), layers[side + 'Sleeve']);
  }

  const torso = group(place(shift, pelvis, lean), jacket(rig, layers, depth, facing));
  const gaze = PI * phase(.01, .81);
  const look = cos(gaze) >= 0 ? 1 : -1;
  const headX = shift + rig.neck[0] * cos(gaze) - rig.neck[1] * sin(lean * deg);
  const headY = pelvis + rig.neck[1];
  const cover = smooth(sin(gaze) * 1.15);
  const head = group(place(headX, headY, 0, look),
    (cover > .95 ? '' : group('scale(' + (1 - .19 * cover) + ' 1)', layers.head))
    + (cover > .01 ? backHair(layers, cover) : ''));
  const skin = swatch(layers.head, '#bf866c');
  const nape = depth > .23 ? group(place(headX, headY),
    '<path d="M-10-20H10L12 14H-12Z" fill="' + skin + '"/>') : '';
  const tailYaw = cos(PI * phase(.09, .95));
  const tie = headX + rig.hairTie[0] * tailYaw;
  const y = headY + rig.hairTie[1];
  const hair = abs(tailYaw) < .98
    ? head + ponytail(layers, turn, tie, y)
    : group(place(tie, y, 0, Math.sign(tailYaw)), layers.hairBack) + head;
  return group(place(cx, floorY, 0, incoming * scale, scale),
    '<ellipse rx="58" ry="8" fill="#1e293b" opacity=".18"/>'
    + arm.far + leg.far + leg.near + nape + torso + hair + arm.near);
}
