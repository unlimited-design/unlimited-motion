import assert from 'node:assert/strict';
import test from 'node:test';

import {boundActor, checkBoundActor} from '../../runtime/js/walk.mjs';

const HUMAN_ASSET = {
  auto_stride: {
    kind: 'layered_human',
    stride: 224,
    stride_per_height: 0.56,
    rig: {
      thigh: 96,
      shin: 96,
      upperArm: 65,
      forearm: 65,
      shoulder: [0, -129],
      neck: [3, -142],
      hairTie: [-18, -26],
      shoeBottom: 17,
      toeX: 39,
      heelX: -15,
    },
    layers: {
      farArm: "<rect x='-6' y='0' width='12' height='65' fill='#1d4ed8'/>",
      farSleeve: "<rect x='-5' y='0' width='10' height='65' fill='#1e40af'/>",
      farThigh: "<rect x='-10' y='0' width='20' height='96' fill='#1e293b'/>",
      farShin: "<rect x='-8' y='0' width='16' height='96' fill='#0f172a'/>",
      farShoe: "<rect x='-15' y='0' width='54' height='17' fill='#475569'/>",
      nearThigh: "<rect x='-10' y='0' width='20' height='96' fill='#334155'/>",
      nearShin: "<rect x='-8' y='0' width='16' height='96' fill='#1e293b'/>",
      nearShoe: "<rect x='-15' y='0' width='54' height='17' fill='#64748b'/>",
      hairBack: '',
      torso: "<rect x='-22' y='-142' width='44' height='154' fill='#2563eb'/>",
      head: "<circle cx='0' cy='-32' r='26' fill='#fde68a'/>",
      nearArm: "<rect x='-6' y='0' width='12' height='65' fill='#3b82f6'/>",
      nearSleeve: "<rect x='-5' y='0' width='10' height='65' fill='#60a5fa'/>",
    },
  },
};

const QUADRUPED_ASSET = {
  auto_stride: {
    kind: 'layered_quadruped',
    species: 'giraffe',
    stride: 0.48,
    stride_per_height: 0.48,
    rig: {
      bodyY: -220,
      frontHip: [68, -190],
      hindHip: [-74, -190],
      frontUpper: 95,
      frontLower: 95,
      hindUpper: 95,
      hindLower: 95,
      pawBottom: 12,
      neckBase: [92, -235],
      headOffset: [30, -155],
      tailBase: [-98, -222],
    },
    layers: {
      farFrontUpper: "<rect x='-6' y='0' width='12' height='95' fill='#b45309'/>",
      farFrontLower: "<rect x='-5' y='0' width='10' height='107' fill='#92400e'/>",
      farHindUpper: "<rect x='-7' y='0' width='14' height='95' fill='#b45309'/>",
      farHindLower: "<rect x='-5' y='0' width='10' height='107' fill='#92400e'/>",
      tail: "<path d='M0,0 L-25,40' stroke='#92400e' stroke-width='6'/>",
      body: "<ellipse cx='0' cy='0' rx='105' ry='48' fill='#f59e0b'/>",
      neck: "<path d='M-12,0 L18,-155 L42,-155 L14,0 Z' fill='#f59e0b'/>",
      head: "<ellipse cx='16' cy='-6' rx='26' ry='14' fill='#fbbf24'/>",
      nearFrontUpper: "<rect x='-6' y='0' width='12' height='95' fill='#d97706'/>",
      nearFrontLower: "<rect x='-5' y='0' width='10' height='107' fill='#b45309'/>",
      nearHindUpper: "<rect x='-7' y='0' width='14' height='95' fill='#d97706'/>",
      nearHindLower: "<rect x='-5' y='0' width='10' height='107' fill='#b45309'/>",
    },
  },
};

test('layered_human renders walk, walk->run acceleration, jump, and left direction without NaN', () => {
  for (const opts of [
    {distance: 0, total: 600, direction: 1},
    {distance: 180, total: 600, direction: 1, walkUntil: 260},
    {distance: 420, total: 600, direction: 1, walkUntil: 260},
    {distance: 300, total: 600, direction: -1, flight: 0.5},
    {distance: 600, total: 600, direction: 1},
  ]) {
    const svg = boundActor(HUMAN_ASSET, 2.5, 420, 590, 200, 340, {locomotion: opts});
    assert.ok(svg.includes('data-studio-stride="layered_human"'));
    assert.ok(!svg.includes('NaN') && !svg.includes('undefined'));
    checkBoundActor({subject: HUMAN_ASSET}, svg);
  }
});

test('layered_quadruped renders 4-leg IK and responds to neckPitch (duck vs reach)', () => {
  const duck = boundActor(QUADRUPED_ASSET, 3.0, 520, 590, 260, 340, {
    locomotion: {distance: 220, total: 500, direction: 1, neckPitch: 52, headPitch: 15},
  });
  const reach = boundActor(QUADRUPED_ASSET, 5.0, 520, 590, 260, 340, {
    locomotion: {distance: 500, total: 500, direction: 1, neckPitch: -18, headPitch: -10},
  });
  for (const svg of [duck, reach]) {
    assert.ok(svg.includes('data-studio-stride="layered_quadruped"'));
    assert.ok(!svg.includes('NaN') && !svg.includes('undefined'));
    checkBoundActor({subject: QUADRUPED_ASSET}, svg);
  }
  assert.notEqual(duck, reach);
  assert.ok(duck.includes('rotate(5'));
  assert.ok(reach.includes('rotate(-18'));
});

test('walking holds the support foot in world coordinates through acceleration and stopping', () => {
  const asset = {auto_stride: {...HUMAN_ASSET.auto_stride, layers: {nearShoe: 'near', farShoe: 'far'}}};
  const routes = [[315,690,1], [315,690,-1], [287,567,1], [400,45,-1]];
  for (const steps of [9, 10, 11, 12]) {
    const travel = steps * HUMAN_ASSET.auto_stride.stride_per_height * 315 / 2;
    routes.push([315, travel, 1], [315, travel, -1]);
  }
  for (const [height, total, direction] of routes) {
    const contacts = {};
    let airborne = 0;
    for (let frame = 0; frame <= 600; frame++) {
      const distance = total * (1 - Math.cos(Math.PI * frame / 600)) / 2;
      const cx = 800 + direction * distance;
      const svg = boundActor(asset, frame / 60, cx, 520, 210, height,
        {locomotion: {distance, total, direction}});
      const scale = Number(svg.match(/scale\(([-.\d]+)/)[1]);
      const feet = [...svg.matchAll(/translate\(([-.\d]+) ([-.\d]+)\) rotate\([^)]+\)">(near|far)</g)];
      assert.equal(feet.length, 2);
      let planted = 0;
      for (const [, x, y, side] of feet) {
        if (Number(y) > -17.05) {
          const world = cx + scale * Number(x);
          contacts[side] ??= world;
          assert.ok(Math.abs(contacts[side] - world) < 0.22, side + ' drift at frame ' + frame);
          planted++;
        } else {
          delete contacts[side];
          airborne++;
        }
      }
      assert.ok(planted >= 1);
      if (frame === 600 || frame === 0) assert.equal(planted, 2);
    }
    assert.ok(airborne > 0);
  }
});

test('HUM-01 short strides reduce arm swing and vertical travel while preserving support', () => {
  const asset = {auto_stride: {...HUMAN_ASSET.auto_stride, stride_per_height: 138 / 315, relaxed_walk: true,
    layers: {nearShoe: 'near', farShoe: 'far', nearArm: 'arm', torso: 'body'}}};
  const angles = [], heights = [], contacts = {};
  for (let frame = 0; frame <= 480; frame++) {
    const distance = 690 * frame / 480;
    const svg = boundActor(asset, frame / 60, distance, 520, 210, 315,
      {locomotion: {distance, total: 690, direction: 1}});
    let support = 0;
    for (const [,x,y,angle,part] of svg.matchAll(/translate\(([-.\d]+) ([-.\d]+)\) rotate\(([-.\d]+)\)">(near|far|arm|body)</g)) {
      if (part === 'arm') angles.push(+angle);
      else if (part === 'body') heights.push(+y);
      else if (+y > -17.05) {
        const world = distance + x * 315 / 400;
        contacts[part] ??= world;
        assert.ok(Math.abs(world - contacts[part]) < 0.22);
        support++;
      } else delete contacts[part];
    }
    assert.ok(support >= 1);
    if (frame === 480) assert.equal(support, 2);
  }
  const range = values => Math.max(...values) - Math.min(...values);
  assert.ok(range(angles) > 36 && range(angles) < 41);
  assert.ok(range(heights) > 4 && range(heights) < 8);
});
