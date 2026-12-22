import assert from 'node:assert/strict';
import test from 'node:test';
import {runRoute} from '../../runtime/js/running.mjs';
import {boundActor} from '../../runtime/js/walk.mjs';

const runner = {auto_stride: {
  kind: 'layered_human', stride_per_height: .56, run: true,
  rig: {thigh: 94, shin: 94, upperArm: 60, forearm: 59, shoulder: [0, -128],
    neck: [3, -142], hairTie: [-20, -35], shoeBottom: 17},
  layers: Object.fromEntries(['nearArm', 'farArm', 'nearShoe', 'farShoe', 'torso',
    'head', 'hairBack', 'farShin', 'nearShin', 'nearThigh', 'farThigh', 'nearSleeve',
    'farSleeve'].map(k => [k, k])),
}};

function frame(distance, params = {}) {
  const locomotion = {distance, total: 1120, ...params};
  return boundActor(runner, 0, 500, 540, 210, 400, {locomotion});
}

function joints(svg) {
  const parts = {};
  for (const [, x, y, a, name] of svg.matchAll(/translate\(([-.\d]+) ([-.\d]+)\) rotate\(([-.\d]+)\)">([A-Za-z]+)</g)) {
    parts[name] = {x: Number(x), y: Number(y), angle: Number(a)};
  }
  return parts;
}

test('fixed footprints, alternating aerial phases and a planted finish at different scales', () => {
  for (const scale of [.61, .84, 1, 1.2]) {
    const prints = new Map();
    const contacts = [];
    let airborne = 0;
    for (let i = 0; i <= 1900; i++) {
      const d = 1133 * (1 - Math.cos(Math.PI * i / 1900)) / 2;
      const route = runRoute(d, 1133, 224 * scale, 68, false);
      for (const near of [false, true]) {
        const {x, lift} = route.foot(near, scale);
        assert.ok(Number.isFinite(x) && lift >= 0);
        if (lift > 1e-6) {
          prints.delete(near);
        } else if (prints.has(near)) {
          assert.ok(Math.abs(prints.get(near) - (d + x * scale)) < .01);
        } else {
          prints.set(near, d + x * scale);
          contacts.push(near);
        }
      }
      if (!prints.size) airborne++;
    }
    assert.ok(airborne > 150);
    assert.ok(contacts.length >= 9);
    for (let j = 1; j < contacts.length; j++) assert.notEqual(contacts[j], contacts[j - 1]);
    assert.equal(prints.size, 2);
    assert.ok(Math.abs(prints.get(true) - 1133 - 10 * scale) < 1e-6);
    assert.ok(Math.abs(prints.get(false) - 1133 + 10 * scale) < 1e-6);
  }
});

test('opposite arm leads each running stride and the cut can stay at speed', () => {
  for (const step of [3.5, 4.5, 5.5, 6.5]) {
    const j = joints(frame(112 * step));
    assert.ok(j.nearShoe.y < -17 && j.farShoe.y < -17);
    assert.equal(j.nearShoe.x > j.farShoe.x, j.nearArm.angle > j.farArm.angle);
    assert.ok(j.torso.angle > 12);
  }
  assert.ok(joints(frame(0, {ready: 1})).torso.angle > 10);
  assert.equal(joints(frame(1120)).torso.angle, 0);
  assert.ok(joints(frame(1120, {through: true})).torso.angle > 12);
});

test('jump can lead with either leg while the shadow stays on the floor', () => {
  for (const lead of ['near', 'far']) {
    const svg = frame(500, {lead, flight: .5});
    assert.match(svg, /translate\(500.00 540.00\).*<ellipse cx="0" cy="0"/);
    const j = joints(svg);
    assert.ok(j.nearShoe.y < -130 && j.farShoe.y < -130);
    assert.equal(j.nearShoe.x > j.farShoe.x, lead === 'near');
    assert.equal(j.nearArm.angle > j.farArm.angle, lead === 'near');
  }
});

test('pivot keeps a common world frame, turns through a rear view and recovers the exit pose', () => {
  for (const incoming of [1, -1]) {
    const samples = new Set();
    for (let i = 1; i < 24; i++) {
      const direction = i < 12 ? incoming : -incoming;
      const svg = frame(i < 12 ? 1120 : 0, {turn: i / 24, direction});
      assert.doesNotMatch(svg, /NaN|undefined|Infinity/);
      assert.ok(svg.includes('translate(500 540) rotate(0) scale(' + incoming + ' 1)'));
      if (i === 12) {
        assert.doesNotMatch(svg, />head</);
        assert.match(svg, /translate\(10 -17\)/);
        assert.ok(Math.abs(Number(svg.match(/translate\(-36 ([-.\d]+)\)/)[1]) + 17) < 1e-6);
      }
      samples.add(svg);
    }
    assert.equal(samples.size, 23);
    assert.equal(frame(0, {direction: -incoming, turn: 1}), frame(0, {direction: -incoming}));
  }
});
