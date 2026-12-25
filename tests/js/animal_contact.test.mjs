import test from 'node:test';
import assert from 'node:assert/strict';
import {duckAngle, splashPose, renderSplash} from '../../runtime/js/animal_contact.mjs';
import {tigerPose, tigerBody} from '../../runtime/js/tiger.mjs';
import {boundActor} from '../../runtime/js/walk.mjs';

const cue = {start: 3, touch: 4, lift: 4.4, release: 5.3};
const root = [240, -285];
test('trunk follows the head but water and emission use fixed world-space anchors', () => {
  const pose = (t) => splashPose(t, cue, [226 + 6 * Math.sin(t), -290], root);
  assert.ok(pose(3).tip[1] < -20);
  for (const t of [4, 4.12, 4.4]) assert.deepEqual(pose(t).tip, pose(t).contact);
  for (let i = 0; i < 7; i++) {
    const p = pose(cue.release + 0.032 * i);
    assert.deepEqual(p.tip, p.launch);
    assert.ok(p.tip[1] < -80);
  }
  assert.throws(() => poseWithInvalidCue(), /ordered/);
  function poseWithInvalidCue() {
    splashPose(2, {...cue, lift: 3}, root, root);
  }
  for (let i = 0; i <= 180; i++) {
    const svg = renderSplash(i / 24, cue, {radius: 22, color: '#725c51'}, root, root);
    assert.doesNotMatch(svg, /NaN|undefined|Infinity/);
    if (i / 24 < 5.3 || i / 24 > 6.9) assert.doesNotMatch(svg, /#41b9ce/);
  }
});
test('neck clears the whole underpass before straightening, independent of scale', () => {
  const rig = {neckBase: [43, -213], headOffset: [43, -159], crown: 38};
  for (const s of [0.5, 1, 1.25]) {
    const pass = {entry: 430 * s, exit: 555 * s, gap: 282 * s};
    let previous = 0;
    for (let x = 0; x <= 680; x++) {
      const pitch = duckAngle(rig, pass, s, x * s, 680 * s, 0);
      assert.ok(Math.abs(previous - pitch) < 1.7);
      previous = pitch;
      const a = (pitch * Math.PI) / 180;
      const headX = x + 43 + 43 * Math.cos(a) + 159 * Math.sin(a);
      if (headX + 38 >= 430 && x + 43 - 38 <= 555) {
        assert.ok(213 - 43 * Math.sin(a) + 159 * Math.cos(a) + 38 < 282);
      }
    }
    assert.equal(previous, 0);
    assert.throws(() => duckAngle(rig, {...pass, gap: 100 * s}, s, 0, 680 * s, 0), /raise/);
  }
});
const rig = {
  frontHip: [156, -212],
  hindHip: [-157, -225],
  bodyY: -259,
  neckBase: [173, -291],
  headOffset: [65, -37],
  tailBase: [-207, -326],
};
const asset = {
  kind: 'layered_quadruped',
  whiteTigerLeap: true,
  rig,
  stride_per_height: 0.62,
  layers: {body: '', head: '', neck: '', tail: ''},
};
function params(t, s) {
  return {
    distance: t * 500 * s,
    total: 3000 * s,
    through: true,
    leap: {takeoff: 2, land: 4, landingDistance: 2000 * s, clearance: 162 * s},
  };
}
test('white tiger has supported stance, complete swing phases and fore-first landing', () => {
  for (const s of [0.5, 0.8, 1.2]) {
    const pose = (t) => tigerPose(asset, t, s, params(t, s));
    let front, hind;
    for (let i = 0; i < 144; i++) {
      const t = i / 24;
      const legs = pose(t).legs;
      assert.equal(legs.length, 4);
      for (const leg of legs) {
        assert.ok(leg.y <= 0);
        if (t > 2 && t < 4) assert.ok(leg.y < 0);
        if (t >= 4 && leg.y === 0) {
          if (leg.front) front ??= t;
          else hind ??= t;
        }
        const mid = leg.hx * 0.54 + leg.ankleX * 0.46;
        assert.ok(leg.front ? leg.kx < mid : leg.kx > mid);
      }
      const svg = tigerBody(asset, t, s, params(t, s));
      assert.doesNotMatch(svg, /NaN|undefined|Infinity/);
      // A clipPath union lost the far hind ankle for one frame in Chromium.
      // All four legs must paint the thigh, shank and ankle directly.
      assert.doesNotMatch(svg, /clip-path=/);
      const painted = svg.match(/<g fill="(?:#bcb9b5|url\(#catFur\))">(?:<path d="[^"]+"\/>){3}<\/g>/g);
      assert.equal(painted?.length, 4);
    }
    assert.equal(front, 4);
    assert.ok(hind - front >= 0.12 && hind - front < 0.26);
    const fixed = (t) => pose(t).legs[2].x + params(t, s).distance / s;
    assert.ok(Math.abs(fixed(4) - fixed(4.125)) < 0.001);
    const mirrored = boundActor({auto_stride: asset}, 3, 400, 500, 300, 400 * s, {
      locomotion: {...params(3, s), direction: -1},
    });
    assert.match(mirrored, /scale\(-/);
  }
});
test('bad or missing leap cues fail validation rather than playing an unrelated gait', () => {
  const p = params(1, 1);
  delete p.leap;
  assert.throws(() => boundActor({auto_stride: asset}, 1, 400, 500, 300, 400, {locomotion: p}), /Missing/);
  assert.throws(() => tigerPose(asset, 1, 1, {...p, leap: {takeoff: 2, land: 1}}), /leap requires/);
});

test('leap switches from front fold and hind push to fore reach and hind recovery', () => {
  const pose = t => tigerPose(asset, t, 1, params(t, 1)).legs;
  const start = pose(2.38), end = pose(3.55);
  for (const i of [0, 2]) {
    assert.ok(end[i].x - start[i].x > 75);
    assert.ok(start[i].pitch - end[i].pitch > 32);
  }
  for (const i of [1, 3]) {
    assert.ok(end[i].x - start[i].x > 110);
    assert.ok((end[i].hy - end[i].y) - (start[i].hy - start[i].y) > 12);
  }
  const middle = pose(2.95);
  assert.ok(Math.abs(middle[0].pitch - middle[2].pitch) > 10);
});

test('airborne paws reach and recover independently at the apex', () => {
  const pose = t => tigerPose(asset, t, 1, params(t, 1)).legs;
  const apex = pose(3);
  assert.ok(apex[2].x - apex[0].x > 120);
  assert.ok(apex[0].pitch - apex[2].pitch > 25);
  assert.ok(apex[1].y - apex[3].y > 40);
  for (const i of [1, 3]) {
    assert.ok(pose(3.5)[i].x - pose(2.5)[i].x > 150);
  }
});
