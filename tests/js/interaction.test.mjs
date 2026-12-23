import test from 'node:test';
import {runInNewContext} from 'node:vm';
import assert from 'node:assert/strict';
import {boundActor, checkBoundActor} from '../../runtime/js/walk.mjs';
import {auditTransfer, readTransfer} from '../../runtime/js/track_audit.mjs';

const subject = {auto_stride: {
  kind: 'layered_human', requiresGrip: true,
  rig: {thigh: 95, shin: 93, upperArm: 63, forearm: 66, shoulder: [0,-127],
    neck: [3,-142], hairTie: [-18,-26], shoeBottom: 17},
  layers: {nearSleeve: 'open', nearGrip: 'closed', nearShoe: 'shoeA', farShoe: 'shoeB'},
}};

// A box is picked up at ground level and later set on a low platform.
function plan(k) {
  return {svg: `<rect x="-20" y="-3" width="40" height="${65*k+3}"/>`, bottom: 65*k, radius: 20,
    pick: {at: 150, offset: 91*k, start: 1, touch: 2, lift: 2.25, end: 3},
    place: {at: 450, offset: 82*k, surface: 75*k, start: 5, touch: 6, release: 6.25, end: 7}};
}

function frame(t, distance, dir, k, interaction = plan(k)) {
  const x = 640 + dir * distance - 31*t;
  const locomotion = {distance, total: 600, direction: dir, interaction};
  return boundActor(subject, t, x, 540, 200*k, 400*k, {locomotion});
}

test('transfer plants the feet and keeps one object attached, across actor scales and directions', () => {
  for (const k of [.6, 1, 1.25]) for (const dir of [1,-1]) {
    for (let i = 0; i <= 240; i++) {
      const t = i / 30;
      const d = 150 * (Math.min(1,t) + Math.max(0,Math.min(2,t-3)) + Math.max(0,t-7));
      const svg = frame(t, d, dir, k);
      checkBoundActor({subject}, svg);
      assert.equal(svg.match(/<rect /g).length, 1);
      const [x, y] = svg.match(/data-transfer="[^"]+"[^>]*translate\(([^)]+)/)[1].split(' ').map(Number);
      if (t <= 2.25 || t >= 6) {
        const origin = 640 + dir * d - 31*t;
        const target = t <= 2.25 ? 150+91*k : 450+82*k;
        assert.ok(Math.abs(origin + x*k*dir + 31*t - (640+dir*target)) < .001);
        assert.ok(Math.abs(y*k + (t <= 2.25 ? 65 : 140)*k) < .001);
      }
      if (t >= 2 && t <= 6.25) {
        // Compare independent SVG transforms, including layer rounding.
        const [, ax, ay, deg, palm] = svg.match(/translate\(([-.\d]+) ([-.\d]+)\) rotate\(([-.\d]+)\)"><g data-palm="([.\d]+)"/);
        const a = Number(deg)*Math.PI/180;
        assert.ok(Math.hypot(x-(+ax-palm*Math.sin(a)), y-(+ay+palm*Math.cos(a))) * k < .03);
      }
      if (t >= 2.25 && t <= 6) assert.match(svg, /closed/);
      if ((t >= 1 && t <= 3) || (t >= 5 && t <= 7)) {
        assert.match(svg, /translate\(10.00 -17.00\) rotate\(0.00\)">shoeA/);
        assert.match(svg, /translate\(-10.00 -17.00\) rotate\(0.00\)">shoeB/);
      }
    }
  }
});

test('reject unreachable, skipped contact, moving during pickup and missing prop', () => {
  const p = plan(1);
  assert.throws(() => frame(1.8, 155, 1, 1), /freeze/);
  assert.throws(() => frame(2, 150, 1, 1, {...p, pick: {...p.pick, offset: 500}}), /unreachable/);
  assert.throws(() => frame(2, 150, 1, 1, {...p, pick: {...p.pick, lift: 2}}), /invalid stop/);
  assert.throws(() => checkBoundActor({subject}, '<g data-studio-stride="layered_human"/>'), /interaction/);
});

test('one detached or unpainted frame fails even when all other samples agree', () => {
  const frames = ['rest', 'grasp', 'held', 'held'].map((phase,t) => ({t, transfer:
    {phase, plan:'a', onPalm:true, onHandle:true, bottomError:0, gap:.01, clearance:t === 3 ? 60 : 0}}));
  assert.deepEqual(auditTransfer(frames).errors, []);
  for (const patch of [{gap:5}, {onHandle:false}, {onPalm:false}, {plan:'b'}, {phase:'placed'}]) {
    const sample = structuredClone(frames);
    Object.assign(sample[2].transfer, patch);
    assert.ok(auditTransfer(sample).errors.length > 0);
  }
});

test('transfer checks both stroke and fill with SVGPoint in the element coordinate system', () => {
  class SVGPoint {}
  class DOMPoint {
    constructor(x = 0, y = 0) { this.x = x; this.y = y; }
    matrixTransform({dx, dy}) { return new DOMPoint(this.x + dx, this.y + dy); }
  }
  const calls = [];
  function hit(kind, point) {
    assert.ok(point instanceof SVGPoint, 'legacy SVG hit testing requires SVGPoint');
    calls.push([kind, point.x, point.y]);
    return true;
  }
  function group(stroke) {
    const child = {
      closest: () => null, stroke,
      getScreenCTM: () => ({inverse: () => ({dx: -2, dy: -1})}),
      isPointInStroke: p => hit('stroke', p),
      isPointInFill: p => hit('fill', p),
    };
    return {
      querySelectorAll: () => [child], dataset: {palm: '4', bottom: '8', clearance: '5'},
      getScreenCTM: () => ({dx: 7, dy: stroke ? 8 : 4}),
      getBoundingClientRect: () => ({bottom: 16}),
    };
  }
  const svg = {
    createSVGPoint: () => new SVGPoint(),
    querySelector: selector => group(selector === '[data-transfer]'),
  };
  const getComputedStyle = el => ({
    visibility: 'visible', display: 'inline', opacity: '1', fillOpacity: '1', strokeOpacity: '1',
    fill: el.stroke ? 'none' : 'black', stroke: el.stroke ? 'black' : 'none',
  });
  const result = runInNewContext('(' + readTransfer.toString() + ')(svg)', {svg, DOMPoint, getComputedStyle});
  assert.equal(result.gap, 0);
  assert.deepEqual(calls, [['stroke', 5, 7], ['fill', 5, 7]]);
});
