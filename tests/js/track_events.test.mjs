import test from 'node:test';
import assert from 'node:assert/strict';
import {auditTracks} from '../../runtime/js/track_audit.mjs';

function run(event, data) {
  const frames = data.map((items, i) => ({t: i / 10, items}));
  return auditTracks({roles: {}, contacts: [], interactions: [event]}, frames);
}
const box = (motion, y, x = 100) => ({motion, x, y, w: 50, h: 20});

test('a rebound requires both clearance and a painted contact frame above the support', () => {
  const trajectory = (ys, x) => run('bounce', ys.map(y => [box('ball', y, x), box('ground', 100)]));
  assert.equal(trajectory([40, 75, 80, 65]).tracks.events.bounce, 0.2);
  assert.ok(trajectory([40, 78, 60]).errors.length); // two pixel miss
  assert.ok(trajectory([40, 80, 82, 60]).errors.length); // penetration
  assert.ok(trajectory([40, 80, 80]).errors.length); // no rebound
  assert.ok(trajectory([40, 80, 60], 140).errors.length); // beside the ledge
});

test('both suspended loads land on their targets before withdrawal and remain there', () => {
  const balanced = Array.from({length: 12}, (_, i) => [1, 2].flatMap(n => [
    box('load' + n, i < 5 ? 40 : 80), box('pad' + n, 100),
    box('hook' + n, i < 5 ? 20 : i < 7 ? 60 : 30),
  ]));
  assert.deepEqual(run('unhook', balanced).errors, []);
  const caught = structuredClone(balanced);
  for (const items of caught.slice(7)) items[5].y = 60;
  assert.equal(run('unhook', caught).errors.length, 1);
  const early = structuredClone(balanced);
  for (const items of early.slice(5)) items[2].y = 20;
  assert.equal(run('unhook', early).errors.length, 1);
  const drift = structuredClone(balanced);
  drift.at(-1)[0].y -= 2;
  assert.equal(run('unhook', drift).errors.length, 1);
});

test('passing needs painted overlap in depth order, wheel rotation, separation and rest', () => {
  const cars = Array.from({length: 16}, (_, i) => {
    const step = Math.min(i, 10);
    return ['far', 'near'].flatMap((side, j) => {
      const x = j ? 220 - 8 * step : 140 + 8 * step;
      return [box(side + 'Cart', 95 + 10 * j, x), {...box(side + 'Wheel', 110, x), angle: step}];
    });
  });
  const ok = run('passing', cars);
  assert.deepEqual(ok.errors, []);
  assert.equal(ok.tracks.events.passing.finalGapPx, 30);
  for (const change of [
    rows => rows[5].reverse(),
    rows => rows[5].push(rows[5][0]),
    rows => rows.forEach(r => { r[3].angle = 0; }),
    rows => rows.forEach(r => { r[2].y = 160; }),
    rows => rows.forEach((r, i) => { r[2].y = i ? 160 : 100; r[2].x = i ? r[2].x : r[0].x; }),
    rows => { rows.at(-1)[0].x -= 50; },
    rows => { rows.at(-2)[0].x += 8; },
    rows => rows.at(-1).splice(0, 1),
  ]) {
    const rows = structuredClone(cars);
    change(rows);
    assert.ok(run('passing', rows).errors.length);
  }
});

test('two departures need a head start and a moving wake behind each boat', () => {
  const boats = (delay, sign = 1) => Array.from({length: 30}, (_, i) =>
    [1, 2].flatMap(n => {
      const step = Math.max(0, i - (n - 1) * delay);
      const x = 300 + sign * step * 5;
      const y = n * 80;
      return [box('hull' + n, y, x), {...box('wake' + n, y, x - sign * 35), w: 20}];
    }));
  for (const sign of [1, -1]) {
    const ok = run('departure', boats(6, sign));
    assert.deepEqual(ok.errors, []);
    assert.deepEqual(ok.tracks.events.departure, [0.1, 0.7]);
    const splash = boats(6, sign);
    for (const r of splash) {
      r[1].w = 70;
      r[1].x = r[0].x - sign * 10;
    }
    assert.deepEqual(run('departure', splash).errors, []);
  }
  assert.ok(run('departure', boats(0)).errors.length);
  for (const change of [
    r => r.pop(),
    r => { r[3].x = 320; },
    r => { r[1].x += 60; },
    r => { r[1].x -= 60; },
    r => { r[1].w = 300; },
    r => { r[1].y += 60; },
    r => { r[2].x = 300; },
  ]) {
    const rows = boats(6);
    rows.forEach(change);
    assert.ok(run('departure', rows).errors.length);
  }
});

test('gift is jointly held then released within reach', () => {
  const frame = (giver, receiver) => [
    box('giverFace', 100, 70), box('receiverFace', 100, 130),
    {...box('giverPalm', 130, giver), w:20}, {...box('receiverPalm', 130, receiver), w:20},
    {...box('gift', 126), w:10}
  ];
  const pass = [frame(94,130), frame(94,108), frame(70,108)];
  assert.deepEqual(run('gift', pass).errors, []);
  assert.ok(run('gift', pass.slice(0,2)).errors.length);
  assert.ok(run('gift', [frame(144,108), ...pass]).errors.length);
  assert.ok(run('gift', [pass[0], pass[2]]).errors.length);
});

test('impact precedes surface contact, rings cannot start early or late', () => {
  const frame = (head, y, rings = false) => [
    box('prong', y), box('mallet', 50, head), box('waterline', 120),
    ...(rings ? [box('ripples',120)] : [])
  ];
  const strike = frame(50,50), wet = frame(0,110,true), dry = frame(0,110);
  const result = run('strike', [strike, wet]);
  assert.deepEqual(result.errors, []);
  assert.equal(result.tracks.events.strike.wet, 0.1);
  for (const bad of [[frame(45,50),wet], [strike,dry,wet], [frame(50,50,true),wet], [wet,strike]]) {
    assert.ok(run('strike',bad).errors.length);
  }
});

test('open branches cannot retain fading currents and live branches stay powered', () => {
  const both = name => [box(name+'Light',30), box(name+'Flow',60)];
  const live = both('live'), first = [...live, ...both('series'), ...both('branch')];
  assert.deepEqual(run('branches',[first, [...live,...both('branch')],live]).errors,[]);
  assert.ok(run('branches',[first, [...live,box('branchFlow',60)],live]).errors.length);
  assert.ok(run('branches',[first, []]).errors.length);
  assert.ok(run('branches',[first, first]).errors.length);
});
