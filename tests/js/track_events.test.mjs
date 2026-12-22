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
