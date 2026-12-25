import test from 'node:test';
import assert from 'node:assert/strict';
import {waveAngles} from '../../runtime/js/standing_wave.mjs';
import {boundActor, checkBoundActor} from '../../runtime/js/walk.mjs';

test('stationary wave has exact cycles, returns to rest and uses a single photo', () => {
  for (const count of [1,2,3]) {
    const rig = {kind:'standing_wave', duration:8, count, left:count===1,
      w:140,h:400,sx:30,sy:90,ex:18,ey:151,radius:10,edge:[[25,170],[24,230]]};
    const subject = {auto_stride:rig, data_uri:'SOURCE'};
    for (const t of [0, 0.7, 7.8, 8]) assert.ok(waveAngles(rig,t).every(a => Math.abs(a) < 1e-10));
    const samples = Array.from({length:801}, (_, i) => waveAngles(rig,i/100)[1]);
    assert.equal(samples.filter((v,i) => v>138 && samples[i-1]<=138).length,count);
    for (const t of [0,2,3,4,5,6,7,8]) {
      const svg = boundActor(subject,t,640,550,140,400,{locomotion:{distance:0,total:1}});
      checkBoundActor({subject},svg);
      assert.equal(svg.match(/SOURCE/g).length,1);
      assert.doesNotMatch(svg, /NaN|Infinity|undefined/);
    }
  }
});

test('wrist follows the forearm with a delay and returns to rest', () => {
  const rig = {kind:'standing_wave', duration:8, count:2, left:false, w:140, h:400,
    sx:30, sy:90, ex:18, ey:151, radius:10, er:12, wx:15, wy:198, wr:9, edge:[[25,170],[24,230]]};
  const subject = {auto_stride:rig, data_uri:'SOURCE'};
  const [shoulder, fore, wrist] = waveAngles(rig, 8*.56);
  assert.ok(Math.abs(fore-122) < 1e-6 && Math.abs(wrist)>2 && Math.abs(shoulder-44)<1e-6);
  const pose = t => boundActor(subject,t,640,550,140,400,{locomotion:{distance:0,total:1}});
  assert.match(pose(4), /waveFold/);
  assert.match(pose(4), /waveHand/);
  assert.equal(pose(0), pose(8));
});
