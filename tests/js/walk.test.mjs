import test from 'node:test';
import assert from 'node:assert/strict';
import {gait, plantedStep} from '../../runtime/js/walk.mjs';
import {makeRenderAnimatedSubject} from '../../runtime/js/subject_svg.mjs';

test('HUM-01 foot plants, alternating swing and deceleration',()=>{
  const d=645*400/343, sample=t=>gait(t,d,.32,4.586);
  // Smoothstep peak derivative is 1.5. Last full stride adds 10 units.
  const maxDelta=1.5*(2*d/8+10)/(.89*(4586-320)/9);
  let prev=sample(0);
  const peaks=[0,0];
  for(let i=1;i<=6200;i++) {
    const frame=sample(i/1000);
    assert.ok(frame.root>=prev.root && frame.root-prev.root<.21);
    frame.feet.forEach((f,k)=>{
      if(!f.swing) {
        assert.equal(f.y,382);
        assert.equal(f.x,prev.feet[k].x);
      }
      peaks[k]=Math.max(peaks[k],382-f.y);
      assert.ok(Math.abs(f.x-prev.feet[k].x)<=maxDelta);
    });
    prev=frame;
  }
  assert.ok(peaks.every(h=>h>20));
  assert.equal(prev.root,d);
  assert.deepEqual(prev,sample(4.6));
  assert.ok(prev.hip<203);
});
test('walk branch precedes stationary image overlay, both directions',()=>{
  const render=makeRenderAnimatedSubject({subject:{data_uri:'data:image/png;base64,AA=='}});
  for(const toX of [0,800]) {
    const svg=render(1,400,100,220,350,{walk:{toX,start:.2,stop:3}});
    assert.match(svg,/<path/);
    assert.doesNotMatch(svg,/NaN|Infinity/);
  }
});

test('finite stride keeps each supporting foot fixed through deceleration',()=>{
  for(const total of [642,770/.89,903]) for(const side of [0,1]) {
    let previous, swings=0;
    for(let i=0;i<=2400;i++) {
      const foot=plantedStep(total*i/2400,total,195.23,side);
      if(foot.plant && previous?.plant) assert.ok(Math.abs(foot.x-previous.x)<1e-6);
      if(foot.plant && previous && !previous.plant) swings++;
      if(i===0 || i===2400) {
        assert.equal(foot.plant,true);
        assert.ok(Math.abs(foot.x-(i ? total : 0)-(side ? -10 : 10))<1e-6);
      }
      previous=foot;
    }
    assert.ok(swings>=2);
  }
});
