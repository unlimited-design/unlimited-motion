import {test} from 'node:test';
import assert from 'node:assert/strict';
import {printAt,hinge} from '../../runtime/js/stride.mjs';
import {pickup,runner} from '../../runtime/js/walk.mjs';

test('stance fixes paw in world coordinates across camera motion',()=>{
  for (const duty of [.39,.44,.62]) for(const n of [-1,0,1,2]){
    const track=z=>z*246;
    for(let i=0;i<100;i++){
      const f=printAt(n+duty*i/100,track,duty,55);
      assert.equal(f.x,track(n+duty/2));
      assert.equal(f.lift,0);
    }
    assert.ok(printAt(n+(1+duty)/2,track,duty,55).lift>54);
  }
});

test('elbow and stifle bend in opposite directions',()=>{
  for(const sign of [-1,1]){
    const [x,y]=hinge(0,0,0,80,50,50,sign);
    assert.deepEqual([x,y],[sign*30,40]);
  }
});

test('hand reaches stationary handle then follows bag',()=>{
  const config={startX:176,stopX:566,end:1080,start:.08,arrive:2.24,grasp:3.48,
    rise:5.03,depart:5.36,finish:8.16,bagX:643,bagHeight:79,bag:'bag'};
  const scale=345/400;
  for(let i=0;i<199;i++){
    const t=i/24, f=pickup(t,config,scale);
    const handle=f.prop.match(/translate\(([^)]+)\)/)[1].split(',').map(Number);
    if(t<config.grasp){
      assert.ok(Math.abs(176+(f.root+handle[0])*scale-643)<1e-6);
      assert.ok(Math.abs((400-handle[1])*scale-79)<1e-6);
    }else assert.deepEqual(f.grip,handle);
  }
});

test('both passes clear the puddle and turn with no airborne feet',()=>{
  for(const obstacle of [720,1030]){
    for(let d=0;d<1750;d++){
      const f=runner(0,{total:1750,distance:d,turn:0,obstacle},306/400);
      if(Math.abs(d-obstacle)<143)assert.ok(f.airY>50);
      if(Math.abs(d-obstacle)>225)assert.equal(f.airY,0);
    }
    const turn=runner(0,{total:1750,distance:0,turn:.5,obstacle},306/400);
    assert.ok(turn.feet.every(f=>f.y===382));
  }
});

import {locomotion} from '../../runtime/js/walk.mjs';
import {heavyLegs} from '../../runtime/js/stride.mjs';
test('camera pan changes only the root transform',()=>{
  const render=x=>locomotion({},1,x,510,310,{distance:340,total:920,jacket:'#577bad'});
  assert.equal(render(400).slice(40),render(500).slice(40));
  assert.throws(()=>locomotion({},0,0,510,310,{distance:41,total:40}));
});
test('heavy legs plant four soles and tolerate a complete transfer',()=>{
  for(let i=0;i<=100;i++){
    const svg=heavyLegs({origin:0,x:1.7*i,y:120,floor:475,travel:170,progress:i/100,scale:1});
    assert.doesNotMatch(svg,/NaN|Infinity/);
    assert.equal((svg.match(/<ellipse/g)||[]).length,10);
  }
});

import {makeRenderAnimatedSubject} from '../../runtime/js/subject_svg.mjs';
import {checkBoundActor} from '../../runtime/js/walk.mjs';
test('auto binding takes precedence over gesture and explicit legacy walk',()=>{
  const assets={subject:{data_uri:'fixture',auto_stride:{kind:'animal',height:300,
    stride:.2,view:'left',rest:'stand',frames:['first','second']}}};
  const render=makeRenderAnimatedSubject(assets);
  const draw=distance=>render(1,250,400,300,300,{locomotion:{distance,total:240}});
  assert.match(draw(30),/href="second"/);
  assert.match(draw(240),/href="stand"/);
  assert.match(draw(0),/scale\(-1 1\)/);
  assert.throws(()=>render(0,100,100,200,300));
  assert.throws(()=>checkBoundActor(assets,'<svg/>'));
  assert.throws(()=>checkBoundActor(assets,draw(5)+draw(5)));
  checkBoundActor(assets,draw(5));
});
