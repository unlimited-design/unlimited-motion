import {test} from 'node:test';
import assert from 'node:assert/strict';
import {shotClient} from '../../runtime/js/shot_client.mjs';

test('restricted worker preserves shared coordinates and frame order', async () => {
  const worker = shotClient(
    'function renderShot(t,c){return "<svg>"+c.sharedBase()+":"+t+":"+typeof process+"</svg>"}',
    'const SHARED_COORDS={x:3}; function renderSharedBase(ctx){return ctx.sharedCoords.x}', {});
  try {
    assert.deepEqual(await Promise.all([worker.render(0),worker.render(1)]),
                     ['<svg>3:0:undefined</svg>','<svg>3:1:undefined</svg>']);
  } finally { worker.close(); }
});

test('worker rejects active markup', async () => {
  const worker = shotClient('function renderShot(){return "<svg><script/></svg>"}',null,{});
  try { await assert.rejects(worker.render(0),/Unsupported active SVG/); }
  finally { worker.close(); }
});
