// Untrusted model code only runs inside an offline browser Worker. No Node bindings.
import {launchBrowser} from './cdp.mjs';
import fs from 'node:fs';
import path from 'node:path';
import {spawn, spawnSync} from 'node:child_process';
import {once} from 'node:events';
import {createHash} from 'node:crypto';

const [dir, preset] = process.argv.slice(2);
const file = name => path.join(dir, name);
const source = fs.readFileSync(file('model.js'), 'utf8');
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const painter = preset === 'painter';
const width=1280, height=720, frames=360, fps=30;
const stats={width,height,frames,fps,source:hash(source)};
let stage='program', chrome, ff;

function compute(part, value) {
  const step=spawnSync(process.env.MOTION_PYTHON,['-m','motion.sample',part],
    {input:JSON.stringify(value), encoding:'utf8', timeout:25000, maxBuffer:16*1024*1024});
  if(step.status!==0) throw Error('motion solver failed');
  return JSON.parse(step.stdout);
}

// Installation runs in the empty page, with the source passed as data to a blob Worker.
// Only the trusted page can touch the DOM. The Worker may only return vector strings and numbers.
function install(code) {
  const wrapper=`
    (() => {
      const used=new Set();
      const animation=(()=>{
        ${code}
        return {render,TRACKS,goal:typeof goals==='function'?goals:null};
      })();
      onmessage=({data})=>{
        const [op,index,p]=data;
        if(op==='tracks')return postMessage(animation.TRACKS);
        if(op==='goals')return postMessage(p.map((pose,i)=>animation.goal(i/30,pose)));
        if(op==='used')return postMessage([...used]);
        const out=animation.render(index/30,new Proxy(p,{get(o,k){used.add(k);return o[k]}}));
        if(typeof out!=='string'||out.length>1500000) throw Error('bad frame');
        postMessage(out);
      };
    })();`;
  const url=URL.createObjectURL(new Blob([wrapper],{type:'text/javascript'}));
  const worker=new Worker(url);
  URL.revokeObjectURL(url);
  let rejectActive, error;
  worker.onerror=e=>{error=Error('Worker error at line '+e.lineno);rejectActive?.(error)};
  const ask=(...data)=>new Promise((resolve,reject)=>{
    if(error)return reject(error);
    const id=setTimeout(()=>{worker.terminate();reject(Error('Worker timeout'))},12000);
    rejectActive=err=>{clearTimeout(id);reject(err)};
    worker.onmessage=({data})=>{clearTimeout(id);resolve(data)};
    worker.postMessage(data);
  });
  const image=new Image();
  const surface=document.createElement('canvas');
  surface.width=1280;
  surface.height=720;
  const ctx=surface.getContext('2d',{alpha:false,willReadFrequently:true});
  const parse=new DOMParser();
  const ns='http://www.w3.org/2000/svg';
  window.askMotion=ask;
  window.showFrame=async(i,p)=>{
    const raw=await ask('render',i,p);
    if(typeof raw!=='string'||raw.length>1500000||/<!DOCTYPE|<\?|\b(NaN|Infinity|undefined)\b/i.test(raw))
      throw Error('Invalid SVG value');
    const xml=parse.parseFromString(raw,'image/svg+xml');
    const root=xml.documentElement;
    const nodes=xml.querySelectorAll('*');
    if(root.localName!=='svg'||nodes.length<2||nodes.length>6000)throw Error('Invalid SVG root');
    for(const el of nodes){
      if(el.namespaceURI!==ns||/^(script|foreignObject|image|feImage|style|animate.*|set|a|audio|video|iframe)$/i.test(el.localName))
        throw Error('Only SVG primitives allowed');
      for(const attr of el.attributes){
        if(/^on/i.test(attr.localName) || (['src','href'].includes(attr.localName)&&!attr.value.startsWith('#')) ||
           /url\(\s*(?!#)/i.test(attr.value)) throw Error('Invalid SVG attribute');
      }
    }
    root.setAttribute('width','1280');
    root.setAttribute('height','720');
    const src=URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(root)],{type:'image/svg+xml'}));
    try{
      image.src=src;
      await image.decode();
      ctx.fillStyle='white';
      ctx.fillRect(0,0,1280,720);
      ctx.drawImage(image,0,0,1280,720);
      return {count:nodes.length,png:surface.toDataURL('image/png').split(',')[1]};
    }finally{URL.revokeObjectURL(src)}
  };
  return true;
}

try {
  if(/\b(?:importScripts|import|Worker|XMLHttpRequest|WebSocket|fetch|postMessage|navigator|indexedDB|localStorage|document|window|eval|require|setInterval|setTimeout)\b|\bnew\s+Function\b|\bhttps?:\/\/(?!www\.w3\.org\/)/.test(source))
    throw Error('Unexpected API');
  stage='browser';
  chrome=await launchBrowser({width,height});
  await chrome.send('Network.enable');
  await chrome.send('Network.setBlockedURLs',{urls:['http://*','https://*','ws://*','wss://*','file://*']});
  await chrome.send('Network.emulateNetworkConditions',{offline:true,latency:0,downloadThroughput:0,uploadThroughput:0});
  await chrome.setHtml(`<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy"
    content="default-src 'none'; worker-src blob:; img-src blob:; style-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
    <style>body{margin:0}img{display:block;width:1280px;height:720px}</style><img>`);
  stage='program';
  await chrome.evalJson('('+install.toString()+')('+JSON.stringify(source)+')');
  const tracks=await chrome.evalJson("askMotion('tracks')");
  stage='tracks';
  const names=Object.keys(tracks);
  if(names.length<5||names.length>160||names.some(n=>!/^\w{1,64}$/.test(n)||n==='ik'))throw Error('Invalid tracks');
  const {poses}=compute('sample',tracks);
  stats.tracks=names.length;
  if(painter){
    stage='arm';
    const goals=await chrome.evalJson("askMotion('goals',0,"+JSON.stringify(poses)+")");
    const result=compute('ik',goals);
    stats.ik={maxError:result.max_error,outside:result.outside};
    for(let i=0;i<frames;i++)poses[i].ik=result.poses[i];
  }
  stats.samples=hash(JSON.stringify(poses));
  stage='encode';
  ff=spawn('ffmpeg',['-nostdin','-v','error','-f','image2pipe','-framerate','30','-vcodec','png','-i','-',
    '-an','-vf','scale=out_color_matrix=bt709,format=yuv420p','-colorspace','bt709','-color_primaries','bt709',
    '-color_trc','bt709','-c:v','libx264','-threads','3','-preset','fast','-crf','15','-movflags','+faststart',file('film.mp4')],
    {stdio:['pipe','ignore','inherit']});
  const closed=once(ff,'close');
  const distinct=new Set();
  let maxNodes=0;
  for(let i=0;i<frames;i++){
    stage='svg';
    const frame=await chrome.evalJson('showFrame('+i+','+JSON.stringify(poses[i])+')');
    maxNodes=Math.max(maxNodes,frame.count);
    const png=Buffer.from(frame.png,'base64');
    if(i%10===0)distinct.add(hash(png));
    stage='encode';
    if(!ff.stdin.write(png))await once(ff.stdin,'drain');
    if(i%12===11)fs.writeFileSync(file('frames'),String(i+1));
  }
  ff.stdin.end();
  if((await closed)[0]!==0)throw Error('ffmpeg failed');
  stage='motion';
  const used=await chrome.evalJson("askMotion('used')");
  stats.used=names.filter(name=>used.includes(name)).length;
  stats.maxNodes=maxNodes;
  stats.distinctSamples=distinct.size;
  if(stats.used<2||distinct.size<3||(painter&&!used.includes('ik')))throw Error('No motion');
  fs.writeFileSync(file('render.json'),JSON.stringify(stats));
} catch(err) {
  console.error('failed:'+stage, String(err).slice(0,260));
  process.exitCode=1;
} finally {
  if(ff && ff.exitCode===null)ff.kill();
  if(chrome){await chrome.close();chrome.proc.stderr.destroy()}
}
