// All drawing code is fixed. Model output is limited to shot names and canvas text.
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {boundActor, checkBoundActor} from './walk.mjs';
import {launchBrowser} from './cdp.mjs';

async function install({asset, timeline}) {
  const W = 1280, H = 720;
  const canvas = document.querySelector('canvas');
  const ctx = canvas.getContext('2d', {alpha: false});
  const img = new Image();
  const samples = [];
  const low = document.createElement('canvas');
  const ink = '#102e36', jade = '#007569', gold = '#ffbf36', paper = '#fff9e9';
  const {focus: f, patch, pixels} = asset || {};
  if (asset) {
    img.src = asset.src;
    await img.decode();
    low.width = Math.max(1, Math.round(104 * img.width / Math.max(img.width, img.height)));
    low.height = Math.max(1, Math.round(104 * img.height / Math.max(img.width, img.height)));
    const c = low.getContext('2d');
    c.imageSmoothingQuality = 'high';
    c.drawImage(img, 0, 0, low.width, low.height);
    // A low-resolution study of the focal area, separate from the native pixel patch.
    const probe = document.createElement('canvas');
    probe.width=17; probe.height=9;
    const sampler = probe.getContext('2d');
    sampler.imageSmoothingQuality='high';
    const pitch = Math.min(f.radius*.39,img.width/17,img.height/9);
    const x = Math.max(0,Math.min(img.width-17*pitch,f.x-8.5*pitch));
    const y = Math.max(0,Math.min(img.height-9*pitch,f.y-4.5*pitch));
    sampler.drawImage(img,x,y,17*pitch,9*pitch,0,0,17,9);
    const rgba = sampler.getImageData(0,0,17,9).data;
    for(let i=0;i<rgba.length;i+=4) samples.push('rgb('+rgba.slice(i,i+3).join(',')+')');
  }
  const clamp = (x, a=0, b=1) => Math.max(a, Math.min(b, x));
  const ease = x => (1-Math.cos(Math.PI*clamp(x)))/2;
  const mix = (a,b,u) => a+(b-a)*u;
  const box = (x,y,w,h,r,fill) => {
    ctx.beginPath();
    ctx.roundRect(x,y,w,h,r);
    if (fill) {ctx.fillStyle = fill; ctx.fill();}
  };
  const text = (value,x,y,size,width,color=ink,weight=700) => {
    ctx.fillStyle = color;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = weight+' '+size+'px "PingFang SC","Heiti SC",sans-serif';
    if (ctx.measureText(value).width > width)
      ctx.font = weight+' '+Math.floor(size*width/ctx.measureText(value).width)+'px "PingFang SC","Heiti SC",sans-serif';
    ctx.fillText(value,x,y);
  };
  function background() {
    ctx.fillStyle = paper;
    ctx.fillRect(0,0,W,H);
    ctx.fillStyle = '#ece5d1';
    for(let x=16;x<W;x+=32) for(let y=16;y<H;y+=32) ctx.fillRect(x,y,2,2);
    ctx.fillStyle = '#f7e5b7';
    ctx.beginPath();ctx.arc(100,620,215,0,Math.PI*2);ctx.fill();
    ctx.fillStyle = '#d7f0df';
    ctx.beginPath();ctx.arc(1225,50,228,0,Math.PI*2);ctx.fill();
  }
  function badge(x,y,i,u) {
    // A short row of page markers doubles as a per-shot progress meter.
    const w = 46, n = timeline.shots.length;
    for (let j=0; j<n; ++j) {
      const a = x-w*n/2+w*j;
      box(a,y,38,9,4,j<i ? jade : '#d5d9c5');
      if (i===j) box(a,y,Math.max(9,38*u),9,4,gold);
    }
  }
  function title(label,x,y,width,sz) {
    const at = label.length>7 ? Math.ceil(label.length/2) : 0;
    const lines = at ? [label.slice(0,at),label.slice(at)] : [label];
    lines.forEach((s,n) => text(s,x,y+(n-(lines.length-1)/2)*sz*1.26,sz,width));
  }
  function tiles(x,y,t) {
    const colors = [jade,'#36b4a1','#98d6bf',gold,'#f68759','#f8ce64'];
    for(let n=0;n<6;n++){
      const r = Math.sin(t*3-n*.76);
      const top = y+5*r;
      box(x+(n-3)*48,top,39,39,8,colors[n]);
    }
  }
  function sampleStudy(x,y,u) {
    const pitch = mix(6,22,ease((u-.14)/.66));
    const pad = pitch*.08;
    for(let n=0;n<samples.length;n++) {
      ctx.fillStyle = samples[n];
      ctx.fillRect(x+(n%17-8.5)*pitch+pad,y+(Math.floor(n/17)-4.5)*pitch+pad,
                   pitch-2*pad,pitch-2*pad);
    }
  }
  function caption(s,t) {
    let line = s.cues[0];
    for(const c of s.cues) if (t >= c.start-.1) line = c;
    const value = line.text.replace(/[，。；]$/,'');
    const width = Math.min(W-70, Math.max(330,value.length*39+76));
    box((W-width)/2,618,width,77,26,ink);
    text(value,W/2,656,38,width-54,'#ffffff',600);
  }
  // Keep the same source feature under the camera while moving from contain to macro.
  function detail(z, mark) {
    const cx = 365, cy = 311, bw = 624, bh = 546;
    const fit = Math.min(bw/img.width, bh/img.height);
    const close = Math.max(bw/img.width,bh/img.height,bw/(f.radius*8.3));
    const scale = fit*Math.pow(close/fit,z);
    const w = img.width*scale, h = img.height*scale;
    const left = cx - clamp(mix(img.width/2,f.x,Math.min(1,2.3*z))*scale,Math.min(bw,w)/2,w-Math.min(bw,w)/2);
    const top = cy - clamp(mix(img.height/2,f.y,Math.min(1,2.3*z))*scale,Math.min(bh,h)/2,h-Math.min(bh,h)/2);
    const dw = Math.min(w,bw), dh = Math.min(h,bh);
    ctx.save();
    box(cx-dw/2-9,cy-dh/2-9,dw+18,dh+18,23,'white');
    box(cx-dw/2,cy-dh/2,dw,dh,z*16);
    ctx.clip();
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img,left,top,w,h);
    ctx.restore();
    if (mark>0) {
      const x = left+patch.x*scale, y = top+patch.y*scale, size=patch.size*scale;
      ctx.save();
      ctx.globalAlpha *= mark;
      ctx.lineWidth=4;
      ctx.strokeStyle=gold;
      ctx.strokeRect(x-3,y-3,size+6,size+6);
      ctx.restore();
      return [x+size+4,y+size/2];
    }
  }
  function pixelReveal(s,u) {
    const [xx,yy] = detail(1,1);
    // After the reveal, enlarge this same patch without resampling or adding cells.
    const n=patch.size, pitch=mix(8,14,ease((u-.42)/.36)), width=n*pitch;
    const x0=978-width/2, y0=363-width/2;
    ctx.save();
    ctx.strokeStyle=gold;ctx.lineWidth=3;ctx.setLineDash([8,7]);
    ctx.beginPath();ctx.moveTo(xx,yy);ctx.lineTo(x0,y0+width/2);ctx.stroke();
    ctx.restore();
    text(s.title,978,58,44,490);
    const region = f.method==='paired-pupils' ? '高光局部' : '局部取样';
    text(region+'  ·  '+n+' × '+n+' 像素',978,109,26,480,jade,600);
    box(x0-9,y0-9,width+18,width+18,15,ink);
    // A wave of samples travels diagonally across the enlarged patch, then holds.
    const p = clamp(.14+u/.42);
    for(let k=0;k<pixels.length;k++) {
      const row = Math.floor(k/n), col = k%n;
      const reveal = ease((p - .78*(col+row)/(2*n-2))/.22);
      const side = (pitch-1)*reveal;
      const x = x0+(col+.5)*pitch, y = y0+(row+.5)*pitch;
      ctx.fillStyle = '#2b464b';ctx.fillRect(x-1,y-1,2,2);
      if(reveal>0) {
        ctx.fillStyle = pixels[k];
        ctx.fillRect(x-side/2,y-side/2,side,side);
      }
    }
  }
  function compare(s,u) {
    const w=564,h=424;
    const cropW = Math.min(img.width,img.height*w/h,f.radius*43);
    const cropH = cropW*h/w;
    const left = clamp(f.x-cropW*.40,0,img.width-cropW);
    const top = clamp(f.y-cropH*.34,0,img.height-cropH);
    text(s.title,640,55,45,1010);
    [img,low].forEach((src,i)=>{
      const x = 56+i*604, y=103;
      const a = src.width/img.width, b = src.height/img.height;
      ctx.save();
      box(x-6,y-6,w+12,h+12,22,'white');
      box(x,y,w,h,18);ctx.clip();
      ctx.imageSmoothingEnabled = !i;ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(src,left*a,top*b,cropW*a,cropH*b,x,y,w,h);
      ctx.restore();
      box(x+w/2-112,541,224,56,28,i ? gold : jade);
      text(i?'低分辨率':'高分辨率',x+w/2,569,32,202,i ? ink : 'white');
    });
  }
  async function actor(s,src) {
    text(s.title,640,90,56,1020);
    box(94,566,1092,12,6,'#bad3b2');
    const sprite = new Image();
    sprite.src=src;
    await sprite.decode();
    ctx.drawImage(sprite,0,0);
  }
  function scene(s,i,t) {
    const u = clamp(t/s.duration);
    if(s.camera==='compare') return compare(s,u);
    if(s.camera==='pixels') return pixelReveal(s,u);
    const zoom = s.camera==='detail';
    const x = 951;
    detail(zoom ? ease((u-.02)/.86) : 0, zoom ? ease((u-.84)/.12) : 0);
    const study = zoom && timeline.shots.some(shot => shot.camera==='pixels');
    badge(x,study ? 99 : 147,i,u);
    title(s.title,x,(study ? 242 : 302)+12*(1-ease(t/.5)),490,74);
    if(study) {
      sampleStudy(x,437,u);
      text(f.method==='paired-pupils' ? '眼部取色示意' : '局部取色示意',x,571,26,420,jade,600);
    }
    else tiles(x,455,t);
  }
  window.render = async (frame,sprite) => {
    const now = frame/timeline.fps;
    const i = timeline.shots.findLastIndex(s => s.start_s<=now);
    const s = timeline.shots[i], t=now-s.start_s;
    background();
    // Match cut at the same framing. A dissolve would overlay titles and obscure samples.
    if (s.camera==='stride') await actor(s,sprite);
    else scene(s,i,t);
    caption(s,t);
    return canvas.toDataURL('image/jpeg',.96).split(',')[1];
  };
  return true;
}

function motionFrame(track, now, duration) {
  const {rig, direction, run, jump}=track;
  const human=rig.kind==='human' || rig.kind==='layered_human';
  const height=human ? 356 : 226;
  const total=human ? 770 : 632;
  const moving=Math.min(duration*.84,total/(run ? 290 : 178));
  const u=Math.min(1,Math.max(0,(now-.18)/moving));
  // Continuous velocity through acceleration, cruise and final planted stance.
  const ramp=.12;
  const start=v=>v*v/(2*ramp);
  const progress=u<ramp ? start(u) : u>1-ramp ? 1-ramp-start(1-u) : u-ramp/2;
  const distance=total*progress/(1-ramp);
  const cx=640+direction*(distance-total/2);
  const locomotion={distance,total,direction,plantEnds:true,walkUntil:run ? 0 : total};
  if(jump) {
    locomotion.flight=Math.max(0,Math.min(1,(u-.33)/.34));
    locomotion.clearance=height*.25;
  }
  const subject={auto_stride:rig};
  const body=boundActor(subject,now,cx,571,height/2,height,{locomotion});
  checkBoundActor({subject},body);
  const svg='<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720">'+body+'</svg>';
  return 'data:image/svg+xml;base64,'+Buffer.from(svg).toString('base64');
}

async function render({asset, motion, timeline, output, audio}) {
  const tab = await launchBrowser({width:1280, height:720});
  let encoder;
  try {
    await tab.setHtml('<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:"><canvas width="1280" height="720"></canvas>');
    await tab.evalJson('('+install.toString()+')('+JSON.stringify({asset,timeline})+')');
    encoder = spawn('ffmpeg', ['-v','error','-y','-f','image2pipe','-framerate',String(timeline.fps),
      '-vcodec','mjpeg','-i','pipe:0','-i',audio,'-map','0:v','-map','1:a','-c:v','libx264','-crf','17',
      '-preset','veryfast','-pix_fmt','yuv420p','-c:a','aac','-b:a','128k','-movflags','+faststart',output],
      {stdio:['pipe','ignore','inherit']});
    const done = once(encoder,'close');
    let error;
    encoder.stdin.on('error',e=>{error=e;});
    for(let i=0;i<timeline.total_frames;i++) {
      const sprite = motion ? motionFrame(motion,i/timeline.fps,timeline.total_duration) : null;
      const frame = await tab.evalJson('window.render('+i+','+JSON.stringify(sprite)+')');
      if(error || encoder.exitCode!==null) throw error || new Error('FFmpeg stopped early');
      if(!encoder.stdin.write(Buffer.from(frame,'base64'))) await once(encoder.stdin,'drain');
      if(i%timeline.fps===0) console.error('__OM_PROGRESS__:'+JSON.stringify({frame:i}));
    }
    encoder.stdin.end();
    const [code] = await done;
    if(code!==0) throw new Error('FFmpeg export failed: '+code);
    console.log(JSON.stringify({frames:timeline.total_frames}));
  } finally {
    if(encoder && encoder.exitCode===null) encoder.kill();
    await tab.close();
  }
}
let input='';
process.stdin.setEncoding('utf8');
for await (const part of process.stdin) input+=part;
await render(JSON.parse(input));
