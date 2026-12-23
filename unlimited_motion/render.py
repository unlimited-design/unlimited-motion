from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math
import os
import random
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

from .actor import Actor
from .io import read_json, raster, svg_tree, viewbox
from .runtime import ffmpeg_executable
from .score import Score, asset_path

W,H=960,540
PIVOT=np.array([480.,395.])


def smooth(u):
    u=min(1,max(0,u))
    return u*u*(3-2*u)


def synth(path,duration,beacon):
    rate=24000
    t=np.arange(round(duration*rate))/rate
    # An original three-note motif, a quiet drone and a bell at the instrument.
    y=.018*np.sin(2*np.pi*73.416*t)*(1+.2*np.sin(.8*t))
    for i,start in enumerate(np.arange(.4,duration,1.38)):
        dt=t-start
        f=[293.665,440,391.995,329.628,220,293.665][i%6]
        env=np.where(dt>0,(1-np.exp(-np.maximum(dt,0)*32))*np.exp(-np.maximum(dt,0)*1.4),0)
        y+=.072*env*(np.sin(2*np.pi*f*dt)+.26*np.sin(2*np.pi*f*2*dt))
    if beacon:
        dt=np.maximum(0,t-beacon["time"])
        y+=.13*(1-np.exp(-dt*55))*np.exp(-dt*1.3)*(np.sin(2*np.pi*880*dt)+.26*np.sin(2*np.pi*1320*dt))
    y*=np.clip(t/.3,0,1)*np.clip((duration-t)/.7,0,1)
    with wave.open(str(path),"wb") as f:
        f.setparams((1,2,rate,0,"NONE",""))
        f.writeframes((y*32767).astype("<i2").tobytes())


class Stage:
    def __init__(self, directory, size=None, check=False):
        directory=Path(directory)
        self.spec=read_json(directory/"take.json")
        self.score=Score(self.spec)
        self.check=check
        self.size=size or (self.spec["width"],self.spec["height"])
        self.r=self.size[1]/H
        self.viewport_x=(W-self.size[0]/self.r)/2
        self.layers=[]
        self.actor_height=self.spec["actor_height"]
        matte=directory/"matte.png"
        # Surface resolution follows the largest projected size used by this render.
        max_zoom=max(self.score.curves["zoom"][0])
        height=math.ceil(max(200 if check else self.actor_height*max_zoom,1)*self.r*1.35)
        self.actor=Actor((directory/"actor.svg").read_bytes(),read_json(directory/"rig.json"),height,matte if matte.exists() else None, proof=check)
        self.background=self.spec.get("background","skill")
        self.alpha=self.background=="transparent" and not check
        self.planted=self.actor.mode=="layered-hair" and len(set(self.score.curves["x"][0]))==1
        self.springs=None
        if self.actor.rig.get("springs"):
            from motion.physics import simulate_springs
            from .rig import poses
            def base_pose(t,q,travel):
                return poses(self.actor.rig,self.actor.size,travel,t,q["gesture"],**self.pose_options(t,q))[0]
            self.springs=simulate_springs(self.actor.rig,self.score,self.actor.size,self.actor_height,pose_at=base_pose)
        missing=set(self.score.channels)-set(self.actor.rig["bones"])
        for bones, _, _, _, _ in self.score.clearances:
            missing.update(set(bones)-set(self.actor.rig["bones"]))
        if missing:
            raise ValueError(f"Unknown bone tracks: {sorted(missing)}")
        self.backdrop=None
        if not check and self.background in ("studio","dark"):
            from motion.look import build_studio_plate_svg
            palette=None if self.background=="studio" else dict(bg_top="#101827",bg_bottom="#243650",
                floor_tone="#233449", floor_deep="#121e30",key_glow="#4a6384",rim_accent="#708eb8")
            src=build_studio_plate_svg(palette,self.actor.rig.get("framing")).encode()
            scene=raster(src,round(1800*self.r),self.size[1])
            left=round(self.viewport_x*self.r)
            self.backdrop=scene.crop((left,0,left+self.size[0],self.size[1]))
        elif not check and not self.alpha:
            for layer in self.spec["layers"]:
                src=asset_path(layer["asset"],directory).read_bytes()
                vb=viewbox(svg_tree(src))
                scale=self.r*max_zoom
                im=raster(src,max(1,round(vb[2]*scale)),max(1,round(vb[3]*scale)))
                box=im.getbbox()
                if box:
                    tile=im.crop(box)
                    opaque=tile.getchannel("A").getextrema()[0]==255
                    if opaque:
                        tile=tile.convert("RGB")
                    self.layers.append((layer,tile,scale,np.array(box[:2]),opaque))
        rng=random.Random(self.spec["seed"])
        self.motes=[(rng.uniform(-50,1800),rng.uniform(185,424),rng.uniform(.6,1.7),rng.uniform(0,6.28)) for _ in range(65)] if self.background=="skill" and self.spec.get("motes",True) else []

    def pose_options(self,t,q):
        offsets=self.score.angles(t)
        if self.springs:
            for name,value in self.springs.at(t).items():
                offsets[name]=offsets.get(name,0)+value
        return dict(offsets=offsets,wrist=self.score.wrist_at(t),planted=self.planted,
                    compression=max(0,-q["lift"])/self.actor_height)

    def plate(self,canvas,item,camera,zoom):
        layer,im,s,origin,opaque=item
        # Invert a single camera in world coordinates; depth affects translation only.
        offset=PIVOT*(1-1/zoom)+np.array([camera*layer["depth"] + self.viewport_x/zoom,0.])
        ratio=s/(self.r*zoom)
        # Transform only the visible extent. Most layers are short horizontal strips.
        shift=offset*s-origin
        lo=np.maximum(0,np.ceil(-shift/ratio)).astype(int)
        hi=np.minimum(self.size,np.floor((np.array(im.size)-shift)/ratio)).astype(int)
        if np.any(hi<=lo):
            return
        start=lo*ratio+shift
        art=im.transform(tuple(hi-lo),Image.Transform.AFFINE,(ratio,0,start[0],0,ratio,start[1]),Image.Resampling.BILINEAR)
        if opaque:
            canvas.paste(art,tuple(lo))
        else:
            canvas.alpha_composite(art,tuple(lo))

    def frame(self,t):
        spec=self.spec
        q=self.score.at(t)
        travel=(q["x"]-spec["score"][0]["x"])/self.actor_height
        if self.check:
            return self.proof(t,q,travel)
        z=q["zoom"]
        canvas=(self.backdrop.copy() if self.backdrop is not None else
                Image.new("RGBA",self.size,0 if self.alpha else "#80a2a5"))
        for item in self.layers:
            if not item[0].get("front"):
                self.plate(canvas,item,q["camera"],z)
        def screen(x,y):
            return (PIVOT+(np.array([x-q["camera"],y])-PIVOT)*z-[self.viewport_x,0])*self.r
        pen=ImageDraw.Draw(canvas)
        g=screen(q["x"],spec["ground"])
        shadow=max(.25,1-q["lift"]/125)
        wide=self.actor_height*.48*shadow*z*self.r
        if not self.alpha and spec.get("ground_shadow",True):
            if self.actor.mode=="layered-hair" or self.backdrop is not None:
                width=max(3,round(wide*.62))
                height=max(2,round(self.r*6))
                patch=Image.new("RGBA",(width*2+height*4,height*6))
                ImageDraw.Draw(patch).ellipse((2*height,2*height,2*(width+height),4*height),
                                              fill=(38,27,22,round(66*shadow)))
                canvas.alpha_composite(patch.filter(ImageFilter.GaussianBlur(height*.55)),
                                       (round(g[0])-width-2*height,round(g[1])-3*height))
            else:
                pen.ellipse((g[0]-wide,g[1]-4*self.r,g[0]+wide,g[1]+4*self.r),fill="#a58d70")
        for x,y,r,p in self.motes:
            px,py=screen(x+9*math.sin(.8*t+p),y+5*math.cos(t*.7+p))
            if 0<px<self.size[0]:
                rr=r*self.r*(.75+.25*math.sin(1.7*t+p))
                pen.ellipse((px-rr,py-rr,px+rr,py+rr),fill="#ffe3a3")
        beacon=spec.get("beacon")
        if beacon and self.background=="skill":
            self.signal(canvas,screen(beacon["x"],beacon["y"]),smooth((t-beacon["time"])/beacon["rise"]),t,z)
        scale=self.actor_height*z*self.r/self.actor.size[1]
        pos=g-np.array([self.actor.size[0]*.5,self.actor.size[1]*spec["foot_anchor"]])*scale-[0,q["lift"]*self.r*z]
        self.actor.draw(canvas,pos,scale,travel,t,q["gesture"],clearances=self.score.clearances,**self.pose_options(t,q))
        for item in self.layers:
            if item[0].get("front"):
                self.plate(canvas,item,q["camera"],z)
        return canvas if self.alpha else canvas.convert("RGB")

    def signal(self,canvas,center,amount,t,z):
        if amount<=0:
            return
        s=self.r*z*amount
        x,y=center
        overlay=Image.new("RGBA",self.size)
        draw=ImageDraw.Draw(overlay)
        for rad,alpha in [(41,18),(29,25),(19,35),(12,65)]:
            r=rad*s
            draw.ellipse((x-r,y-r,x+r,y+r),fill=(255,210,112,alpha))
        r=(12+2*math.sin(4*t))*s
        draw.polygon([(x,y-r),(x+r*.28,y-r*.23),(x+r*.8,y),(x+r*.28,y+r*.23),(x,y+r),(x-r*.28,y+r*.23),(x-r*.8,y),(x-r*.28,y-r*.23)],fill="#fff0ab")
        for j in range(15):
            phase=(.22*t+j*.618)%1
            a=j*2.4+t*.2
            px=x+math.cos(a)*(12+36*phase)*s
            py=y+math.sin(a)*(12+36*phase)*s-20*s*phase
            d=max(1,1.4*self.r)
            draw.ellipse((px-d,py-d,px+d,py+d),fill=(255,227,160,int(210*amount*(1-phase))))
        canvas.alpha_composite(overlay)

    def proof(self,t,q,travel):
        canvas=Image.new("RGBA",self.size,"#20383e")
        pen=ImageDraw.Draw(canvas)
        r=self.r
        def xy(x,y): return (round(x*r),round(y*r))
        def label(x,y,txt,size,color):
            try: font=ImageFont.load_default(size=max(10,round(size*r)))
            except TypeError: font=ImageFont.load_default()
            pen.text(xy(x,y),txt,font=font,fill=color)
        pen.rectangle([xy(30,83),xy(466,429)],fill="#bdc9b9")
        pen.rectangle([xy(483,83),xy(930,429)],fill="#59716f")
        for x in range(32,W,24):
            for y in range(88,443,24):
                if y<429 and (x<466 or 483<x<930):
                    pen.point(xy(x,y),fill="#92a797" if x<466 else "#78938a")
        for y in (68,447):
            pen.line([xy(30,y),xy(930,y)],fill="#496762")
        label(34,26,"ACTION CHECK",21,"#f9e5bd")
        label(718,30,self.actor.mode.upper(),15,"#89c6ae")
        for x,pins in ((249,False),(702,True)):
            peak=max(self.score.curves["lift"][0])/self.actor_height
            h=min(213,360*self.actor.size[1]/self.actor.size[0],266/max(1,self.spec["foot_anchor"]+peak))
            scale=h*r/self.actor.size[1]
            ground=365
            y=ground-self.spec["foot_anchor"]*h-q["lift"]*h/self.actor_height
            pen.line([xy(x-174,ground),xy(x+174,ground)],fill="#8b9e8c")
            pos=np.array([x*r-self.actor.size[0]*scale*.5,y*r])
            wrist = self.score.wrist_at(t)
            self.actor.draw(canvas,pos,scale,travel,t,q["gesture"],show_pins=pins,clearances=self.score.clearances,**self.pose_options(t,q))
            if pins and wrist is not None:
                gx, gy = pos + np.array(wrist[0]) * self.actor.size * scale
                pen.ellipse((gx-5*r, gy-5*r, gx+5*r, gy+5*r),outline="#ffd482",width=max(1,round(2*r)))
        label(35,471,"Silhouette",17,"#f6dfb7")
        label(485,471,"Joint overlay",17,"#f6dfb7")
        label(793,473,f"{t:04.1f} / {self.score.duration:.1f} s",15,"#a8beac")
        pen.line([xy(30,519),xy(930,519)],fill="#506b64",width=2)
        pen.line([xy(30,519),xy(30+900*t/self.score.duration,519)],fill="#f0c788",width=3)
        return canvas.convert("RGB")


def staging_sheet(stage, path):
    """Sample the scene camera and all foreground plates, including frames between keys."""
    fps = stage.spec["fps"]
    last = max(0, round(stage.score.duration * fps) - 1)
    indices = sorted({round(last * k / 7) for k in range(8)})
    thumb_w = min(stage.size[0], 380)
    thumb_h = round(thumb_w * stage.size[1] / stage.size[0])
    columns = min(4, len(indices))
    canvas = Image.new("RGB", (columns * thumb_w, math.ceil(len(indices)/columns) * (thumb_h+22)), "#20342f")
    pen = ImageDraw.Draw(canvas)
    for cell, index in enumerate(indices):
        timecode = index / fps
        shot = stage.frame(timecode).resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        x, y = (cell % columns)*thumb_w, (cell // columns)*(thumb_h+22)
        if shot.mode=="RGBA":
            pen.rectangle((x,y,x+thumb_w-1,y+thumb_h-1),fill="#a8b3c1")
            canvas.paste(shot,(x,y),shot)
        else:
            canvas.paste(shot, (x,y))
        pen.text((x+6,y+thumb_h+3), f"{timecode:.2f} s", fill="#f3ead3")
    canvas.save(path, quality=90)


def ordered_frames(stage,frames,fps):
    # Submitting the entire take would retain unbounded RGB buffers behind a slow encoder.
    # A short ordered queue overlaps independent raster work while preserving time order.
    workers=max(1,min(8,int(os.environ.get("UNLIMITED_MOTION_WORKERS",min(4,os.cpu_count() or 1)))))
    if workers==1 or stage.check:
        for i in range(frames):
            yield stage.frame(i/fps)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending=deque()
        for i in range(frames):
            pending.append(pool.submit(stage.frame,i/fps))
            if len(pending)>=workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def encode(stage,target,fps,audio=False):
    started=time.perf_counter()
    target=Path(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    frames=max(1,round(stage.score.duration*fps))
    w,h=stage.size
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        tmp=Path(tmp)
        cmd=[ffmpeg_executable(),"-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgba" if stage.alpha else "rgb24","-s",f"{w}x{h}","-r",str(fps),"-i","pipe:0"]
        if audio:
            synth(tmp/"audio.wav",frames/fps,stage.spec.get("beacon"))
            cmd+=["-i",str(tmp/"audio.wav"),"-c:a","aac","-b:a","96k"]
        out=tmp/target.name
        if stage.alpha:
            cmd+=["-c:v","libvpx-vp9","-auto-alt-ref","0","-crf","19","-b:v","0",
                  "-row-mt","1","-cpu-used","4","-pix_fmt","yuva420p",str(out)]
        else:
            cmd+=["-c:v","libx264","-preset","veryfast","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(out)]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        try:
            with proc.stdin:
                for frame in ordered_frames(stage,frames,fps):
                    proc.stdin.write(frame.tobytes())
            if proc.wait()!=0:
                raise RuntimeError("FFmpeg failed to encode the take")
            out.replace(target)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    return {"frames":frames,"fps":fps,"width":w,"height":h,"duration":frames/fps,
            "encode_render_seconds":round(time.perf_counter()-started,3),"binding":stage.actor.mode}
