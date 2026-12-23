import copy
import math
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageChops, ImageOps, ImageDraw

from .io import local, raster, svg_tree, viewbox
from .staging import Capsule, require_gap
from .rig import check_rig, mapped, poses

STATIC = {"defs","title","desc","metadata","style"}


def prepare_reference(path, square_path, matte_path):
    with Image.open(path) as original:
        rgba = ImageOps.exif_transpose(original).convert("RGBA")
    alpha = rgba.getchannel("A")
    if alpha.getextrema()[0] == 255:
        # Flood only the edge-connected background; enclosed white details stay white.
        rgb = rgba.convert("RGB")
        border = ImageOps.expand(rgb, border=1, fill=rgb.getpixel((0,0)))
        mark = (1, 254, 113)
        ImageDraw.floodfill(border, (0,0), mark, thresh=35)
        arr = np.asarray(border)[1:-1,1:-1]
        alpha = Image.fromarray((np.any(arr != mark, axis=-1)*255).astype("uint8"))
        if not alpha.getbbox() or np.asarray(alpha).mean() > 252:
            raise ValueError("Use an isolated actor on transparency or a flat contrasting background")
    bbox = alpha.getbbox()
    if not bbox:
        raise ValueError("Empty reference")
    rgba.putalpha(alpha)
    # Canonical square plus a matching matte keep the padding off the animated character.
    subject = ImageOps.contain(rgba.crop(bbox), (1920,1920), Image.Resampling.LANCZOS)
    matte = Image.new("L", (2048,2048))
    at = ((2048-subject.width)//2,(2048-subject.height)//2)
    matte.paste(subject.getchannel("A"),at)
    flat = Image.new("RGB",(2048,2048),"white")
    flat.paste(subject,at,subject.getchannel("A"))
    flat.save(square_path)
    matte.save(matte_path)


def bound_image(data, height, matte):
    root = svg_tree(data)
    x,y,w,h = viewbox(root)
    if matte:
        with Image.open(matte) as im:
            mw,mh=im.size
            box=im.getbbox()
            if not box:
                raise ValueError("Empty actor matte")
            l,t,r,b=box
            x,y,w,h=x+w*l/mw,y+h*t/mh,w*(r-l)/mw,h*(b-t)/mh
            mask=im.convert("L").crop(box)
    else:
        mask=None
    width=max(1,round(height*w/h))
    if width>8*height or height > 8*width:
        raise ValueError("Actor aspect ratio exceeds 8:1. Crop the subject.")
    root.set("viewBox",f"{x} {y} {w} {h}")
    root.set("width",str(width))
    root.set("height",str(height))
    return root,(width,height),mask


class Actor:
    def __init__(self, data, rig, height, matte=None, proof=False):
        check_rig(rig)
        self.rig=rig
        root,self.size,mask=bound_image(data,height,matte)
        self.groups=[]
        nodes=[e for e in root if local(e.tag) not in STATIC]
        if rig.get("framing") == "upper-body" and rig.get("portrait_layers") is True and not matte:
            from .portrait import Portrait
            self.mode="portrait-mesh"
            self.portrait=Portrait(root,self.size,rig,proof)
        elif rig.get("hair_layers") and not matte:
            self.mode="layered-hair"
            self._hair_layers(root,rig["hair_layers"])
            self._grid()
        elif nodes and all(e.get("data-bone") for e in nodes):
            for i,el in enumerate(nodes):
                bone=el.get("data-bone")
                if bone not in rig["bones"]:
                    raise ValueError(f"Unknown SVG data-bone {bone}")
                layer=copy.deepcopy(root)
                for j,child in enumerate([n for n in layer if local(n.tag) not in STATIC]):
                    if j!=i:
                        layer.remove(child)
                im=raster(ET.tostring(layer),*self.size)
                if mask is not None:
                    im.putalpha(ImageChops.multiply(im.getchannel("A"),mask.resize(self.size)))
                box=im.getbbox()
                if box:
                    self.groups.append((bone,im.crop(box),box))
            self.mode="cutout-fk"
        else:
            self.mode="weighted-mesh"
            self.flat=raster(ET.tostring(root),*self.size)
            if mask is not None:
                self.flat.putalpha(ImageChops.multiply(self.flat.getchannel("A"),mask.resize(self.size,Image.Resampling.LANCZOS)))
            self._grid()

    def _hair_layers(self, root, parts):
        # Keep nested transforms and paint definitions in each pass. Animate the
        # head as one piece, independent of shoulder and trailing hair weights.
        from motion.svg_portrait import layer_groups
        def isolate(name):
            tree = copy.deepcopy(root)
            for group, _ in layer_groups(tree):
                key = group.get("id").strip()
                role = "back" if key in parts["back"] else "face" if key in parts["face"] else "body"
                if role != name:
                    group.set("display", "none")
            return raster(ET.tostring(tree), *self.size)
        self.flat, self.hair, self.face = map(isolate, ("body", "back", "face"))

    def _grid(self):
        w,h=self.size
        self.pad=math.ceil(h*.35)
        step=max(5,round(h/23))
        self.xs=np.unique(np.append(np.arange(-self.pad,w+self.pad,step),w+self.pad))
        self.ys=np.unique(np.append(np.arange(-self.pad,h+self.pad,step),h+self.pad))
        xx,yy=np.meshgrid(self.xs,self.ys)
        self.points=np.stack([xx,yy],axis=-1).reshape(-1,2)

    def draw(self, canvas, pos, scale, travel, t, gesture, show_pins=False, offsets=None, wrist=None, clearances=(),
             planted=False, compression=0):
        mats,pins=poses(self.rig,self.size,travel,t,gesture,offsets,wrist,planted=planted,compression=compression)
        for names, radii, gap, start, stop in clearances:
            if start <= t <= stop:
                pair = []
                for name, radius in zip(names, radii):
                    a,b = pins[name]
                    pair.append(Capsule(mapped(mats[name], a), mapped(mats[name], b), radius*self.size[1]))
                require_gap([pair[0]], [pair[1]], gap*self.size[1],
                            label=" / ".join(names), time=t)

        if self.mode=="portrait-mesh":
            self.portrait.draw(canvas,pos,scale,mats)
        elif self.mode=="cutout-fk":
            for bone, tile, (l,u,r,b) in self.groups:
                m=mats[bone]
                corners=np.array([[l,u],[r,u],[l,b],[r,b]])@m[:2,:2].T+m[:2,2]
                lo=np.floor(corners.min(axis=0)*scale+pos-1).astype(int)
                hi=np.ceil(corners.max(axis=0)*scale+pos+1).astype(int)
                inv=np.linalg.inv(m)
                a=inv[:2,:2]/scale
                tr=a@(lo-pos)+inv[:2,2]-[l,u]
                patch=tile.transform(tuple(hi-lo),Image.Transform.AFFINE,
                    tuple(np.column_stack([a,tr]).flatten()),Image.Resampling.BICUBIC)
                canvas.alpha_composite(patch,tuple(lo))
        else:
            if self.mode == "layered-hair":
                patch=self._trailing_hair(mats,pins)
                body={k:p for k,p in pins.items() if not k.startswith("hair_") and k!="head"}
                patch.alpha_composite(self._warp(mats,body))
                patch.alpha_composite(self._project(self.face,self._inverse(mats["head"])))
            else:
                patch=self._warp(mats,pins)
            dest=tuple(np.rint(pos-self.pad*scale).astype(int))
            canvas.alpha_composite(patch.resize(tuple(max(1,round(v*scale)) for v in patch.size),Image.Resampling.LANCZOS),dest)
        if show_pins:
            pen=ImageDraw.Draw(canvas)
            for k,(a,b) in pins.items():
                p=mapped(mats[k],a)*scale+pos
                q=mapped(mats[k],b)*scale+pos
                pen.line([tuple(p),tuple(q)],fill="#63e9d2",width=2)
                pen.ellipse((p[0]-3,p[1]-3,p[0]+3,p[1]+3),fill="#fbe9ab",outline="#15383d")

    def _inverse(self, matrix):
        inv=np.linalg.inv(matrix)
        return self.points@inv[:2,:2].T+inv[:2,2]

    def _trailing_hair(self,mats,pins):
        # The crown stays attached to the head. Blend left and right locks
        # continuously in head space to avoid a vertical split on the centreline.
        rest=self._inverse(mats["head"])
        cx, y=pins["hair_back"][0]
        u=np.clip(.5+(rest[:,0:1]-cx)/(.32*self.size[0]),0,1)
        v=np.clip((rest[:,1:2]-y)/max(1,pins["hair_left"][1][1]-y),0,1)
        ends=(1-u)*self._inverse(mats["hair_left"])+u*self._inverse(mats["hair_right"])
        return self._project(self.hair,rest+(ends-rest)*v*(2-v))

    def _warp(self,mats,pins):
        # Evaluate inverse rigid transforms on a coarse destination lattice. Nearby posed
        # bone segments carry more weight; Pillow interpolates between lattice corners.
        sums=np.zeros_like(self.points,dtype=float)
        total=np.zeros(len(self.points))
        radius=self.size[1]*.085
        for k,(a,b) in pins.items():
            m=mats[k]
            a,b=mapped(m,a),mapped(m,b)
            v=b-a
            near=a+np.clip(((self.points-a)@v)/(v@v),0,1)[:,None]*v
            weight=(np.sum((self.points-near)**2,axis=1)+radius**2)**-2.5
            inv=np.linalg.inv(m)
            sums+=weight[:,None]*(self.points@inv[:2,:2].T+inv[:2,2])
            total+=weight
        return self._project(self.flat,sums/total[:,None])

    def _project(self,image,points):
        grid=points.reshape(len(self.ys),len(self.xs),2)
        mesh=[]
        for j,(top,bottom) in enumerate(zip(self.ys,self.ys[1:])):
            for i,(left,right) in enumerate(zip(self.xs,self.xs[1:])):
                box=(left+self.pad,top+self.pad,right+self.pad,bottom+self.pad)
                quad=tuple(grid[[j,j+1,j+1,j],[i,i,i+1,i+1]].flatten())
                mesh.append((box,quad))
        w,h=self.size
        return image.transform((w+2*self.pad,h+2*self.pad),Image.Transform.MESH,mesh,Image.Resampling.BICUBIC)
