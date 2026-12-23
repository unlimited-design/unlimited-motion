"""Per-material inverse meshes for an explicitly rigged, layered head-and-shoulders actor."""
import copy
import re
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from .io import raster
from motion.svg_portrait import layer_groups


class Portrait:
    def __init__(self, root, size, rig, proof):
        self.size = w, h = size
        self.bones = rig["bones"]
        self.pad = int(.16*h)
        self.planes = []
        self.extra = 0 if proof else int(.48*h)
        ids = list(layer_groups(root))
        batches = []
        for part, _ in ids:
            name = part.get("id").lower()
            if re.search("hair|bang", name):
                role = "fringe" if re.search("front|bang", name) else "hair"
            elif "neck" in name:
                role = "neck"
            elif re.search("cloth|torso|shirt|body|suit|jacket|shoulder", name):
                role = "body"
            else:
                role = "head"
            if not batches or batches[-1][0] != role:
                batches.append((role, set()))
            batches[-1][1].add(part.get("id"))
        if "body" not in dict(batches) or "head" not in dict(batches):
            raise ValueError("半身分层角色缺少脸或衣服图层")
        for role, names in batches:
            doc = copy.deepcopy(root)
            for node, parents in list(layer_groups(doc)):
                if node.get("id") not in names:
                    (parents[-1] if parents else doc).remove(node)
            plane = raster(ET.tostring(doc), w, h)
            if role == "body" and self.extra:
                # Extend the unposed garment first, so both sides of the seam use the
                # identical inverse mesh even when the arm and body matrices differ.
                edge = plane.getbbox()
                if edge:
                    y = edge[3]-3
                    band = plane.crop((0, y-1, w, y))
                    extended = Image.new("RGBA", (w, h+self.extra))
                    extended.paste(plane)
                    extended.paste(band.resize((w, h+self.extra-y)), (0, y))
                    plane = extended
            self.planes.append((role, plane))
        # Mesh vertices are in the posed canvas. Never let a hair transform contribute
        # to the source coordinates of the jaw, eyes, collar or jacket.
        self.xs = np.linspace(-self.pad, w+self.pad, 29).round().astype(int)
        self.ys = np.linspace(-self.pad, h+self.pad, 58).round().astype(int)
        if self.extra:
            self.ys = np.append(self.ys, h+self.pad+self.extra)
        x,y = np.meshgrid(self.xs, self.ys)
        self.grid = np.stack([x, y, np.ones_like(x)], axis=-1)

    def _warp(self, plane, points):
        mesh = []
        p = self.pad
        for j, (t,b) in enumerate(zip(self.ys, self.ys[1:])):
            for i, (l,r) in enumerate(zip(self.xs, self.xs[1:])):
                quad = points[[j,j+1,j+1,j], [i,i,i+1,i+1]]
                mesh.append(((l+p,t+p,r+p,b+p), tuple(quad.flatten())))
        return plane.transform((self.size[0]+2*p, self.size[1]+2*p+self.extra), Image.Transform.MESH, mesh,
                               Image.Resampling.BICUBIC)

    def draw(self, canvas, pos, scale, mats):
        def local(bone):
            return self.grid @ np.linalg.inv(mats[bone])[:2].T

        def ease(v):
            v = np.clip(v, 0, 1)
            return v*v*(3-2*v)

        def blend(a, b, amount):
            return a + (b-a)*amount[...,None]

        w, h = self.size
        head, body = local("head"), local("body")
        x, y = head[...,0]/w, head[...,1]/h
        chin = self.bones["head"]["start"][1]
        neck = blend(head, body, ease((y-chin+.10)/.22))
        hair = head
        if {"hair_left", "hair_right"} <= mats.keys():
            flows = []
            for side in ("hair_left", "hair_right"):
                lock = self.bones[side]
                a,b = lock["start"][1], lock["end"][1]
                # Curvature accumulates progressively from the temple to the tips.
                u = ease((y-a)/max(.12, (b-a)*.65))
                flows.append(blend(head, local(side), .72*u))
            hair = blend(*flows, ease((x-.40)/.20))
        coat = blend(body, local("arm_far"), ease((.26-x)/.22)*ease((y-chin)/.28))
        coat = blend(coat, local("arm"), ease((x-.74)/.22)*ease((y-chin)/.28))
        # The reference often paints the back sheet of hair down to the bottom
        # behind the suit. Anchor that concealed part to the coat below the locks.
        lock_end = max((self.bones[k]["end"][1] for k in ("hair_left","hair_right")
                        if k in self.bones), default=chin+.14)
        # Let the free front locks slide over the lapel. Only the concealed back
        # plane returns to the jacket, over a broad interval to avoid a sharp kink.
        fade = ease((body[...,1]/h-lock_end+.25)/.27)
        points = dict(head=head, body=coat, neck=neck, fringe=hair,
                      hair=blend(hair, coat, fade))
        p = self.pad
        dest = tuple(np.rint(pos-p*scale).astype(int))
        result = Image.new("RGBA", (w+2*p,h+2*p+self.extra))
        for role, plane in self.planes:
            layer = self._warp(plane, points[role])
            result.alpha_composite(layer)
        canvas.alpha_composite(result.resize(tuple(round(v*scale) for v in result.size),
                                             Image.Resampling.LANCZOS), dest)
