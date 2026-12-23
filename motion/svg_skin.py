"""Pose a continuous SVG silhouette when head and shoulders share the same paths."""
from __future__ import annotations

from copy import deepcopy
import math
import re
from xml.etree import ElementTree as ET

import numpy as np

from unlimited_motion.io import SVG, local, svg_tree


def locate_head(rig, viewbox, analysis, layers):
    """Use the measured cranium as a rigid segment. Prefer authored semantic layers."""
    if not analysis or analysis["target"] != "head":
        return
    x0, y0, x1, y1 = analysis["bbox"]
    if x1-x0 < 50 or y1-y0 < 50:
        raise ValueError("头部识别区域过小，无法稳定绑定")
    vx, vy, w, h = viewbox
    rect = [vx + x0*w/1000, vy + y0*h/1000, vx + x1*w/1000, vy + y1*h/1000]
    # Some generators paint the entire silhouette including the ears in the body base,
    # and then paint the face again. A rigid group transform would leave a second head.
    if rig["slots"]["head_part"]:
        heads = [layer["bbox"] for layer in layers
                 if re.search(r"(?:^|[-_])(head|face)(?:$|[-_])", layer["id"], re.I)]
        if not heads:
            return
        rect = max(heads, key=lambda box: (box[2]-box[0])*(box[3]-box[1]))
        if (rect[2]-rect[0] < .04*w or not .04*h < rect[3]-rect[1] < .85*h):
            return
        if not any(re.search(r"(?:^|[-_])(body|torso|silhouette)(?:$|[-_])", layer["id"], re.I)
                   and layer["bbox"][1] < (rect[1]+rect[3])/2 < rect[3] < layer["bbox"][3]
                   for layer in layers):
            return
    rig["head_region"] = rect
    rig["pivots"]["head"] = [(rect[0]+rect[2])/2, rect[3]-.08*(rect[3]-rect[1])]
    if "head" not in rig["available_parts"]:
        rig["available_parts"].append("head")


def _matrix(raw):
    """Compose group transforms before computing influence in viewBox space."""
    m = np.eye(3)
    for name, args in re.findall(r"([a-zA-Z]+)\s*\(([^)]*)\)", raw):
        values = [float(a) for a in re.split(r"[\s,]+", args.strip())]
        if name == "matrix":
            a,b,c,d,e,f = values
        elif name == "translate":
            a,b,c,d,e,f = 1,0,0,1,values[0],values[1] if len(values)>1 else 0
        elif name == "scale":
            a,b,c,d,e,f = values[0],0,0,values[-1],0,0
        elif name == "rotate":
            theta = math.radians(values[0])
            x,y = values[1:] or (0,0)
            a,b,c,d = math.cos(theta),math.sin(theta),-math.sin(theta),math.cos(theta)
            e,f = x-a*x-c*y,y-b*x-d*y
        else:
            raise ValueError("头部绑定暂不支持该 SVG 变换 " + name)
        m = m @ [[a,c,e],[b,d,f],[0,0,1]]
    return m


class HeadSkin:
    """Precompute per-control-point weights and preserve vector edges and paint order."""
    def __init__(self, svg, rig, groups=None):
        from fontTools.pens.recordingPen import RecordingPen
        from fontTools.svgLib.path import parse_path
        from fontTools.svgLib.path.shapes import PathBuilder

        root = svg_tree(svg)
        symbols = {el.get("id"): el for el in root.iter() if el.get("id")}
        self.pivot = np.array(rig["pivots"]["head"])
        left,top,right,bottom = rig["head_region"]
        width, height = right-left, bottom-top
        commands = {"moveTo":"M", "lineTo":"L", "curveTo":"C", "qCurveTo":"Q", "closePath":"Z", "endPath":""}
        # Mark only generated coordinates. Attributes in an imported document are never format strings.
        points, axes, roles = [], [], []
        marker = "__motion_vertex__"
        if marker.encode() in svg:
            raise ValueError("Invalid reserved SVG marker")

        def split(points, matrix, depth=0):
            # Split long segments in the blend band. Moving a lone endpoint of a long
            # outline would drag an entire stationary edge toward the neck.
            data = np.asarray(points)
            world = data @ matrix[:2, :2].T + matrix[:2, 2]
            if (depth >= 7 or (not groups and world[:,1].min() >= bottom + .38*height)
                    or (not groups and world[:,1].max() <= bottom - .14*height
                        and np.abs(world[:,0]-self.pivot[0]).max() <= .57*width)
                    or np.ptp(world, axis=0).max() < min(width, height)*.1):
                yield points[1:]
                return
            left_half, right_half = [data[0]], [data[-1]]
            while len(data) > 1:
                data = (data[1:] + data[:-1])*.5
                left_half.append(data[0])
                right_half.append(data[-1])
            yield from split(left_half, matrix, depth+1)
            yield from split(right_half[::-1], matrix, depth+1)

        def collect(el, parent, role=None):
            tag = local(el.tag)
            if tag in {"defs", "style", "title", "desc", "metadata", "clipPath", "mask"}:
                return
            if groups and el.get("id") in groups:
                role = groups[el.get("id")]
            if groups and not role and tag not in ("svg", "g", "a"):
                return
            matrix = parent @ _matrix(el.get("transform", ""))
            if tag in ("svg", "g", "a"):
                for child in el:
                    collect(child, matrix, role)
                return
            if tag == "use":
                ref = el.get("href") or el.get("{http://www.w3.org/1999/xlink}href", "")
                symbol = symbols.get(ref[1:])
                allowed = {"g", "path", "line", "polygon", "polyline", "ellipse", "circle", "rect"}
                if symbol is None or any(local(c.tag) not in allowed for c in symbol.iter()):
                    raise ValueError("请将嵌套引用展开为 SVG 路径后再绑定")
                x, y = el.attrib.pop("x", "0"), el.attrib.pop("y", "0")
                el.attrib.pop("href", None)
                el.attrib.pop("{http://www.w3.org/1999/xlink}href", None)
                el.tag = "{" + SVG + "}g"
                child = deepcopy(symbol)
                for node in child.iter():
                    node.attrib.pop("id", None)
                el.append(child)
                child.set("transform", f"translate({x} {y}) " + child.get("transform", ""))
                collect(child, matrix, role)
                return
            pb = PathBuilder()
            shape = ET.Element(el.tag, {k:v for k,v in el.attrib.items() if k != "transform"})
            if not pb.add_path_from_element(shape):
                raise ValueError("请将文字、符号等转换为路径后再使用局部绑定")
            pen = RecordingPen()
            for path in pb.paths:
                parse_path(path, pen)
            path_commands = []
            start = None
            for command, vertices in pen.value:
                if command in ("lineTo", "qCurveTo", "curveTo"):
                    chunks = split([start, *vertices], matrix)
                else:
                    chunks = [vertices]
                for chunk in chunks:
                    path_commands.append(commands[command]+marker*len(chunk))
                    points.extend(chunk)
                    axes.extend([matrix]*len(chunk))
                    roles.extend([role]*len(chunk))
                if vertices:
                    start = vertices[-1]
            el.tag = "{" + SVG + "}path"
            el.set("d", "".join(path_commands))

        collect(root, np.eye(3))
        if not points:
            raise ValueError("未找到可驱动的矢量轮廓")
        self.points = np.asarray(points)
        axes = np.asarray(axes)
        self.inverse = np.linalg.inv(axes[:, :2, :2])
        world = np.einsum("ijk,ik->ij", axes[:, :2, :2], self.points) + axes[:, :2, 2]
        self.offset = world - self.pivot

        def fade(t):
            u = np.clip(t, 0, 1)
            return u*u*(3-2*u)

        # Full rotation through cheeks and ears. Blend into the stationary torso below the jaw.
        self.influence = (fade((bottom+.38*height-world[:,1])/(.52*height))
                          * fade((.86*width-np.abs(self.offset[:,0]))/(.29*width)))[:, None]
        if groups:
            self.roles = np.asarray(roles)
            self.fall = fade((world[:,1]-top-.32*height)/(.93*height))
            # Hidden lengths of back hair must stay under the shoulder, including during turns.
            self.shoulder = fade((world[:,1]-bottom-.08*height)/(.25*height))
            self.side = np.tanh(self.offset[:,0]/(.18*width))
            self.neck = fade((bottom+.11*height-world[:,1])/(.23*height))
        elif self.influence.max() < .8:
            raise ValueError("识别到的头部与矢量轮廓不重合")
        xml = "".join(ET.tostring(el, encoding="unicode") for el in root)
        self.parts = xml.split(marker)
        if len(self.parts) != len(points)+1:
            raise ValueError("Unexpected path length")

    def pose(self, degrees, dy):
        angle = math.radians(degrees)
        c, s = math.cos(angle), math.sin(angle)
        delta = self.offset @ [[c-1, s], [-s, c-1]] + [0, dy]
        return self._apply(delta*self.influence)

    def flow(self, pose):
        """Bend front and back locks with pinned roots. Blend the neck into the collar."""
        delta = np.zeros_like(self.offset)
        for layer in ("front", "back"):
            spread, swing, lag = pose[layer]
            mask = self.roles == layer
            w = self.fall[mask]
            delta[mask, 0] = w**1.4 * (self.side[mask]*spread + swing)
            delta[mask, 1] = w * (lag - .24*spread)
        neck = self.roles == "neck"
        a = math.radians(pose["head"])
        c, s = math.cos(a), math.sin(a)
        delta[neck] = (self.offset[neck] @ [[c-1, s], [-s, c-1]] +
                       [0, pose["nod"]]) * self.neck[neck,None]
        back = self.roles == "back"
        unrotate = (self.offset[back]-[0,pose["nod"]]) @ [[c,-s],[s,c]] - self.offset[back]
        delta[back] += self.shoulder[back,None]*(unrotate - delta[back])
        return self._apply(delta)

    def _apply(self, delta):
        points = self.points + np.einsum("ijk,ik->ij", self.inverse, delta)
        return "".join(part + f" {x:.3f},{y:.3f}" for part, (x,y) in zip(self.parts, points)) + self.parts[-1]
