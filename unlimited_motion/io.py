import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
SVG = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    atomic(path, (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(data)
            out.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def digest(*items):
    h = hashlib.sha256()
    for data in items:
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest()


def local(tag):
    return tag.rsplit("}", 1)[-1]


def svg_tree(data):
    # Imported drawings are self-contained geometry, including local gradient references.
    if re.search(rb"<!\s*(?:DOCTYPE|ENTITY)", data, re.I):
        raise ValueError("SVG contains a DTD. Export a self-contained drawing.")
    root = ET.fromstring(data)
    if local(root.tag) != "svg":
        raise ValueError("Expected an SVG root element")
    for el in root.iter():
        if local(el.tag) in {"script","foreignObject","image","animate","animateTransform","set"}:
            raise ValueError(f"Unsupported SVG element {local(el.tag)}. Expand it to paths first.")
        if local(el.tag)=="style":
            css=el.text or ""
            if "@" in css or any(not u.strip(" '\"").startswith("#") for u in re.findall(r"url\(([^)]*)\)",css,re.I)):
                raise ValueError("SVG styles must be self-contained")
        for attr, val in el.attrib.items():
            key = local(attr).lower()
            if key.startswith("on") or (key == "href" and not val.startswith("#")):
                raise ValueError(f"External or active SVG attribute {attr}")
            if any(not url.strip(" '\"").startswith("#") for url in re.findall(r"url\(([^)]*)\)", val, re.I)):
                raise ValueError("SVG references an external resource")
    return root


def viewbox(root):
    if "viewBox" in root.attrib:
        box = list(map(float, re.split(r"[\s,]+", root.attrib["viewBox"].strip())))
    else:
        box = [0, 0] + [float(root.get(k, "").removesuffix("px")) for k in ("width", "height")]
    if len(box) != 4 or not all(map(math.isfinite, box)) or min(box[2:]) <= 0:
        raise ValueError("Expected a positive SVG viewBox")
    return box


def raster(data, width, height):
    from PIL import Image

    if shutil.which("rsvg-convert"):
        args = ["rsvg-convert", "-w", str(width), "-h", str(height)]
        png = subprocess.check_output(args, input=data)
    else:
        from resvg_py import svg_to_bytes
        png = svg_to_bytes(svg_string=data.decode("utf-8"), width=width, height=height)
    with Image.open(io.BytesIO(png)) as im:
        return im.convert("RGBA")
