"""Offline rest-pose editor. Edited controls are exported as a rig.json."""
import base64
import io
import json
from xml.etree import ElementTree as ET

from PIL import ImageChops

from .actor import bound_image
from ..io import ROOT, atomic, raster, read_json


def editor(job):
    matte=job/"matte.png"
    root,size,mask=bound_image((job/"actor.svg").read_bytes(),420,matte if matte.exists() else None)
    im=raster(ET.tostring(root),*size)
    if mask is not None:
        im.putalpha(ImageChops.multiply(im.getchannel("A"),mask.resize(size)))
    buf=io.BytesIO()
    im.save(buf,"PNG")
    rig=json.dumps(read_json(job/"rig.json"),allow_nan=False).replace("<","\\u003c")
    template=(ROOT/"assets/editor.html").read_text()
    html=template.replace("__RIG__",rig).replace("__ASPECT__",str(size[0]/size[1])).replace("__ART__",base64.b64encode(buf.getvalue()).decode())
    atomic(job/"binding.html",html.encode())
