"""Fit rest-pose guides to a visible silhouette. This is a geometric initialization."""
from xml.etree import ElementTree as ET

import numpy as np
from PIL import ImageChops

from .actor import bound_image, STATIC
from ..io import raster, local


def runs(indices):
    if not len(indices):
        return []
    cuts=np.flatnonzero(np.diff(indices)>1)+1
    return [a for a in np.split(indices,cuts) if len(a)]


def fit(data, rig, matte_path=None, manual=False):
    root,size,matte=bound_image(data,256,matte_path)
    art=raster(ET.tostring(root),*size)
    alpha=art.getchannel("A")
    if matte is not None:
        alpha=ImageChops.multiply(alpha,matte.resize(size))
    bounds=alpha.getbbox()
    if bounds is None:
        raise ValueError("Actor SVG has no visible artwork")
    visible=[el for el in root if local(el.tag) not in STATIC]
    tagged=bool(visible) and all(el.get("data-bone") for el in visible)
    report={"method":"manual" if manual else "named-layers" if tagged else "silhouette-fit",
            "binding":"cutout-fk" if tagged else "weighted-mesh", "visible_bounds_px":bounds,
            "sample_size_px":size,"foot_candidates":[], "notes":[]}
    if manual or tagged:
        return report
    x0,y0,x1,y1=np.array(bounds)/np.tile(size,2)
    if np.asarray(alpha).min()==255:
        report["notes"].append("Opaque canvas. Isolate the subject if the background moves with it.")
    # Map the reference pose's visible envelope onto the actual drawing's envelope.
    source={"animal":(.03,.08,.94,.91),"human":(.20,.03,.79,.945),"object":(.13,.015,.86,.91)}[rig["kind"]]
    def project(p):
        x,y=p
        return [round(float(np.clip(x0+(x-source[0])*(x1-x0)/(source[2]-source[0]),0,1)),5),
                round(float(np.clip(y0+(y-source[1])*(y1-y0)/(source[3]-source[1]),0,1)),5)]
    for bone in rig["bones"].values():
        for key in ("start","end"):
            bone[key]=project(bone[key])
    if rig["kind"]=="object":
        report["notes"].append("Check the hinge against the mechanism's physical axle.")
        return report
    l,top,r,bottom=bounds
    pixels=np.asarray(alpha)>120
    band=pixels[max(top,bottom-max(2,int((bottom-top)*.045))):bottom]
    groups=[g for g in runs(np.flatnonzero(band.any(axis=0))) if len(g)>=max(2,(r-l)*.008)]
    candidates=[float(np.median(g))/size[0] for g in groups]
    report["foot_candidates"]=[round(x,4) for x in candidates]
    legs=sorted((k for k in rig["bones"] if k.endswith("_shin")),key=lambda k:rig["bones"][k]["end"][0])
    # Fused or occluded feet must not all snap to the same blob.
    unused=candidates.copy()
    matched=0
    tolerance=(.30 if len(legs)==len(candidates) else .14)*(x1-x0)
    for name in legs:
        p=rig["bones"][name]["end"]
        nearest=min(unused,key=lambda x:abs(x-p[0]),default=None)
        if nearest is not None and abs(nearest-p[0])<tolerance:
            p[0]=round(nearest,5)
            unused.remove(nearest)
            matched+=1
    report["matched_feet"]=matched
    if matched<len(legs):
        report["notes"].append("Overlapping or lifted feet. Inspect the side-view pins in binding.html.")
    return report
