"""Rebuild this portrait's matte, or its optional offline contour-traced preview."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
# Artist's rough silhouette in a half-resolution view. GrabCut refines the boundary.
OUTLINE = [(168,150),(167,132),(173,109),(190,92),(205,83),(221,82),(231,71),
           (244,67),(245,71),(238,76),(259,75),(271,81),(271,86),(263,85),
           (278,96),(288,121),(291,137),(283,139),(278,153),(285,156),(289,165),
           (285,177),(276,182),(271,183),(267,195),(257,207),(250,213),(251,221),
           (258,226),(289,234),(308,242),(320,255),(332,280),(350,315),(364,335),
           (342,349),(345,373),(342,401),(335,432),(331,448),(335,454),(330,469),
           (323,477),(325,500),(326,562),(151,562),(151,490),(149,480),(140,459),
           (132,430),(123,398),(118,377),(120,346),(100,342),(112,307),(126,268),
           (138,247),(151,240),(192,227),(205,223),(208,212),(196,205),(187,193),
           (183,184),(176,184),(168,178),(165,167),(168,158),(176,154)]
# Negative space between the elbow and shirt. It is surrounded by the silhouette.
GAPS = [[(158,356),(162,375),(166,398),(165,424),(161,413),(156,379)],
        [(308,353),(311,355),(310,380),(307,410),(307,382)],
        [(244,534),(247,537),(248,562),(242,562)]]


def isolate():
    rgba = np.array(Image.open(HERE / "input.png").convert("RGBA"))
    rgb = rgba[:, :, :3].copy()
    rough = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillPoly(rough, [np.int32(OUTLINE) * 2], 255)
    for gap in GAPS:
        cv2.fillPoly(rough, [np.int32(gap) * 2], 0)
    shape = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    mask = np.full(rough.shape, cv2.GC_BGD, np.uint8)
    mask[cv2.dilate(rough, shape) > 0] = cv2.GC_PR_BGD
    mask[rough > 0] = cv2.GC_PR_FGD
    mask[cv2.erode(rough, shape) > 0] = cv2.GC_FGD
    mask[rgba[:, :, 3] == 0] = cv2.GC_BGD
    cv2.setRNGSeed(808)
    cv2.grabCut(rgb, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    alpha = (mask & 1) * 255
    alpha = cv2.GaussianBlur(alpha, (3, 3), .55)
    rgba[:, :, 3] = np.minimum(alpha, rgba[:, :, 3])
    image = Image.fromarray(rgba)
    image.crop(image.getbbox()).save(HERE / "subject.png")


def trace():
    """Fit a colour mesh to the cutout. Every SVG triangle is an editable path."""
    image = Image.open(HERE / "subject.png").convert("RGBA")
    w, h = image.size
    rgb = np.array(image)[:, :, :3].copy()
    mask = np.asarray(image.getchannel("A")) >= 128
    # Smooth the shading gently. Keep the eye highlights, frames and lettering sharp.
    filtered = cv2.bilateralFilter(rgb, 5, 7, 4)
    gray = cv2.cvtColor(filtered, cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(gray, 21, 62)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    points = {(0,0), (w-1,0), (w-1,h-1), (0,h-1)}
    def grid(x0,y0,x1,y1,step):
        for y in range(y0,y1,step):
            for x in range(x0 + (step//2 if (y-y0)//step%2 else 0),x1,step):
                points.add((x,y))
    grid(0,0,w,h,12)
    grid(140,130,367,211,3)   # Eyes and eyeglass rims
    grid(168,587,380,629,3)   # Sweet Dreams lettering
    grid(205,215,325,258,4)   # Mouth
    # Points on both sides of an image edge keep triangles from spanning strong contrasts.
    for y,x in zip(*np.where(edge)):
        if (int(x) + 2*int(y)) % 3:
            continue
        nx,ny=float(dx[y,x]),float(dy[y,x])
        length = max(.001,np.hypot(nx,ny))
        for d in (-1.3,0,1.3):
            xx=int(round(x+d*nx/length)); yy=int(round(y+d*ny/length))
            if 0<=xx<w and 0<=yy<h:
                points.add((xx,yy))
    outlines, _ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    loops = []
    for contour in outlines:
        pts=cv2.approxPolyDP(contour,.4,True).reshape(-1,2)
        if len(pts)>=3:
            loops.append("M"+" ".join(f"{x},{y}" for x,y in pts)+"Z")
            points.update(map(tuple,pts.tolist()))
    silhouette="".join(loops)
    mesh=cv2.Subdiv2D((0,0,w,h))
    for x,y in sorted(points):
        mesh.insert((float(x),float(y)))
    tris=np.rint(mesh.getTriangleList().reshape(-1,3,2)).astype(int)
    cx=tris[:,:,0]; cy=tris[:,:,1]
    tris=tris[(cx.min(axis=1)>=0)&(cx.max(axis=1)<w)&(cy.min(axis=1)>=0)&(cy.max(axis=1)<h)]
    mid=tris.mean(axis=1)
    pos=np.rint(mid).astype(int)
    keep=mask[pos[:,1],pos[:,0]]
    tris,mid=tris[keep],mid[keep]
    # Interior quadrature excludes colours from the opposite side of a traced edge.
    sample=np.rint(.43*tris+.57*mid[:,None,:]).astype(int)
    colors=filtered[sample[:,:,1],sample[:,:,0]].mean(axis=1).round().astype(int)
    groups={}
    for tri,c in zip(tris,colors):
        color="#%02x%02x%02x" % tuple(c)
        groups.setdefault(color,[]).append("M"+" ".join(f"{x},{y}" for x,y in tri)+"Z")
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
         '<title>Sweet Dreams portrait — local colour mesh</title>',
         f'<defs><clipPath id="person"><path d="{silhouette}" clip-rule="evenodd"/></clipPath></defs>',
         '<g clip-path="url(#person)" stroke-linejoin="round" stroke-width=".70">']
    for color,paths in groups.items():
        svg.append(f'<path fill="{color}" stroke="{color}" d="{"".join(paths)}"/>')
    (HERE/"contours.svg").write_text("\n".join(svg+["</g>","</svg>"])+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contours", action="store_true", help="also export the geometric preview SVG")
    args = parser.parse_args()
    isolate()
    if args.contours:
        trace()
