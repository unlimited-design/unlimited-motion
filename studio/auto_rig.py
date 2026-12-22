"""Offline single-actor pose and gait workbench. No downloads or remote inference."""
from functools import lru_cache
from pathlib import Path
import json
import math
import cv2
import numpy as np
from PIL import Image, ImageOps

CACHE = Path.home()/".cache/rtmlib/hub/checkpoints"
ANIMALS = set(range(15,24))
CHAINS = {
    "human": [(11,13,15),(12,14,16)],
    "animal": [(5,6,7),(8,9,10),(11,12,13),(14,15,16)]
}


@lru_cache(maxsize=3)
def model(name):
    from rtmlib import YOLOX, ViTPose, RTMPose
    cls, filename, size = {
        "det": (YOLOX,"yolox_m.onnx",(640,640)),
        "human": (RTMPose,"rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.onnx",(192,256)),
        "animal": (ViTPose,"vitpose-b-apt36k.onnx",(192,256)),
    }[name]
    path=CACHE/filename
    if not path.is_file():
        raise FileNotFoundError(f"缺少本地模型 {filename}")
    kw={"det_mode":"multiclass"} if name=="det" else {"to_openpose":False}
    return cls(str(path),model_input_size=size,device="cpu",backend="onnxruntime",**kw)


def detect(image):
    rgba=ImageOps.exif_transpose(image).convert("RGBA")
    rgba.thumbnail((960,960))
    rgb=Image.new("RGB",rgba.size,"white")
    rgb.paste(rgba,mask=rgba.getchannel("A"))
    bgr=cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2BGR)
    for pad in (40, 150):
        padded=cv2.copyMakeBorder(bgr,pad,pad,pad,pad,cv2.BORDER_CONSTANT,value=(255,255,255))
        boxes,classes=model("det")(padded)
        actors=[(b,int(c)) for b,c in zip(boxes,classes) if c==0 or c in ANIMALS]
        if actors:
            break
    if len(actors)!=1:
        raise ValueError("检测到多个角色，请先裁成单主体" if actors else "未检出可绑定的人物或四足动物")
    box,category=actors[0]
    kind="human" if category==0 else "animal"
    pts,scores=model(kind)(padded,bboxes=[box])
    if len(pts)!=1:
        raise ValueError("未检出完整姿态")
    return rgba,kind,category,np.asarray(pts[0],float)-pad,np.asarray(scores[0],float),np.array(box[:4])-pad


def facing(kind, points):
    if kind=="animal":
        delta=points[3,0]-points[4,0]
        if abs(delta)<.32*np.linalg.norm(points[3]-points[4])+1:
            return "unknown"
    else:
        torso=np.linalg.norm(points[[5,6]].mean(0)-points[[11,12]].mean(0))
        if abs(points[5,0]-points[6,0])>.38*torso:
            return "front"
        delta=points[0,0]-points[[3,4],0].mean()
        if abs(delta)<.035*torso:
            return "unknown"
    return "right" if delta>0 else "left"


def cutout(im,box):
    a=np.asarray(im).copy()
    if np.mean(a[:,:,3]<50)>.04:
        return a,"alpha"
    h,w=a.shape[:2]
    x,y,x2,y2=map(int,box)
    x,y=max(1,x-8),max(1,y-8)
    rect=x,y,min(w-1,x2+8)-x,min(h-1,y2+8)-y
    if min(rect[2:])<24:
        raise ValueError("角色过小，无法分离背景")
    mask=np.zeros((h,w),np.uint8)
    cv2.grabCut(a[:,:,:3].copy(),mask,rect,None,None,4,cv2.GC_INIT_WITH_RECT)
    a[:,:,3]=(mask%2)*255
    return a,"GrabCut"


def segments(kind):
    body=[(5,6),(5,11),(6,12),(11,12),(0,5)] if kind=="human" else [(3,4),(2,3),(5,11),(8,14)]
    return body+[(a,b) for i,j,k in CHAINS[kind] for a,b in ((i,j),(j,k))]+(
        [(5,7),(7,9),(6,8),(8,10)] if kind=="human" else [])


def inspect_pose(kind,p,s,rgba):
    warnings=[]
    ids=sorted({k for seg in segments(kind) for k in seg})
    if not np.isfinite(p[ids]).all() or not np.isfinite(s[ids]).all():
        raise ValueError("姿态坐标无效")
    if min(s[ids])<.35:
        warnings.append("关键点置信度不足")
    if facing(kind,p)=="unknown":
        warnings.append("朝向不明确")
    h,w=rgba.shape[:2]
    visible=cv2.dilate((rgba[:,:,3]>70).astype(np.uint8),np.ones((17,17),np.uint8))
    if any(not (0<=x<w and 0<=y<h and visible[y,x]) for x,y in p[ids].astype(int)):
        warnings.append("关节位于轮廓外或肢体被裁切")
    for i,j,k in CHAINS[kind]:
        if min(np.linalg.norm(p[i]-p[j]),np.linalg.norm(p[j]-p[k]))<.023*h or p[k,1]-p[i,1]<.075*h:
            warnings.append("腿部折叠或不可见")
    for i,(_,_,k) in enumerate(CHAINS[kind]):
        for _,_,other in CHAINS[kind][:i]:
            if np.linalg.norm(p[k]-p[other])<.022*h:
                warnings.append("脚掌重叠，无法区分支撑腿")
    return list(dict.fromkeys(warnings))


# Stride and lift are relative to leg length. Phase order follows CHAINS.
GAITS={
    "march": (0., .18, .58, (0.,.5)),
    "walk": (.49, .16, .6, (0.,.5)),
    "paw": (.43, .135, .64, (0.,.5,.25,.75)),
    "long": (.49, .18, .58, (0.,.5,.25,.75)),
}


def gait_for(p,kind,view):
    if kind=="human":
        return "march" if view=="front" else "walk"
    span=np.linalg.norm(p[[5,8]].mean(0)-p[[11,14]].mean(0))
    legs=np.median([np.linalg.norm(p[i]-p[k]) for i,j,k in CHAINS[kind]])
    return "long" if legs>1.12*span else "paw"


def bind(image, estimate=None):
    if estimate is None:
        im,kind,category,p,s,box=detect(image)
    else:
        import io
        im = ImageOps.exif_transpose(image).convert("RGBA")
        im.thumbnail((960,960))
        buf = io.BytesIO()
        im.info.clear()
        im.save(buf,"PNG")
        result = estimate(buf.getvalue())
        kind, category = result["kind"], None
        scale = (np.array(im.size)-1)/1000
        p = np.asarray(result["points"],float)*scale
        s = np.asarray(result["scores"],float)
        box = np.asarray(result["box"],float)*np.tile(scale,2)
    rgba,matte=cutout(im,box)
    direction=facing(kind,p)
    warnings=inspect_pose(kind,p,s,rgba)
    chains=CHAINS[kind]
    ids=sorted({i for seg in segments(kind) for i in seg})
    return rgba,p[:17],dict(kind=kind,category=category,view=direction,matte=matte,
        detector=result["model"] if estimate else "YOLOX-M",
        pose=result["model"] if estimate else ("RTMW-DW 133" if kind=="human" else "ViTPose APT36K"),
        canvas=list(im.size),points=p[:17].round(3).tolist(),scores=s[:17].round(3).tolist(),
        bones=segments(kind),chains=chains,warnings=warnings,
        min_score=round(float(min(s[ids])),3),motion=gait_for(p,kind,direction))


def motion(p,kind,view,fps=24,step_scale=1.0):
    """Generate continuous plant intervals in world space, including both rests."""
    chains=CHAINS[kind]
    sign={"front":0,"right":1,"left":-1}[view]
    length=min(np.linalg.norm(p[i]-p[k]) for i,j,k in chains)
    step,lift,duty,offsets=GAITS[gait_for(p,kind,view)]
    stride=sign*step*length*step_scale
    ground=float(np.median([p[k,1] for _,_,k in chains]))
    cycles=3
    for frame in range(4*fps):
        time=frame/fps
        phase=np.clip(time-.4,0,cycles)
        root=phase*stride
        weight=min(1,phase*4,(cycles-phase)*4)
        bob=.028*length*weight*(1-math.cos(4*math.pi*phase))
        q=p+[root,bob]
        swing=weight*math.sin(2*math.pi*phase)
        if kind=="human" and view=="front":
            # Move towards the supporting ankle before the opposite leg peaks.
            # Limit sway for unusually wide stances and ease back to the rest pose.
            sway=np.clip(.34*(p[15,0]-p[16,0]),-.14*length,.14*length)
            q[:,0]+=sway*swing*step_scale
            bob*=.45
            q[:,1]=p[:,1]+bob
        planted=[]
        for idx,(i,j,k) in enumerate(chains):
            offset=offsets[idx]
            start=math.floor(phase-offset)+offset
            swing_start=max(0.,start+duty)
            swing_end=min(cycles,start+1.)
            u=np.clip((phase-swing_start)/max(1e-8,swing_end-swing_start),0,1)
            # The first and last contacts never extrapolate beyond the path.
            def contact(t):
                if t<=0:
                    return 0.
                if t+duty>=cycles:
                    return float(cycles)
                return t+duty/2
            a,b=contact(start),contact(start+1)
            foot=a+(b-a)*u*u*(3-2*u)
            height=lift*length*step_scale*math.sin(math.pi*u)**2*weight
            q[k]=p[k]+[stride*foot,-height]
            if kind=="animal":
                q[k,1]=ground-height
                # Preserve the original spacing of paired feet at rest.
                pair=chains[2*(idx//2):2*(idx//2)+2]
                shift=np.mean([p[a,0]-p[c,0] for a,_,c in pair])
                q[k,0]+=.44*shift
            if u==0 or weight==0:
                planted.append(k)
            # Preserve the knee's rest bend and solve a two-link chain.
            v=q[k]-q[i]
            dist=max(.001,np.linalg.norm(v))
            axis=v/dist
            side=np.array([axis[1],-axis[0]])
            l1,l2=np.linalg.norm(p[i]-p[j]),np.linalg.norm(p[j]-p[k])
            along=np.clip((dist*dist+l1*l1-l2*l2)/(2*dist),0,dist)
            bend=math.sqrt(max(0,l1*l1-along*along))
            rest=p[j]-(p[i]+p[k])/2
            handed=1 if rest[0]>=0 else -1
            if sign==0:
                shift=(q[i]-p[i]+q[k]-p[k])/2
                q[j]=p[j]+shift+[handed*.12*height,0]
            else:
                target=q[i]+axis*along+side*bend*handed
                q[j]=target
        if kind=="human":
            for i,j,k,direction in [(5,7,9,1),(6,8,10,-1)]:
                angle=direction*swing*.22 if sign else swing*.045
                c,s=math.cos(angle),math.sin(angle)
                q[[j,k]]=q[i]+(p[[j,k]]-p[i])@np.array([[c,s],[-s,c]])
                if not sign:
                    # A forward swing foreshortens the forearm in front view.
                    reach=max(0.,direction*swing)**2
                    q[j,1]-=.025*reach*(p[j,1]-p[i,1])
                    q[k,1]-=.15*reach*(p[k,1]-p[i,1])
        yield q,planted


def preflight(p,frames,kind):
    slip=stretch=penetration=0.
    last=None
    for q,plant in frames:
        if not np.isfinite(q).all():
            raise ValueError("关节轨迹无效")
        if last:
            for k in set(plant)&set(last[1]):
                slip=max(slip,float(np.linalg.norm(q[k]-last[0][k])))
        for i,j,k in CHAINS[kind]:
            penetration=max(penetration,float(q[k,1]-(np.median([p[c,1] for _,_,c in CHAINS[kind]]) if kind=="animal" else p[k,1])))
            for a,b in ((i,j),(j,k)):
                ratio=np.linalg.norm(q[b]-q[a])/max(.001,np.linalg.norm(p[b]-p[a]))
                stretch=max(stretch,float(ratio-1))
        last=q,plant
    return dict(slip_px=round(slip,3),stretch=round(stretch,4),floor_px=round(penetration,3))


def _bind_hanging_hands(index, mask, p):
    """Keep the visible hand with its wrist even when fingertips are closer to the thigh."""
    h, w = mask.shape
    for elbow, wrist in ((7, 9), (8, 10)):
        x, y = np.rint(p[wrist]).astype(int)
        length = np.linalg.norm(p[wrist] - p[elbow])
        if not (0 <= x < w and 0 <= y < h) or y - p[elbow, 1] < .5 * length:
            continue
        top = max(0, y - round(.1 * length))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask[top:].astype(np.uint8))
        label = labels[y - top, x]
        if not label:
            continue
        left, start, width, height, _ = stats[label]
        # A hand touching a hip or a prop cannot be isolated by connectivity.
        if width > .75 * length or height > length or top + start + height >= h:
            continue
        rows = slice(start, start + height)
        cols = slice(left, left + width)
        region = index[top:][rows, cols]
        region[labels[rows, cols] == label] = segments("human").index((elbow, wrist))


def weights(p,kind,w,h,_mask):
    """Map each pixel to a bone and its longitudinal coordinate in rest space."""
    y,x=np.indices((h,w),dtype=np.float32)
    cost=np.full((h,w),np.inf)
    index=np.zeros((h,w),np.uint8)
    for n,(a,b) in enumerate(segments(kind)):
        dx,dy=p[b]-p[a]
        u=np.clip(((x-p[a,0])*dx+(y-p[a,1])*dy)/max(1,dx*dx+dy*dy),0,1)
        d=(x-p[a,0]-dx*u)**2+(y-p[a,1]-dy*u)**2
        if n<(5 if kind=="human" else 4):
            d*=.65
        mask=d<cost
        index[mask]=n
        cost[mask]=d[mask]
    if kind=="human":
        _bind_hanging_hands(index, _mask, p)
    if kind=="animal":
        # Keep each continuous shank on one bone even when the model locates
        # the knee off-centre. Do not reassign a fused silhouette or the tail.
        for first in (0,2):
            pair=CHAINS[kind][first:first+2]
            for row in range(max(0,int(max(p[i,1] for i,j,k in pair))),h):
                edges=np.flatnonzero(np.diff(np.r_[0,_mask[row],0]))
                spans=list(zip(edges[::2],edges[1::2]))
                centers=[np.interp(row,p[[i,j,k],1],p[[i,j,k],0]) for i,j,k in pair]
                choices=[]
                for cx in centers:
                    nearby=[(max(l-cx,cx-r,0),l,r) for l,r in spans if r-l>2]
                    if not nearby or min(nearby)[0]>.055*w:
                        break
                    _,l,r=min(nearby)
                    choices.append((l,r))
                if len(choices)<2:
                    continue
                if choices[0]==choices[1]:
                    l,r=choices[0]
                    if r-l>.31*w or not l<min(centers)<max(centers)<r:
                        continue
                    mid=int(np.mean(centers))
                    choices=[(l,mid),(mid,r)]
                    if centers[0]>centers[1]:
                        choices.reverse()
                for off,(l,r) in enumerate(choices):
                    if r-l<.19*w:
                        index[row,l:r]=4+(first+off)*2+1
    return index


def draw_pose(rgb,q,kind,plant):
    for i,(a,b) in enumerate(segments(kind)):
        x,y=[tuple(np.rint(q[k]).astype(int)) for k in (a,b)]
        cv2.line(rgb,x,y,(18,38,59),5,cv2.LINE_AA)
        cv2.line(rgb,x,y,(54,217,206) if i%4<2 else (255,175,54),2,cv2.LINE_AA)
        for xy,k in [(x,a),(y,b)]:
            cv2.circle(rgb,xy,4,(16,35,50),-1,cv2.LINE_AA)
            cv2.circle(rgb,xy,3,(61,226,130) if k in plant else (255,255,255),-1,cv2.LINE_AA)


def skin_layers(rgba,p,kind):
    """One continuous texture per limb, feathering the motion at joints."""
    h,w=rgba.shape[:2]
    chains=CHAINS[kind]+([(5,7,9),(6,8,10)] if kind=="human" else [])
    allocation=weights(p,kind,w,h,rgba[:,:,3]>32)
    union=np.zeros((h,w),np.uint8)
    layers=[]
    first=5 if kind=="human" else 4
    for idx,(i,j,k) in enumerate(chains):
        part=((allocation>=first+2*idx)&(allocation<first+2*idx+2)&(rgba[:,:,3]>32)).astype(np.uint8)
        if kind=="animal":
            # Keep any hanging tail outside the limb's reachable corridor.
            yy,xx=np.indices((h,w),dtype=np.float32)
            distance=np.full((h,w),np.inf)
            for a,b in ((i,j),(j,k)):
                v=p[b]-p[a]
                u=np.clip(((xx-p[a,0])*v[0]+(yy-p[a,1])*v[1])/max(1,v@v),0,1)
                distance=np.minimum(distance,np.hypot(xx-p[a,0]-u*v[0],yy-p[a,1]-u*v[1]))
            part[distance>max(14,.095*h)]=0
        # Only the component that contains the limb is allowed to move.
        count,labels,stats,_=cv2.connectedComponentsWithStats(part)
        if count<2:
            continue
        part=(labels==1+np.argmax(stats[1:,4])).astype(np.uint8)
        union|=part
        layers.append(((i,j,k),part))
    result = []

    def _append_crop(chain, mask):
        x, y, W, H = cv2.boundingRect(mask)
        if W * H == 0:
            return
        crop = rgba[y:y + H, x:x + W].copy()
        crop[:, :, 3] *= mask[y:y + H, x:x + W]
        result.append((chain, crop, np.array([x, y])))

    torso = ((union == 0) & (rgba[:, :, 3] > 32)).astype(np.uint8)
    torso_mask = cv2.dilate(torso, np.ones((9, 9), np.uint8))
    torso_mask[rgba[:, :, 3] == 0] = 0
    if kind == "animal":
        # Keep seam overlap at the shoulder, never copy the moving
        # upper limb onto the static chest below the joint.
        for (i, j, k), part in layers:
            top = int(p[i, 1] + .08 * (p[k, 1] - p[i, 1]))
            torso_mask[top:][part[top:] > 0] = 0
    for i, j, k in chains:
        nearby = allocation == segments(kind).index((j, k))
        torso_mask[nearby & (union > 0)] = 0
    _append_crop(None, torso_mask)

    for chain, source in layers:
        mask = cv2.dilate(source, np.ones((9, 9), np.uint8))
        if kind == "animal":
            i, j, k = chain
            # Dilation is for shoulder overlap only. Keep the exact limb
            # silhouette below it, including the space between adjacent feet.
            cut = int(p[i, 1] + .06 * (p[k, 1] - p[i, 1]))
            mask[cut:] = source[cut:]
            n = chains.index(chain)
            # Never borrow neighbouring paw pixels to fill a joint seam.
            y0 = int(p[i, 1])
            below = mask[y0:]
            below[(union[y0:] > 0) & (allocation[y0:] != 4 + 2 * n) & (allocation[y0:] != 5 + 2 * n)] = 0
        _append_crop(chain, mask)
    return result


def detached_fraction(mask):
    # Ignore single pixel resampling gaps and small disconnected speckles.
    merged=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(merged)
    areas=stats[1:,cv2.CC_STAT_AREA]
    return 1.0-float(areas.max()/areas.sum()) if areas.size else 1.0


def paint(dest,layers,p,q,scale,right):
    coverage=np.zeros(dest.shape[:2],np.uint8)
    # Inverse skinning, with displacement interpolated along the limb rather
    # than independent rotating cutouts on opposite sides of each knee.
    for chain,patch,origin in layers:
        anchor=right+(origin+q[0]-p[0])*scale-[480,0]
        margin=50 if chain else 2
        x,y=np.maximum(0,np.floor(anchor).astype(int)-margin)
        x2,y2=np.minimum([480,400],np.ceil(anchor+np.array(patch.shape[1::-1])*scale).astype(int)+margin)
        if x2<=x or y2<=y:
            continue
        yy,xx=np.indices((y2-y,x2-x),dtype=np.float32)
        xx+=x+480-right[0]
        yy+=y-right[1]
        if chain:
            i,j,k=chain
            v=q[k]-q[i]
            u=((xx/scale-q[i,0])*v[0]+(yy/scale-q[i,1])*v[1])/max(v@v,1)
            mid=np.clip(((q[j]-q[i])@v)/max(v@v,1),.2,.8)
            if chain in CHAINS["animal"] and q[i,1]<q[j,1]<q[k,1]:
                # Row-wise inverse mapping keeps a bent paw from folding
                # over its shin when its resting axis is oblique.
                u=(yy/scale-q[i,1])/(q[k,1]-q[i,1])
                mid=(q[j,1]-q[i,1])/(q[k,1]-q[i,1])
            r=np.clip(u/mid,0,1)
            s=np.clip((u-mid)/(1-mid),0,1)
            d=q-p
            dx=d[i,0]+r*(d[j,0]-d[i,0])+s*(d[k,0]-d[j,0])
            dy=d[i,1]+r*(d[j,1]-d[i,1])+s*(d[k,1]-d[j,1])
        else:
            dx,dy=q[0]-p[0]
        part=cv2.remap(patch,(xx/scale-dx-origin[0]).astype('f'),(yy/scale-dy-origin[1]).astype('f'),cv2.INTER_LINEAR)
        coverage[y:y2,x:x2]|=(part[:,:,3]>80).astype(np.uint8)
        alpha=part[:,:,3:]/255.
        roi=dest[y:y2,x:x2]
        if roi.shape[2]==4:
            back=roi[:,:,3:]/255.*(1-alpha)
            combined=alpha+back
            roi[:,:,:3]=(roi[:,:,:3]*back+part[:,:,:3]*alpha)/np.maximum(combined,1e-8)
            roi[:,:,3:]=combined*255
        else:
            roi[:]=roi*(1-alpha)+part[:,:,:3]*alpha
    return detached_fraction(coverage)


def render(rgba,p,m,frames,target):
    import subprocess
    kind=m["kind"]
    h,w=rgba.shape[:2]
    dx=frames[-1][0][0,0]-p[0,0]
    scale=min(318/h,470/(w+abs(dx)))
    left=np.array([240-w*scale/2,368-h*scale])
    right=left+[480-dx*scale/2,0]
    base=np.full((400,960,3),(233,240,245),np.uint8)
    base[:,479:481]=[198,213,221]
    for x,label in [(20,"01   REST / "+kind.upper()),(500,"02   "+m["motion"].upper()+" / "+m["view"].upper())]:
        cv2.putText(base,label,(x,29),cv2.FONT_HERSHEY_SIMPLEX,.52,(28,56,78),1,cv2.LINE_AA)
    still=cv2.warpAffine(rgba,np.array([[scale,0,left[0]],[0,scale,left[1]]]),(480,400))
    mask=still[:,:,3:]/255
    base[:,:480]=still[:,:,:3]*mask+base[:,:480]*(1-mask)
    draw_pose(base,p*scale+left,kind,[])
    layers=skin_layers(rgba,p,kind)
    proc=subprocess.Popen(["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","960x400",
        "-r","24","-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(target)],stdin=subprocess.PIPE)
    try:
        gaps=[]
        for q,plant in frames:
            rgb=base.copy()
            gaps.append(paint(rgb[:,480:],layers,p,q,scale,right))
            draw_pose(rgb,q*scale+right,kind,plant)
            proc.stdin.write(rgb.tobytes())
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("预览编码失败")


    m["silhouette"]={"detached_max": round(max(gaps),5),
                     "flagged_frames":[i for i,gap in enumerate(gaps) if gap>.005]}


def plan_gait(p,m):
    frames=[]
    if not m["warnings"]:
        m["attempts"]=[]
        for factor in (1.,.8,.6):
            frames=list(motion(p,m["kind"],m["view"],step_scale=factor))
            qa=m["checks"]=preflight(p,frames,m["kind"])
            m["attempts"].append(dict(step_scale=factor,**qa))
            if qa["stretch"]<=.12 or qa["slip_px"]>1 or qa["floor_px"]>1:
                break
        if qa["slip_px"]>1 or qa["floor_px"]>1 or qa["stretch"]>.18:
            m["warnings"].append("预检发现滑步、地面穿透或腿部过伸")
    return frames


def build(image,out,*,estimate=None):
    out.mkdir(parents=True,exist_ok=False)
    rgba,p,m=bind(image) if estimate is None else bind(image,estimate)
    frames=plan_gait(p,m)
    overlay=np.array(Image.fromarray(rgba).convert("RGB"))
    draw_pose(overlay,p,m["kind"],[])
    Image.fromarray(overlay).save(out/"pins.png")
    if not m["warnings"]:
        render(rgba,p,m,frames,out/"preview.mp4")
        m["frames"]=[dict(points=q.round(2).tolist(),plant=plant) for q,plant in frames]
        m["fps"]=24
    (out/"rig.json").write_text(json.dumps(m,ensure_ascii=False))
    return {k:v for k,v in m.items() if k!="frames"}


if __name__=="__main__":
    import sys
    print(build(Image.open(sys.argv[1]),Path(sys.argv[2])))


def analyze_upload(raw,*,estimate=None):
    """Return inline artifacts only. Never publish private inputs to /media."""
    import base64
    import io
    import tempfile
    with Image.open(io.BytesIO(raw)) as image, tempfile.TemporaryDirectory() as tmp:
        if image.width*image.height>16_000_000 or image.format not in ("JPEG","PNG","WEBP"):
            raise ValueError("请使用 1600 万像素以内的 PNG、JPEG 或 WebP")
        out=Path(tmp)/"analysis"
        info=build(image,out,estimate=estimate) if estimate else build(image,out)
        for file,mime in [("pins.png","image/png"),("rig.json","application/json"),("preview.mp4","video/mp4")]:
            if (out/file).exists():
                info[file]="data:"+mime+";base64,"+base64.b64encode((out/file).read_bytes()).decode()
        return info
