"""Local Studio locomotion binding. No network or external model selection."""
import json
from pathlib import Path
import re
import subprocess
import sys


def wants_pickup(topic):
    """Explicit hand transfers only. A person walking past a prop needs no grip."""
    action = r"(?:捡起|拾起|拿起|提起|拎起|抓起|捡起来|拾起来|\bpick(?:s|ing|ed)? up\b)"
    topic = re.sub(r"(?:不要|不许|不|别|禁止|无需|没有|do not |don't )" + action, "", topic, flags=re.I)
    return bool(re.search(action + r"(?!精神|兴趣|勇气|往事|话题|诉讼|脚|腿|手臂|膝)", topic, re.I))


def wants_stride(topic):
    topic = re.sub(r'(?:不要|别|禁止|不能|不许)(?:再)?(?:走路|走动|跑步|跑动|跑|走)|跑道|走廊|走马灯', '', topic)
    return bool(re.search(r'走路|走起来|走动|走来|走开|走出|走进|走向|走到|走过|向[左右前]走|往[左右前]走|走[一二两三四几]|行走|迈步|散步|跑|跨过|跃过|跳过|步行|\b(walk|runn?|trott?|jogg?)(s|ing)?\b', topic, re.I))


def prepare(path, folder, topic):
    folder.mkdir(parents=True, exist_ok=True)
    report = folder / 'binding.json'
    root = Path(__file__).resolve().parents[1]
    python = root / '.venv-vision/bin/python'
    try:
        subprocess.run([str(python if python.exists() else sys.executable),
                        '-m', 'studio.auto_stride', str(Path(path).resolve()),
                        str(folder.resolve())], cwd=root, capture_output=True,
                       check=True, timeout=120)
        info = json.loads(report.read_text())
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        info = {'warnings': ['本地骨骼检测不可用 '+type(exc).__name__]}
        report.write_text(json.dumps(info, ensure_ascii=False))
    if info['warnings']:
        return None, info
    rig = json.loads((folder/'cycle.json').read_text())
    rig['run'] = bool(re.search(r'跑(?!道)|run|jog',topic,re.I))
    return rig, info


def paw_skin(rgba, p, anchor, scale, chains):
    """One continuous inverse displacement field across overlapping leg roots."""
    import cv2
    import numpy as np
    yy,xx = np.indices((400,480),dtype='f')
    x,y=(xx+480-anchor[0])/scale,(yy-anchor[1])/scale
    fields=[]
    for i,j,k in chains:
        u=np.clip((y-p[i,1])/(p[k,1]-p[i,1]),0,1)
        mid=np.clip((p[j,1]-p[i,1])/(p[k,1]-p[i,1]),.2,.8)
        a,b=np.minimum(u/mid,1),np.maximum(0,(u-mid)/(1-mid))
        center=p[i,0]+a*(p[j,0]-p[i,0])+b*(p[k,0]-p[j,0])
        width=max(8.,.105*(p[k,1]-p[i,1]))
        w=np.exp(-.5*((x-center)/width)**2)
        fields.append((j,k,a,b,w))
    total=sum(v[-1] for v in fields)+.0001

    def draw(q):
        d=q-p
        dx,dy=np.zeros_like(x),np.zeros_like(y)
        for j,k,a,b,w in fields:
            for axis,delta in enumerate((dx,dy)):
                delta+=(a*d[j,axis]+b*(d[k,axis]-d[j,axis]))*w/total
        return cv2.remap(rgba,(x-dx).astype('f'),(y-dy).astype('f'),cv2.INTER_LINEAR)
    return draw


def build(source, folder):
    import base64
    import cv2
    import numpy as np
    from PIL import Image
    from .auto_rig import bind, plan_gait, skin_layers, paint, GAITS, CHAINS
    with Image.open(source) as image:
        rgba, p, info = bind(image)
    frames = plan_gait(p, info)
    if info['warnings']:
        return info
    kind = info['kind']
    rig = dict(kind=kind, view=info['view'])
    if kind == 'human':
        # Sample inside the shoulder/hip polygon rather than the background.
        mask = np.zeros(rgba.shape[:2],np.uint8)
        cv2.fillConvexPoly(mask,cv2.convexHull(p[[5,6,11,12]].astype('int32')),1)
        pixels = rgba[(mask>0)&(rgba[:,:,3]>180),:3]
        if not len(pixels):
            raise ValueError('躯干不可见')
        rgb = np.median(pixels,axis=0)
        for field, factor in [('jacket',1),('shade',.72)]:
            rig[field] = '#'+bytes((rgb*factor).astype('uint8')).hex()
        legs = np.mean([np.linalg.norm(p[i]-p[k]) for i,j,k in CHAINS[kind]])
        rig['stride'] = float(np.clip(475*legs/rgba.shape[0],165,245))
    else:
        layers = skin_layers(rgba,p,kind)
        h,w = rgba.shape[:2]
        scale = min(400/w,325/h)
        anchor = np.array([720-w*scale/2,360-h*scale])
        rig['frames'] = []
        gaps = []
        # Pose landmarks are ankles. Register each sole from its own alpha mask.
        soles = {}
        for chain, patch, origin in layers:
            if chain:
                rows = np.where(patch[:,:,3]>128)[0]
                if len(rows):
                    soles[chain[-1]] = origin[1]+rows.max()+1
        if len(soles)!=4:
            raise ValueError("无法定位四只脚掌")
        stride = min(np.linalg.norm(p[i]-p[k]) for i,j,k in CHAINS[kind])
        stride *= GAITS[info['motion']][0]*info['attempts'][-1]['step_scale']
        direction = 1 if info['view']=='right' else -1
        # Centre the cycle between successive contacts. The stifle and carpus
        # retain the original bend instead of folding to absorb all toe lift.
        draw=paw_skin(rgba,p,anchor,scale,CHAINS[kind]) if info["motion"]=="paw" else None
        for sample in range(25):
            q=p.copy()
            for n,(i,j,k) in enumerate(CHAINS[kind]):
                u=(sample/24-GAITS[info['motion']][3][n])%1
                swing=np.clip((u-.6)/.4,0,1)
                dx=direction*stride*(.3-u+swing*swing*(3-2*swing))
                lift=.22*stride*np.sin(np.pi*swing)**2
                if sample==24:
                    dx=lift=0
                q[k]+=[dx,h-soles[k]-lift]
                q[j]+= .49*(q[k]-p[k])
                q[j,0]+= direction*(1 if n<2 else -1)*.33*lift
            if draw:
                from .auto_rig import detached_fraction
                dest=draw(q)
                gaps.append(detached_fraction((dest[:,:,3]>80).astype('uint8')))
            else:
                dest = np.zeros((400,480,4),np.uint8)
                gaps.append(paint(dest,layers,p,q-(q[0]-p[0]),scale,anchor))
            ok,buf = cv2.imencode('.png', cv2.cvtColor(dest,cv2.COLOR_RGBA2BGRA))
            if not ok or not dest[:,:,3].any():
                raise ValueError('空帧')
            rig['frames'].append('data:image/png;base64,'+base64.b64encode(buf).decode())
        info['max_gap'] = float(max(gaps))
        if max(gaps)>.025:
            info['warnings'].append('检测到肢体分离')
            return info
        rig["rest"]=rig["frames"].pop()
        rig.update(stride=float(stride/h),
                   height=h*scale)
    (folder/'cycle.json').write_text(json.dumps(rig))
    Image.fromarray(rgba).save(folder/'bound.png')
    return info


if __name__ == '__main__':
    folder = Path(sys.argv[2])
    try:
        result = build(sys.argv[1],folder)
    except ValueError as exc:
        result = {'warnings':[str(exc)]}
    (folder/'binding.json').write_text(json.dumps(result,ensure_ascii=False))
