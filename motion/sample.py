"""Turn generated motion channels and wrist goals into deterministic poses."""
import json
import math
import sys

from unlimited_motion.contact import reach
from motion.score import Score


def sample(spec):
    if not isinstance(spec,dict) or len(spec)<5:
        raise ValueError("Expected at least five motion tracks")
    for track in spec.values():
        if not 2 <= len(track) <= 1000 or not all(len(key)==2 and all(math.isfinite(n) for n in key) for key in track):
            raise ValueError('Invalid track')
    take=dict(version=1, width=1280, height=720, fps=30, actor_height=320, foot_anchor=1,
              ground=655, transparent_bg=True, bone_tracks=spec,
              score=[dict(t=t,x=0,camera=0,zoom=1,lift=0,gesture=0) for t in [0,12]])
    score=Score(take)
    return dict(take=take, poses=[score.angles(i/30) for i in range(360)])


def solve(requests):
    if len(requests)!=360:
        raise ValueError('Missing goals')
    poses,errors=[],[]
    for batch in requests:
        result={}
        for name,values in batch.items():
            x,y,u,v,a,b,bend=values
            limb=reach((x,y),(u,v),a,b,bend)
            result[name]=[*limb.root,*limb.joint,*limb.tip]
            errors.append(math.dist(limb.tip,(u,v)))
        poses.append(result)
    return dict(poses=poses, max_error=max(errors), outside=sum(d>0.01 for d in errors))


if __name__=='__main__':
    data=json.load(sys.stdin)
    json.dump((solve if sys.argv[1]=='ik' else sample)(data),sys.stdout,allow_nan=False)
