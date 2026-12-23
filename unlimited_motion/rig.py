"""Rest-space pivots, forward kinematics and contact-driven two-link IK."""
import math
import numpy as np
from .contact import reach


def preset(kind):
    bones = {}
    def bone(name, parent, start, end):
        bones[name] = {"parent":parent, "start":list(start), "end":list(end)}
    def leg(name, hip, knee, foot):
        bone(name, "body", hip, knee)
        bone(name+"_shin", name, knee, foot)
    if kind == "animal":
        bone("body", None, (.56,.56), (.70,.49))
        bone("head", "body", (.695,.48), (.89,.31))
        bone("tail", "body", (.407,.55), (.12,.39))
        leg("hind_far", (.46,.58),(.51,.73),(.445,.90))
        leg("fore_far", (.676,.57),(.637,.73),(.69,.90))
        leg("hind", (.43,.60),(.487,.745),(.418,.91))
        leg("fore", (.652,.585),(.62,.75),(.668,.91))
        bone("charm", "body", (.62,.49), (.619,.76))
    elif kind == "human":
        bone("body", None, (.5,.52),(.5,.29))
        bone("head","body",(.51,.29),(.53,.11))
        bone("arm_far","body",(.43,.33),(.28,.60))
        bone("arm","body",(.57,.32),(.63,.45))
        bone("forearm","arm",(.63,.45),(.72,.54))
        bone("hand","forearm",(.72,.54),(.75,.60))
        leg("hind",(.46,.55),(.42,.74),(.39,.94))
        leg("fore",(.55,.55),(.60,.74),(.60,.94))
    elif kind == "object":
        bone("body", None, (.5,.85),(.50,.45))
        bone("hinge","body",(.49,.42),(.5,.12))
        bone("charm","body",(.50,.43),(.53,.78))
    else:
        raise ValueError(f"Unknown rig kind {kind}")
    return {"version":1,"kind":kind,"bones":bones, "stride":.55 if kind=="animal" else .46,
            "amplitude":1.0}


def check_rig(rig):
    if rig.get("version") != 1 or rig.get("kind") not in ("human","animal","object"):
        raise ValueError("Unsupported rig version or kind")
    known = set()
    for name, b in rig["bones"].items():
        if (name == "body" and b["parent"] is not None) or (name != "body" and b["parent"] not in known):
            raise ValueError("List bones in parent-first order, with body as root")
        for p in (b["start"], b["end"]):
            if len(p)!=2 or not all(math.isfinite(n) and 0 <= n <= 1 for n in p):
                raise ValueError(f"Invalid normalized point on {name}")
        if b["start"] == b["end"]:
            raise ValueError(f"Zero length bone {name}")
        known.add(name)
    required = set(preset(rig["kind"])["bones"]) - {"forearm","hand"}
    if rig["kind"] == "human" and rig.get("framing") == "upper-body":
        required = {"body", "head", "arm", "arm_far"}
    if not required <= known:
        raise ValueError("This rig is missing an action joint")
    if not 0.05 <= rig["stride"] <= 2 or not 0 <= rig["amplitude"] <= 2:
        raise ValueError("Invalid stride or amplitude")


def turn(p, angle):
    c,s = math.cos(angle), math.sin(angle)
    x,y=p
    return np.array([[c,-s,x-c*x+s*y],[s,c,y-s*x-c*y],[0,0,1.]])


def mapped(m, pt):
    return m[:2,:2] @ pt + m[:2,2]


def heading(v):
    return math.atan2(v[1],v[0])


def _project_limb(start, end, base, tip):
    """Map a rest segment to its frontal projection without scaling its width."""
    axis=end-start
    delta=(tip-base)-axis
    matrix=np.eye(3)
    matrix[:2,:2]+=np.outer(delta,axis)/np.dot(axis,axis)
    matrix[:2,2]=base-matrix[:2,:2]@start
    return matrix


def poses(rig, size, travel, t, gesture, offsets=None, wrist=None, *, planted=False, compression=0):
    """travel is signed world displacement divided by the rendered actor height."""
    dim = np.array(size)
    pins = {k:(np.array(b["start"])*dim,np.array(b["end"])*dim) for k,b in rig["bones"].items()}
    if wrist is not None:
        bones = rig["bones"]
        if ("arm" not in bones or "forearm" not in bones or bones["forearm"]["parent"] != "arm"
                or bones["forearm"]["start"] != bones["arm"]["end"]):
            raise ValueError("wrist_track needs a connected arm and forearm at the elbow")
    phase = travel / rig["stride"]
    wave = math.sin(math.tau*phase)
    amp = rig["amplitude"]
    breath = math.sin(2.8*t)
    angles = {"body": 1.3*breath+gesture*1.8, "head":2*breath-15*gesture, "tail":8*math.sin(math.tau*phase-.55)+6*breath-12*gesture,
              "charm":7*math.sin(math.tau*phase-.8)+3*breath, "arm":-19*wave-50*gesture,
              "arm_far":17*wave+10*gesture, "forearm":-6*wave-21*gesture, "hand":3*breath, "hinge":-38*gesture+5*breath}
    offsets=offsets or {}
    if rig.get("hair_layers"):
        # A frontal mesh has two distinct sleeves. Do not stack the side-view
        # character's built-in one-arm wave on top of authored bilateral tracks.
        for joint in ("head","arm","arm_far","forearm","hand"):
            if joint in offsets or (joint in ("forearm","hand") and "arm" in offsets):
                angles[joint]=0
        if planted:
            angles["body"]=0
    mats = {}
    foot_phases = {"hind":0, "fore":.5, "hind_far":.53, "fore_far":.03}
    for k,b in rig["bones"].items():
        if k in mats:
            continue
        start,end=pins[k]
        parent=mats[b["parent"]] if b["parent"] else np.eye(3)
        if k == "arm" and wrist is not None:
            target, bend = wrist
            goal = mapped(np.linalg.inv(parent), np.array(target) * dim)
            tip = pins["forearm"][1]
            limb = reach(start, goal, np.linalg.norm(end - start), np.linalg.norm(tip - end),
                         bend, rest_direction=end - start)
            error = math.dist(limb.tip, goal) / size[1]
            if error > 1e-5:
                raise ValueError(f"Wrist contact out of reach at {t:.3f}s by {error:.2%} of actor height; move the root or target")
            alpha = heading(np.array(limb.joint) - start) - heading(end - start)
            beta = heading(np.array(limb.tip) - limb.joint) - heading(tip - end) - alpha
            mats[k] = parent @ turn(start, alpha)
            mats["forearm"] = mats[k] @ turn(end, beta)
        elif k in foot_phases:
            foot=pins[k+"_shin"][1]
            if planted:
                # In a frontal squat the knees move mostly toward camera. Project
                # the shortened segments with a small outward bend and fixed soles.
                base=mapped(parent,start)
                drop=min(compression*size[1],.3*np.linalg.norm(foot-start))
                goal=foot-[0,drop]
                side=-1 if k=="hind" else 1
                knee=end+.5*(base-start)+[side*1.45*drop,-.5*drop]
                thigh=turn(base,math.radians(offsets.get(k,0)))
                shin=turn(knee,math.radians(offsets.get(k+"_shin",0)))
                mats[k]=thigh @ _project_limb(start,end,base,knee)
                mats[k+"_shin"]=thigh @ shin @ _project_limb(end,foot,knee,goal)
                continue
            u=(phase+foot_phases[k])%1
            stride=rig["stride"]*size[1]
            # Heel spends half a cycle in stance. Swing matches stance velocity at both ends.
            shift=(.25-u)*stride
            lift=0.
            if u>.5:
                s=(u-.5)*2
                shift+=stride*(3*s*s-2*s*s*s)
                lift=-.09*size[1]*math.sin(math.pi*s)**2
            target=mapped(np.linalg.inv(parent),foot+np.array([shift,lift])*amp)
            a,b_len=np.linalg.norm(end-start),np.linalg.norm(foot-end)
            v=target-start
            dist=max(abs(a-b_len)+1.e-6,min(a+b_len-1.e-6,np.linalg.norm(v)))
            sign=1 if (end[0]-start[0])*(foot[1]-start[1])-(end[1]-start[1])*(foot[0]-start[0])>0 else -1
            offset=math.acos(np.clip((a*a+dist*dist-b_len*b_len)/(2*a*dist),-1,1))
            upper=heading(v)-sign*offset
            knee=start+a*np.array([math.cos(upper),math.sin(upper)])
            goal=start+dist*np.array([math.cos(heading(v)),math.sin(heading(v))])
            alpha=upper-heading(end-start)
            beta=heading(goal-knee)-heading(foot-end)-alpha
            mats[k]=parent @ turn(start,alpha+math.radians(offsets.get(k,0)))
            mats[k+"_shin"]=mats[k] @ turn(end,beta+math.radians(offsets.get(k+"_shin",0)))
        else:
            mats[k]=parent @ turn(start,math.radians(amp*angles.get(k,0)+offsets.get(k,0)))
    return mats, pins
