"""Rest-space pivots, forward kinematics and contact-driven two-link IK."""
import math
import numpy as np
from unlimited_motion.contact import reach


def preset(kind):
    bones = {}
    def bone(name, parent, start, end):
        bones[name] = {"parent": parent, "start": list(start), "end": list(end)}
    def leg(name, hip, knee, foot):
        bone(name, "body", hip, knee)
        bone(name + "_shin", name, knee, foot)
    if kind == "animal":
        bone("body", None, (.56, .56), (.70, .49))
        bone("head", "body", (.695, .48), (.89, .31))
        bone("tail", "body", (.407, .55), (.12, .39))
        leg("hind_far", (.46, .58), (.51, .73), (.445, .90))
        leg("fore_far", (.676, .57), (.637, .73), (.69, .90))
        leg("hind", (.43, .60), (.487, .745), (.418, .91))
        leg("fore", (.652, .585), (.62, .75), (.668, .91))
        bone("charm", "body", (.62, .49), (.619, .76))
    elif kind == "human":
        bone("body", None, (.5, .52), (.5, .29))
        bone("head", "body", (.51, .29), (.53, .11))
        bone("arm_far", "body", (.43, .33), (.28, .60))
        bone("arm", "body", (.57, .32), (.63, .45))
        bone("forearm", "arm", (.63, .45), (.72, .54))
        bone("hand", "forearm", (.72, .54), (.75, .60))
        leg("hind", (.46, .55), (.42, .74), (.39, .94))
        leg("fore", (.55, .55), (.60, .74), (.60, .94))
    elif kind == "object":
        bone("body", None, (.5, .85), (.50, .45))
        bone("hinge", "body", (.49, .42), (.5, .12))
        bone("charm", "body", (.50, .43), (.53, .78))
    else:
        raise ValueError(f"Unknown rig kind {kind}")
    return {"version": 1, "kind": kind, "bones": bones, "stride": .55 if kind == "animal" else .46,
            "amplitude": 1.0}


def check_rig(rig):
    if rig.get("version") != 1 or rig.get("kind") not in ("human", "animal", "object"):
        raise ValueError("Unsupported rig version or kind")
    known = set()
    for name, b in rig["bones"].items():
        if (name == "body" and b["parent"] is not None) or (name != "body" and b["parent"] not in known):
            raise ValueError("List bones in parent-first order, with body as root")
        for p in (b["start"], b["end"]):
            if len(p) != 2 or not all(math.isfinite(n) and 0 <= n <= 1 for n in p):
                raise ValueError(f"Invalid normalized point on {name}")
        if b["start"] == b["end"]:
            raise ValueError(f"Zero length bone {name}")
        known.add(name)
    required = set(preset(rig["kind"])["bones"]) - {"forearm", "hand"}
    if rig["kind"] == "human" and (rig.get("framing") == "upper-body" or rig.get("raster_safe_motion")):
        required = {"body", "head"}
    if not required <= known:
        raise ValueError("This rig is missing an action joint")
    if not 0.05 <= rig["stride"] <= 2 or not 0 <= rig["amplitude"] <= 2:
        raise ValueError("Invalid stride or amplitude")
    if "facing" in rig and rig["facing"] not in ("front", "side"):
        raise ValueError("Invalid rig facing (expected 'front' or 'side')")
    if "profile_forward" in rig and (type(rig["profile_forward"]) is not int or rig["profile_forward"] not in (-1, 1)):
        raise ValueError("profile_forward must be -1 (left) or 1 (right)")
    for name, bone in rig["bones"].items():
        if "sole" in bone:
            sole = bone["sole"]
            if (len(sole) != 2 or any(len(p) != 2 or not all(math.isfinite(v) and 0 <= v <= 1 for v in p) for p in sole)
                    or sole[0] == sole[1] or bone["parent"] is None
                    or bone["start"] != rig["bones"][bone["parent"]]["end"]):
                raise ValueError(f"Invalid sole markers or disconnected ankle on {name}")
    if "springs" in rig:
        from .physics import validate_springs
        validate_springs(rig)


def turn(p, angle):
    c, s = math.cos(angle), math.sin(angle)
    x, y = p
    return np.array([[c, -s, x - c * x + s * y], [s, c, y - s * x - c * y], [0, 0, 1.]])


def scale_at(p, sx, sy):
    if sx == 1.0 and sy == 1.0:
        return np.eye(3)
    x, y = p
    return np.array([[sx, 0.0, x * (1.0 - sx)], [0.0, sy, y * (1.0 - sy)], [0.0, 0.0, 1.0]])


def translate(dx, dy):
    return np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)], [0.0, 0.0, 1.0]])


def mapped(m, pt):
    return m[:2, :2] @ pt + m[:2, 2]


def heading(v):
    return math.atan2(v[1], v[0])


def profile_step(phase, sole, ankle, forward, lift, stance=0.60):
    """Place the ankle relative to a fixed heel/forefoot contact in 2D.

    Phase 0 is heel strike, .60 is toe-off. Flat midstance holds both marks.
    During swing an asymmetric low-skimming arc clears the ground right after
    toe-off and glides low through mid-swing into the next heel-strike.
    """
    heel, toe = np.asarray(sole) - ankle
    landing_end = stance / 6
    push_start = stance * (.43 / .60)
    running = stance <= 0.45
    # Casual walking pivots ~24 deg off the forefoot at toe-off (32 deg for running),
    # matching natural human terminal stance (~25-28 deg) so the rear shin never
    # hyper-kinks away from the shoe heel while keeping low swing clearance.
    push_peak = 32.0 if running else 24.0
    strike_deg = -11.5 if not running else -12.0
    if phase < landing_end:
        pitch, pivot = strike_deg * (1 - phase / landing_end)**2, heel
    elif phase <= push_start:
        pitch, pivot = 0.0, heel
    elif phase <= stance:
        u = (phase - push_start) / (stance - push_start)
        pitch, pivot = push_peak * u * u * (3 - 2 * u), toe
    else:
        u = (phase - stance) / (1 - stance)
        blend = (u ** 1.15)
        blend = blend * blend * (3 - 2 * blend)
        # Gentle early-swing plantarflexion follow-through right after toe-off so the
        # airborne foot trails the backward-angled shin naturally instead of kinking stiffly.
        trail_follow = (4.0 if running else 6.0) * math.sin(math.pi * ((1.0 - u) ** 1.35))
        pitch = push_peak + (strike_deg - push_peak) * blend + trail_follow
        pivot = (1 - blend) * toe + blend * heel
    angle = math.radians(forward * pitch)
    flat = heading(toe - heel) if forward > 0 else heading(heel - toe)
    leveled_pivot = mapped(turn((0, 0), -flat), pivot)
    ankle_offset = leveled_pivot - mapped(turn((0, 0), angle - flat), pivot)
    if phase > stance:
        u = (phase - stance) / (1 - stance)
        # Decisive gravity-assisted landing arc (power 1.0, NOT sin^2):
        # brisk early toe-clear after push-off and non-zero vertical touchdown
        # velocity into heel strike (eliminates tentative "testing thin ice" hover).
        u_arc = u ** 0.82
        ankle_offset[1] -= lift * math.sin(math.pi * u_arc)
    return angle, ankle_offset


def _human_leg_height(rig, size):
    """Average anatomical leg length (thigh + shin) as a fraction of actor height."""
    dim = np.asarray(size, dtype=float)
    bones = rig.get("bones", {})
    lengths = []
    for leg in ("hind", "fore"):
        if leg in bones and (leg + "_shin") in bones:
            u = bones[leg]
            s = bones[leg + "_shin"]
            l_thigh = float(np.linalg.norm((np.asarray(u["end"]) - np.asarray(u["start"])) * dim))
            l_shin = float(np.linalg.norm((np.asarray(s["end"]) - np.asarray(s["start"])) * dim))
            lengths.append(l_thigh + l_shin)
    if not lengths or size[1] <= 0:
        return 0.42
    return float(np.mean(lengths)) / float(size[1])


def profile_stride(rig, size):
    """Return the cycle distance in actor heights, coupled to leg length & footwear.

    Follows biomechanical stride-to-leg-length scaling (Winter / OpenSim / Johansen
    locomotion model): a natural everyday human walk cycle spans ~1.22x leg length
    (~0.61x leg length per step) and running spans ~1.55x leg length, preventing
    short baby steps paired with exaggerated leg lift on narrow side-profile rigs.
    """
    if "_stride_cycle" in rig:
        return rig["_stride_cycle"]
    stride = rig["stride"] * .72 * rig["amplitude"]
    if rig.get("walk_profile") not in ("heel_to_toe", "run") or stride == 0:
        return stride
    feet = [rig["bones"].get(leg + "_foot", {}).get("sole") for leg in ("hind", "fore")]
    if not all(feet):
        return stride
    shoe_span = max(abs(sole[1][0] - sole[0][0]) for sole in feet) * size[0] / size[1]
    leg_h = _human_leg_height(rig, size)
    running = rig.get("walk_profile") == "run"
    # Scale natural leg-based stride softly with rig amplitude so intentional slow walks
    # stay comfortable without collapsing into tiny 0.3*L shuffle steps.
    amp_scale = min(1.15, max(0.82, 0.72 + 0.48 * float(rig.get("amplitude", 1.0))))
    leg_stride = (1.58 if running else 1.34) * leg_h * amp_scale
    return max(stride, 2.9 * shoe_span, leg_stride)


def poses(rig, size, travel, t, gesture, offsets=None, wrist=None, scales=None, spring_offsets=None, foot_targets=None, airborne=0.0, settle=0.0, *, walk_stop=None):
    """travel is signed world displacement divided by the rendered actor height."""
    if rig.get("solver") == "classic":
        from .classic import poses as classic_poses
        return classic_poses(rig, size, travel, t, gesture, offsets, wrist)
    dim = np.array(size)
    pins = {k: (np.array(b["start"]) * dim, np.array(b["end"]) * dim) for k, b in rig["bones"].items()}
    if wrist is not None:
        bones = rig["bones"]
        if ("arm" not in bones or "forearm" not in bones or bones["forearm"]["parent"] != "arm"
                or bones["forearm"]["start"] != bones["arm"]["end"]):
            raise ValueError("wrist_track needs a connected arm and forearm at the elbow")
    is_front = rig.get("facing", "side") == "front"
    amp = rig["amplitude"]
    human_side = not is_front and rig.get("kind") == "human"
    profile_forward = rig.get("profile_forward", 1)
    # A reduced human stride must reduce the travelled distance per gait cycle,
    # too. Scaling only the foot sweep caused 28% stance-phase skating.
    stride_scale = 0.72 if human_side else 1.0
    cycle_stride = rig["stride"] * stride_scale * (amp if human_side and amp > 0 else 1.0)
    if human_side and amp > 0:
        cycle_stride = profile_stride(rig, size)
    has_feet = human_side and any("sole" in bone for bone in rig["bones"].values())
    rolling = has_feet and all("sole" in rig["bones"].get(leg + "_foot", {}) for leg in ("hind", "fore")) and rig.get("walk_profile") in ("heel_to_toe", "run")
    phase = (profile_forward * travel if human_side else travel) / cycle_stride
    running = human_side and rig.get("walk_profile") == "run"
    flight = min(1.0, max(0.0, airborne / .12)) if human_side else 0.0
    flight = flight * flight * (3 - 2 * flight)
    settle = min(1.0, max(0.0, settle))
    wave = math.sin(math.tau * phase)
    breath = math.sin(2.8 * t)
    if is_front:
        angles = {
            "body": 0.9 * breath + gesture * 1.2,
            "head": 1.4 * breath - 10.0 * gesture,
            "tail": 4.0 * breath - 8.0 * gesture,
            "charm": 3.0 * breath,
            "arm": 1.8 * breath - 32.0 * gesture,
            "arm_far": -1.8 * breath + 8.0 * gesture,
            "forearm": 1.2 * breath - 15.0 * gesture,
            "hand": 1.6 * breath,
            "hinge": -28.0 * gesture + 4.0 * breath,
        }
    else:
        angles = {
            "body": 1.3 * breath - 1.4 * abs(wave) + gesture * 1.8,
            "head": 2 * breath - 15 * gesture,
            "tail": 8 * math.sin(math.tau * phase - .55) + 6 * breath - 12 * gesture,
            "charm": 7 * math.sin(math.tau * phase - .8) + 3 * breath,
            "arm": -14 * wave - 50 * gesture,
            "arm_far": 13 * wave + 10 * gesture,
            "forearm": -5 * wave - 21 * gesture,
            "hand": 3 * breath,
            "hinge": -38 * gesture + 5 * breath,
        }
    offsets = offsets or {}
    spring_offsets = spring_offsets or {}
    scales = scales or {}
    angles = {name: amp * angle for name, angle in angles.items()}
    clip = walk_stop if walk_stop is not None else rig.get("_locomotion")
    profile_gait = clip is None and human_side and amp > 0 and rig.get("walk_profile") in ("heel_to_toe", "run")
    hip_offsets, shoulder_offsets = {}, {}
    pelvis_x, gait_sink, torso_width = 0.0, 0.0, 1.0
    hip_converge = stance_hip_converge = 0.0
    arm_headings = {}
    lean = 0.0
    if profile_gait:
        # The far heel lands at phase 0, the near heel at .5. True human
        # Contact (0.00) -> Down (0.135) -> Passing (0.25) -> Up (0.385):
        # leading knee stays crisp/poised at Contact, then absorbs weight AFTER impact!
        start = min(1.0, abs(phase) / .18)
        motion = start**2 * (3 - 2 * start) * (1 - settle) * (1 - flight)
        motion *= min(1.0, cycle_stride / .24)
        drop = math.cos(math.tau * (phase - (.07 if running else .16)))
        load = math.cos(2 * math.tau * (phase - (.12 if running else .105)))
        hips = math.cos(math.tau * phase)
        shoulders = math.cos(math.tau * (phase + (.055 if running else .025)))
        forward = profile_forward
        height = size[1]

        # Express true Contact -> Down -> Passing -> Up inverted-pendulum bounce
        # symmetrically across both left and right steps (2x frequency ONLY for
        # sagittal bounce & torso lean, eliminating single-frequency limping!).
        pelvis_x = motion * height * forward * (
            .012 * math.sin(2 * math.tau * (phase - .10))
        )
        # True weight-acceptance drop peaking cleanly at Down (phase 0.105 / 0.605):
        # Contact lands poised (~9 deg), Down cushions gently (~18-21 deg, zero bouncy crouch!),
        # and Passing -> Up glides tall and effortlessly forward.
        gait_sink = motion * height * ((.019 if running else .0145) * load + (.014 if running else .0070))
        # Gently converge overly-wide mid-stride rest hips toward anatomical side-profile
        # pelvis depth (~1.4% height half-span) so legs pivot cleanly under the torso
        # without splitting wide or poking one foot far ahead of the chest.
        if "hind" in pins and "fore" in pins:
            rest_hip_half = 0.5 * (pins["fore"][0][0] - pins["hind"][0][0])
            max_hip_half = 0.014 * height
            if abs(rest_hip_half) > max_hip_half:
                stance_hip_converge = rest_hip_half - math.copysign(max_hip_half, rest_hip_half)
                hip_converge = stance_hip_converge * motion
        for leg, arm, side in (("hind", "arm_far", 1), ("fore", "arm", -1)):
            hip_offsets[leg] = motion * height * side * np.array(
                [forward * (.013 if running else .011) * hips, -.006 * drop]
            ) + np.array([side * hip_converge, 0.0])
            shoulder_offsets[arm] = motion * height * side * np.array(
                [-forward * (.012 if running else .009) * shoulders, .004 * drop]
            )
        torso_width += motion * (.045 if running else .035) * shoulders

        # Confident 2x symmetric forward momentum lean ("controlled falling forward")
        lean = forward * motion * ((8.5 if running else 4.2) + (2.4 if running else 1.2) * load)
        # Delayed head stabilization (~10% cycle phase lag) so head feels alive on neck!
        head_lag = math.cos(2 * math.tau * (phase - (.22 if running else .18)))
        angles["body"] += 1.4 * amp * abs(wave) + lean
        angles["head"] -= .56 * lean + forward * motion * (1.8 if running else 1.1) * head_lag
        # Relaxed double-pendulum opposing arm swing with forearm phase lag (~0.10 cycle).
        # Gently neutralize excess forward rest tilt on arm_far so it tucks cleanly near
        # the torso on back-swing (never poking behind the spine!) and swings modestly forward.
        swing = math.cos(math.tau * (phase + .02)) * forward * motion
        fore_swing = math.cos(math.tau * (phase - .08)) * forward * motion
        # Positive swing (+1 at phase 0) drives near arm forward (-deg) and far arm back (+deg).
        # Flex each elbow naturally on its OWN forward swing, straightening cleanly on back-swing!
        near_fwd = max(0.0, fore_swing * forward)
        far_fwd = max(0.0, -fore_swing * forward)
        far_rest_fwd = 0.0
        if "arm_far" in pins:
            fa_tip = pins["forearm_far"][1] if "forearm_far" in pins else pins["arm_far"][1]
            fa_ang = math.degrees(heading(fa_tip - pins["arm_far"][0]))
            far_rest_fwd = max(0.0, forward * (90.0 - fa_ang))
        angles["arm"] = -(34 if running else 20.5) * swing + forward * motion * 0.5 - 50 * amp * gesture
        angles["arm_far"] = (30 if running else 14.5) * swing + forward * motion * (0.2 + 0.18 * far_rest_fwd) + 10 * amp * gesture
        if running:
            angles["forearm"] = -forward * motion * (44.0 + 22.0 * near_fwd) - 9 * fore_swing - 21 * amp * gesture
            angles["forearm_far"] = -forward * motion * (44.0 + 22.0 * far_fwd) + 9 * fore_swing
        else:
            angles["forearm"] = -forward * motion * (2.5 + 15.0 * near_fwd) - 5.0 * fore_swing - 21 * amp * gesture
            angles["forearm_far"] = -forward * motion * (1.5 + 10.5 * far_fwd) + 4.0 * fore_swing
    if clip is not None:
        from .locomotion import ARMS, FEET, leg_length, walk_stop_stride_unit

        waist, lean, hips, shoulders, arms, feet = clip.pose(t)
        unit = leg_length(rig, size)
        gait_sink = waist * unit
        stride_unit = unit
        if walk_stop is not None:
            stride_unit = walk_stop_stride_unit(rig, size)
            lean *= amp
            rest = np.array([93., 83., 92., 81.])
            arms = rest + amp * (arms - rest)
        angles["body"] = profile_forward * lean
        angles["head"] = -.62 * angles["body"]
        rest_half = .5 * (pins["fore"][0][0] - pins["hind"][0][0])
        hip_converge = rest_half - float(np.clip(rest_half, -.014 * size[1], .014 * size[1]))
        hip_offsets = {leg: hips[i] * [unit * profile_forward, unit] + [(1 - 2 * i) * hip_converge, 0.]
                       for i, leg in enumerate(FEET)}
        shoulder_offsets = {arm: np.array([shoulders[i] * unit * profile_forward, 0.0])
                            for i, arm in enumerate(ARMS[::2])}
        arm_headings = dict(zip(ARMS, arms))

    def extra_angle(bone_name):
        return offsets.get(bone_name, 0.0) + spring_offsets.get(bone_name, 0.0)

    def apply_scale(mat, bone_name, pivot):
        if bone_name not in scales:
            return mat
        sx, sy = scales[bone_name]
        return mat @ scale_at(pivot, sx, sy)

    mats = {}
    world_rot = {}
    pelvis = None

    def child_parent_frame(parent_name, pivot, child_name=None):
        """Attach child pivot onto parent's scaled surface while inheriting pure rotation (no shear)."""
        if not parent_name:
            return np.eye(3), 0.0
        p_rot = world_rot[parent_name]
        if parent_name == "body" and child_name in hip_offsets:
            world_pivot = mapped(pelvis, pivot) + hip_offsets[child_name]
        else:
            world_pivot = mapped(mats[parent_name], pivot)
            if parent_name == "body" and child_name in shoulder_offsets:
                world_pivot += shoulder_offsets[child_name]
        frame = translate(world_pivot[0] - pivot[0], world_pivot[1] - pivot[1]) @ turn(pivot, p_rot)
        return frame, p_rot

    foot_phases = {"hind": 0, "fore": .5, "hind_far": .53, "fore_far": .03}
    floor = max((point[1] for bone in rig["bones"].values() for point in bone.get("sole", ())), default=0.0)

    def captured_step(leg):
        ankle = pins[leg + "_shin"][1]
        markers = rig["bones"].get(leg + "_foot", {}).get("sole")
        sole = np.asarray(markers) * dim if markers else np.array([ankle, ankle])
        foot_x, height, pitch, _ = feet[FEET.index(leg)]
        angle = math.radians(profile_forward * pitch)
        flat = heading(profile_forward * (sole[1] - sole[0]))
        sole_offset = turn((0, 0), angle - flat)[:2, :2] @ (sole - ankle).T
        rocker_x = 0.0
        if walk_stop is not None:
            # Rock around the heel or toe's flat world anchor. Holding the
            # ankle's X during a roll would drag the planted contact point.
            rocker = int(pitch > 0)
            flat_offset = mapped(turn((0, 0), -flat), sole[rocker] - ankle)
            lift = min(1., height / .14)
            rocker_x = (flat_offset[0] - sole_offset[0, rocker]) * (1 - lift**2 * (3 - 2 * lift))

        center_x = (pins["hind"][0][0] + pins["fore"][0][0]) * .5
        # The authored side art already places the near and far hips at
        # different depths. Keep that projected separation at the shoe.
        lane_x = .5 * (pins[leg][0][0] - center_x)
        return angle, np.array([
            center_x + lane_x + profile_forward * (foot_x - clip.root[0]) * stride_unit - travel * size[1] + rocker_x,
            (floor if floor else max(pins[k + "_shin"][1][1] / size[1] for k in FEET)) * size[1] - max(sole_offset[1]) - height * unit,
        ])

    def rolling_step(leg):
        shoe = rig["bones"][leg + "_foot"]
        ankle = pins[leg + "_shin"][1]
        sole = np.asarray(shoe["sole"]) * dim
        # Center each leg's stride symmetrically on its effective hip X (including
        # inward hip convergence for wide-split side drawings) so both steps stay
        # bilaterally identical and centered directly underneath the torso.
        center_x = np.mean([pins[name][0][0] for name in ("hind", "fore")])
        # Placement uses a fixed lane even while the pelvis eases into the first step.
        eff_hip_x = pins[leg][0][0] + (stance_hip_converge if leg == "hind" else -stance_hip_converge)
        leg_center_x = 0.80 * eff_hip_x + 0.20 * center_x
        u = (phase + foot_phases[leg]) % 1
        cycle = cycle_stride * size[1]
        stance = .38 if running else .60
        shift = stance / 2 - u
        if u > stance:
            swing = (u - stance) / (1 - stance)
            # Swing-leg retraction (Winter / Seyfarth): smooth lift-off at s=0,
            # slight peak reach just before contact, retracting crisply into heel strike
            # (eliminates tentative mid-air hovering!).
            retract = 0.22 if running else 0.22
            shift += swing**2 * ((3.0 + retract) - (2.0 + retract) * swing)
        # Biomechanically coupled swing clearance (OpenSim / Winter MTC / Johansen):
        # Level-ground human walking skims low (~4-6% of leg length sole clearance) and
        # scales proportionally with step length so short steps NEVER high-step/march!
        leg_px = _human_leg_height(rig, size) * size[1]
        step_px = 0.5 * cycle
        step_ratio = min(1.15, max(0.35, step_px / max(1e-3, 0.65 * leg_px)))
        swing_lift = (0.26 * leg_px if running else 0.068 * leg_px) * step_ratio
        angle, offset = profile_step(u, sole, ankle, profile_forward, swing_lift, stance=stance)
        axis = profile_forward * (sole[1] - sole[0])
        leveled_heel = mapped(turn((0, 0), -heading(axis)), sole[0] - ankle)
        target = np.array([leg_center_x + profile_forward * shift * cycle,
                           floor * size[1] - leveled_heel[1]])
        # Keep a narrow ankle stance, with enough room for the authored shoes.
        shoe_span = abs(sole[1, 0] - sole[0, 0])
        reach = max(.09 * leg_px, .51 * shoe_span)
        direction = -1 if leg == "hind" else 1
        resting = np.array([center_x + direction * profile_forward * reach, target[1]])
        return angle * (1.0 - flight) * (1.0 - settle), (target + offset) * (1.0 - settle) + resting * settle

    def ground_gait_ankle(leg):
        if clip is not None:
            return captured_step(leg)[1]
        if rolling and leg in ("hind", "fore"):
            return rolling_step(leg)[1]
        ankle = pins[leg + "_shin"][1]
        u = (phase + foot_phases[leg]) % 1
        stride = rig["stride"] * size[1] * stride_scale
        stance = .38 if running else .50
        shift, lift = (stance / 2 - u) * stride, 0.0
        if u > stance:
            swing = (u - stance) / (1 - stance)
            shift += stride * swing**2 * (3 - 2 * swing)
            lift = -(.18 if running else .09) * size[1] * stride_scale * math.sin(math.pi * swing)**2
        target = ankle + np.array([shift * (profile_forward if human_side else 1), lift]) * amp
        shoe = rig["bones"].get(leg + "_foot", {})
        if "sole" in shoe:
            target[1] += (floor - max(p[1] for p in shoe["sole"])) * size[1]
        return target

    def gait_ankle(leg):
        grounded = ground_gait_ankle(leg)
        if flight == 0.0:
            return grounded
        hip = pins[leg][0]
        knee = pins[leg][1]
        ankle = pins[leg + "_shin"][1]
        # Scale air tuck proportionally to actual leg length (and amplitude) so short
        # chibi legs never fold into a 90-degree Z-bend while normal proportions stay unchanged.
        leg_len = float(np.linalg.norm(knee - hip) + np.linalg.norm(ankle - knee))
        tuck_scale = min(1.0, max(0.35, amp))
        reach_px = min(0.055 * size[1], 0.14 * leg_len) * (1.0 if leg == "fore" else -1.0)
        tuck_y = min(0.105 * size[1], 0.22 * leg_len) * tuck_scale
        tucked = np.array([hip[0] + profile_forward * reach_px, ankle[1] - tuck_y])
        return grounded * (1.0 - flight) + tucked * flight

    for k, b in rig["bones"].items():
        if k in mats:
            continue
        start, end = pins[k]
        parent, p_rot = child_parent_frame(b["parent"], start, k)
        if k == "arm" and wrist is not None:
            target, bend = wrist
            goal = mapped(np.linalg.inv(parent), np.array(target) * dim)
            tip = pins["forearm"][1]
            limb = reach(start, goal, np.linalg.norm(end - start), np.linalg.norm(tip - end),
                         bend, rest_direction=end - start)
            error = math.dist(limb.tip, goal) / size[1]
            if error > 1e-5:
                raise ValueError(
                    f"Wrist contact out of reach at {t:.3f}s by {error:.2%} of actor height; move the root or target"
                )
            alpha = heading(np.array(limb.joint) - start) - heading(end - start)
            beta = heading(np.array(limb.tip) - limb.joint) - heading(tip - end) - alpha
            world_rot[k] = p_rot + alpha
            mats[k] = apply_scale(parent @ turn(start, alpha), k, start)
            fore_parent, fore_rot = child_parent_frame(k, end)
            world_rot["forearm"] = fore_rot + beta
            mats["forearm"] = apply_scale(fore_parent @ turn(end, beta), "forearm", end)
        elif k in foot_phases and ((not is_front and (amp > 0 or clip is not None)) or k in (foot_targets or {})):
            rest_ankle = pins[k + "_shin"][1]
            target_point = foot_targets[k] if foot_targets and k in foot_targets else gait_ankle(k)
            target = mapped(np.linalg.inv(parent), target_point)
            a, b_len = np.linalg.norm(end - start), np.linalg.norm(rest_ankle - end)
            # A human knee points towards the toes in profile. The rest
            # drawing can be straight or contain a misleading knee landmark.
            # Front projections and animal chains retain their authored pole.
            rest_cross = (end[0] - start[0]) * (rest_ankle[1] - start[1]) - (end[1] - start[1]) * (rest_ankle[0] - start[0])
            bend = -profile_forward if human_side else (-1 if rest_cross > 0 else 1)
            limb = reach(start, target, a, b_len, bend, rest_direction=rest_ankle - start)
            knee, goal = np.asarray(limb.joint), np.asarray(limb.tip)
            alpha = heading(knee - start) - heading(end - start)
            beta = heading(goal - knee) - heading(rest_ankle - end) - alpha
            if not foot_targets or k not in foot_targets:
                alpha += math.radians(extra_angle(k))
                beta += math.radians(extra_angle(k + "_shin"))
            world_rot[k] = p_rot + alpha
            mats[k] = apply_scale(parent @ turn(start, alpha), k, start)
            shin_parent, shin_rot = child_parent_frame(k, end)
            world_rot[k + "_shin"] = shin_rot + beta
            mats[k + "_shin"] = apply_scale(shin_parent @ turn(end, beta), k + "_shin", end)
        elif human_side and "sole" in b and (amp > 0 or clip is not None):
            parent_matrix, parent_angle = child_parent_frame(b["parent"], start)
            sole = np.asarray(b["sole"]) * dim
            flat = heading(sole[1] - sole[0]) if profile_forward > 0 else heading(sole[0] - sole[1])
            leg = k.removesuffix("_foot")
            angle = captured_step(leg)[0] if clip is not None else (rolling_step(leg)[0] if rolling else 0.0)
            delta = angle - flat - parent_angle
            world_rot[k] = angle - flat
            mats[k] = parent_matrix @ turn(start, delta)
        else:
            delta = math.radians(angles.get(k, 0.0) + extra_angle(k))
            if k in arm_headings:
                desired = arm_headings[k] if profile_forward > 0 else 180.0 - arm_headings[k]
                delta = math.radians(desired + extra_angle(k)) - heading(end - start) - p_rot
            world_rot[k] = p_rot + delta
            mats[k] = apply_scale(parent @ turn(start, delta), k, start)
            if k == "body" and human_side and (amp > 0 or clip is not None):
                # Flex the knees under load rather than asking a fully extended
                # leg to reach beyond its length. Two weight transfers per stride;
                # stance feet stay fixed because their IK targets are in rest space.
                sink = size[1] * amp * ((0.004 if profile_gait else (0.009 if has_feet else 0.026)) + (0.0 if profile_gait else 0.004 * math.cos(4.0 * math.pi * phase)))
                if clip is not None:
                    sink = 0.0
                pelvis = translate(pelvis_x, sink + gait_sink) @ mats[k]
                if profile_gait:
                    # Chest pitch pivots at the waist. The legs receive their
                    # independent pelvis landmarks with less sagittal pitch.
                    pelvis = pelvis @ turn(start, -math.radians(.68 * lean))
                if has_feet or profile_gait or clip is not None:
                    # The source may depict one foot above the other. Share
                    # the lowest sole plane and lower the pelvis only as far
                    # as both currently sampled ankle targets require.
                    # Keep both targets inside the reach circle, leaving a small
                    # poised flexion reserve at the knee without permanent crouch.
                    soft_margin = 0.997 if (profile_gait and settle < 0.95) else 1.0
                    if clip is not None:
                        settled = min(1., max(0., (t - clip.stop_time + .15) / .15))
                        soft_margin = .9962 + .0020 * settled**2 * (3 - 2 * settled)
                    requirements = [0.0]
                    for leg in ("hind", "fore"):
                        if leg + "_shin" not in pins or (
                            clip is None and not profile_gait and "sole" not in rig["bones"].get(leg + "_foot", {})
                        ):
                            continue
                        hip, knee = pins[leg]
                        ankle = pins[leg + "_shin"][1]
                        target = foot_targets[leg] if foot_targets and leg in foot_targets else gait_ankle(leg)
                        dx, dy = target - mapped(pelvis, hip) - hip_offsets.get(leg, 0.0)
                        length = (np.linalg.norm(knee - hip) + np.linalg.norm(ankle - knee)) * soft_margin
                        requirements.append(dy - math.sqrt(max(0.0, length**2 - dx**2)))
                    if clip is not None:
                        tau = .0085 * unit
                        extra_sink = tau * float(np.logaddexp.reduce(np.asarray(requirements) / tau))
                    else:
                        extra_sink = max(requirements)
                    pelvis = translate(0.0, extra_sink) @ pelvis
                mats[k] = pelvis
                if profile_gait:
                    mats[k] = pelvis @ turn(start, math.radians(.68 * lean)) @ scale_at(start, torso_width, 1.0)

    return mats, pins


_HAIR_SPRING_DEFAULT = {
    "stiffness": 34.0,
    "damping": 6.2,
    "inertia": 0.65,
    "gravity": 6.0,
    "limit": 6.5,
}

def ensure_hair_spring_bone(rig: dict) -> dict:
    """Ensure a child ``hair_back`` spring bone exists under ``head`` in parent-first order."""
    bones = rig.get("bones", {})
    if "head" in bones and "hair_back" not in bones:
        hs = bones["head"]["start"]
        he = bones["head"]["end"]
        head_mid_x = (float(hs[0]) + float(he[0])) * 0.5
        head_mid_y = (float(hs[1]) + float(he[1])) * 0.5
        end_y = min(0.95, float(hs[1]) + 0.08)
        if abs(end_y - head_mid_y) < 1e-4:
            end_y = min(0.99, head_mid_y + 0.06) if head_mid_y < 0.93 else max(0.01, head_mid_y - 0.06)
        hair_bone = {
            "parent": "head",
            "start": [round(head_mid_x, 5), round(head_mid_y, 5)],
            "end": [round(head_mid_x, 5), round(end_y, 5)],
        }
        reordered = {}
        for name, spec in bones.items():
            reordered[name] = spec
            if name == "head":
                reordered["hair_back"] = hair_bone
        rig["bones"] = reordered
    if "hair_back" in rig.get("bones", {}):
        rig.setdefault("springs", {}).setdefault("hair_back", dict(_HAIR_SPRING_DEFAULT))
    return rig
