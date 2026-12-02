"""Planar two-link poses in a single coordinate space (positive y down)."""
from dataclasses import dataclass
from math import atan2, cos, hypot, isfinite, radians, sin, sqrt


@dataclass(frozen=True)
class Limb:
    root: tuple
    joint: tuple
    tip: tuple


def direct(root, upper, lower, upper_angle, lower_angle):
    """Place a free or loaded arm along two absolute headings, in degrees."""
    def advance(origin, length, heading):
        angle = radians(heading)
        return origin[0] + length * cos(angle), origin[1] + length * sin(angle)
    joint = advance(root, upper, upper_angle)
    return Limb(root, joint, advance(joint, lower, lower_angle))


def reach(root, target, upper, lower, bend, *, rest_direction=(0, 1), flexion=(0, 180)):
    """Project a target into the reachable annulus. bend is a fixed side (+1/-1).

    flexion measures the turn from upper to lower segment (straight = zero).
    The caller owns contact: attach a held prop to tip or restage a fixed target.
    """
    low, high = flexion
    if not (all(isfinite(x) for x in (*root, *target, upper, lower, *rest_direction))
            and upper > 0 and lower > 0 and bend in (-1, 1) and 0 <= low <= high <= 180):
        raise ValueError("Invalid planar limb parameters")
    dx, dy = target[0] - root[0], target[1] - root[1]
    requested = hypot(dx, dy)
    if requested == 0:
        dx, dy = rest_direction
        if hypot(dx, dy) == 0:
            raise ValueError("A coincident target needs a rest direction")
    heading = atan2(dy, dx)
    def radius(flex):
        # Stable also for equal lengths folded fully back onto the shoulder.
        return hypot(upper + lower * cos(radians(flex)), lower * sin(radians(flex)))
    span = max(radius(high), min(radius(low), requested))
    along = ((upper - lower) * (upper + lower) / span + span) / 2 if span > 1e-12 else 0
    across = bend * sqrt(max(0, upper**2 - along**2))
    ux, uy = cos(heading), sin(heading)
    joint = root[0] + along * ux - across * uy, root[1] + along * uy + across * ux
    tip = root[0] + span * ux, root[1] + span * uy
    return Limb(root, joint, tip)


def attachment_origin(contact, local_grip, scale, angle):
    """Return the prop origin that maps its local grip exactly onto contact."""
    a = radians(angle)
    gx, gy = local_grip
    return (contact[0] - scale * (gx * cos(a) - gy * sin(a)),
            contact[1] - scale * (gx * sin(a) + gy * cos(a)))
