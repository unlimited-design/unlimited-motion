"""Screen-space clearance for pairs that must read as separate silhouettes."""
import math
from dataclasses import dataclass


def _point_distance(p, a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]
    length2 = dx*dx + dy*dy
    fraction = ((p[0]-a[0])*dx + (p[1]-a[1])*dy) / length2 if length2 else 0
    u = min(1, max(0, fraction))
    return math.hypot(p[0]-a[0]-u*dx, p[1]-a[1]-u*dy)


def _side(a, b, p):
    return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0])


def segment_distance(a, b, c, d):
    """Minimum distance of two closed segments, including crossings or point tips."""
    if _side(a,b,c)*_side(a,b,d) < 0 and _side(c,d,a)*_side(c,d,b) < 0:
        return 0.0
    return min(_point_distance(a,c,d), _point_distance(b,c,d),
               _point_distance(c,a,b), _point_distance(d,a,b))


@dataclass(frozen=True)
class Capsule:
    start: tuple
    end: tuple
    radius: float

    def __post_init__(self):
        if (len(self.start) != 2 or len(self.end) != 2 or self.radius < 0 or
                not all(map(math.isfinite, (*self.start, *self.end, self.radius)))):
            raise ValueError("Invalid silhouette capsule")

    def gap(self, other):
        """Negative values mean that the two painted envelopes overlap."""
        return segment_distance(self.start, self.end, other.start, other.end)-self.radius-other.radius


def require_gap(first, second, minimum, *, label, time):
    """Check a director-declared separation, in the same units as the artwork."""
    if not math.isfinite(minimum) or minimum < 0:
        raise ValueError("Minimum clearance must be finite and nonnegative")
    gap = min(a.gap(b) for a in first for b in second)
    if gap + 1e-7 < minimum:
        raise ValueError(f"{label} at {time:.3f}s: silhouette gap {gap:.2f}, required {minimum:.2f}")
    return gap


def spatial_reach(shoulder, wrist, upper, lower, pole):
    """Solve two rigid links in 3-D, putting the elbow toward a world-space pole.

    Inputs use one metric frame. Return shoulder, elbow and wrist; callers project
    only after solving. Unreachable contacts or ambiguous poles need restaging.
    """
    if any(len(p) != 3 for p in (shoulder,wrist,pole)) or not all(
            map(math.isfinite, (*shoulder,*wrist,*pole,upper,lower))) or min(upper,lower) <= 0:
        raise ValueError("Expected finite 3-D landmarks and positive bone lengths")
    v = tuple(b-a for a,b in zip(shoulder,wrist))
    length = math.hypot(*v)
    if length < 1e-9 or length > upper+lower+1e-8 or length < abs(upper-lower)-1e-8:
        raise ValueError(f"3-D wrist outside reachable interval at distance {length:.3f}")
    axis = tuple(x/length for x in v)
    along = ((upper-lower)*(upper+lower)/length + length)/2
    height = math.sqrt(max(0, upper*upper - along*along))
    side = tuple(p-s for p,s in zip(pole,shoulder))
    parallel = sum(x*y for x,y in zip(side,axis))
    radial = tuple(x-parallel*y for x,y in zip(side,axis))
    magnitude = math.hypot(*radial)
    if height > 1e-7 and magnitude < 1e-9:
        raise ValueError("Elbow pole lies on the shoulder-to-wrist axis")
    elbow = tuple(s+along*u+(height*r/magnitude if magnitude else 0)
                  for s,u,r in zip(shoulder,axis,radial))
    return tuple(shoulder), elbow, tuple(wrist)


def require_visible_join(mask, start, end, *, label, time):
    """Check two interior samples on one visible arm after intentional occlusion.

    mask is the isolated visible ownership matte for this limb, white on black.
    Both samples must be on the same four-connected component. Supply the
    appropriate visible landmarks for the shot, not a hidden joint.
    """
    from PIL import ImageDraw
    work = mask.convert("L").point(lambda value: 255 if value >= 128 else 0)
    points = [tuple(round(v) for v in point) for point in (start, end)]
    for x,y in points:
        if not (0 <= x < work.width and 0 <= y < work.height and work.getpixel((x,y))):
            raise ValueError(f"{label} at {time:.3f}s: visible sample is outside its matte")
    ImageDraw.floodfill(work, points[0], 128)
    if work.getpixel(points[1]) != 128:
        raise ValueError(f"{label} at {time:.3f}s: disconnected visible artwork")
