"""Shared keyframe evaluation for SVG layers and portrait dynamics."""

def _ease_in_out(u: float) -> float:
    return u * u * (3.0 - 2.0 * u)


def _eval_track(track: list[list[float]], frac: float) -> float:
    if not track:
        return 0.0
    if frac <= track[0][0]:
        return track[0][1]
    if frac >= track[-1][0]:
        return track[-1][1]
    for i in range(len(track) - 1):
        t0, v0 = track[i]
        t1, v1 = track[i + 1]
        if t0 <= frac <= t1:
            span = max(1e-6, t1 - t0)
            u = _ease_in_out((frac - t0) / span)
            return v0 + (v1 - v0) * u
    return track[-1][1]
