"""Single-room physical foley sound synthesis for unlimited-motion.

Absorbed from OneTake's single-room material sound palette principle:
- Five physical materials (air whoosh, wood tap, sub landing hit, glass harmonic chime, soft wobble)
- All events routed into one shared stereo reverb room (never disconnected raw sine beeps)
- Automatic choreography-driven cue placement from Score(spec) (takeoffs, landings, footsteps, turns, hero hold)
- Mastered deterministically to -8 dBFS peak, 0 clipped samples, >= 15% quiet breathing room.
"""
import wave
import numpy as np
from scipy import signal

SR = 44100


def _bp(x, f, q=1.2):
    f = float(np.clip(f, 35.0, SR / 2 - 150.0))
    b, a = signal.iirpeak(f / (SR / 2), q)
    return signal.lfilter(b, a, x)


def _lp(x, f, order=2):
    b, a = signal.butter(order, float(np.clip(f, 40.0, SR / 2 - 150.0)) / (SR / 2))
    return signal.lfilter(b, a, x)


def _hp(x, f, order=2):
    b, a = signal.butter(order, float(np.clip(f, 25.0, SR / 2 - 150.0)) / (SR / 2), "high")
    return signal.lfilter(b, a, x)


def _sat(x, k=1.5):
    return np.tanh(x * k) / np.tanh(k)


def _sweep_bp(x, f0, f1, q=1.3, blocks=18):
    n = len(x)
    out = np.zeros(n, dtype=np.float64)
    step = max(1, n // blocks + 1)
    for i in range(blocks):
        a = i * step
        b = min(n, a + step)
        if a >= b:
            break
        f = f0 * (f1 / f0) ** (i / max(1, blocks - 1))
        seg = _bp(x[max(0, a - 320):b], f, q)
        out[a:b] = seg[-(b - a):]
    return out


def mat_air(rng, dur=0.42, f0=260.0, f1=2200.0, q=1.3, shape=0.45):
    n = max(16, int(SR * dur))
    x = _sweep_bp(rng.standard_normal(n), f0, f1, q)
    x = _lp(x, 4800.0)
    t = np.arange(n) / max(1, n)
    env = (np.sin(np.pi * np.clip(t, 0.0, 1.0)) ** 1.45) * np.where(t < shape, t / max(1e-4, shape), 1.0)
    y = x * env
    return y / (np.abs(y).max() + 1e-9)


def mat_wood(rng, f=175.0, dur=0.11):
    n = max(16, int(SR * dur))
    t = np.arange(n) / SR
    body = np.sin(2 * np.pi * f * t * (1.0 + 0.28 * np.exp(-t * 85.0))) * np.exp(-t * 58.0)
    snap = _bp(rng.standard_normal(n), 2800.0, 2.0) * np.exp(-t * 340.0)
    y = body * 0.85 + snap * 0.42
    return y / (np.abs(y).max() + 1e-9)


def mat_sub(rng, f=60.0, dur=0.58):
    n = max(16, int(SR * dur))
    t = np.arange(n) / SR
    ph = np.cumsum(2 * np.pi * (f + f * 2.0 * np.exp(-t * 26.0)) / SR)
    s = np.sin(ph) * np.exp(-t * 6.0)
    tr = _lp(rng.standard_normal(n), 460.0) * np.exp(-t * 85.0) * 0.7
    y = _sat(s * 1.05 + tr * 0.45, 1.7)
    return y / (np.abs(y).max() + 1e-9)


def mat_glass(rng, f=587.33, dur=0.95, bright=0.75):
    n = max(16, int(SR * dur))
    t = np.arange(n) / SR
    s = (
        np.sin(2 * np.pi * f * t) * np.exp(-t * 5.2)
        + 0.30 * np.sin(2 * np.pi * f * 2.756 * t) * np.exp(-t * 12.5) * bright
        + 0.14 * np.sin(2 * np.pi * f * 5.404 * t) * np.exp(-t * 22.0) * bright
    )
    tr = _lp(_hp(rng.standard_normal(n), 1800.0), 8200.0) * np.exp(-t * 210.0) * 0.35
    y = s * 0.75 + tr
    return y / (np.abs(y).max() + 1e-9)


def mat_wobble(f=155.0, dur=0.45):
    n = max(16, int(SR * dur))
    t = np.arange(n) / SR
    ph = np.cumsum(2 * np.pi * f * (1.0 + 0.09 * np.sin(2 * np.pi * 8.0 * t) * np.exp(-t * 4.0)) / SR)
    y = _lp(np.sin(ph) + 0.22 * np.sin(2 * ph), 1300.0) * np.exp(-t * 6.2)
    return y / (np.abs(y).max() + 1e-9)


def _room_impulse(rng, t60=1.05):
    n = int(SR * t60 * 1.2)
    t = np.arange(n) / SR
    ir = rng.standard_normal((n, 2)) * np.exp(-6.9 * t / t60)[:, None]
    ir = np.stack([_lp(ir[:, 0], 3400.0), _lp(ir[:, 1], 3100.0)], axis=1)
    ir[:int(SR * 0.012)] = 0.0
    for delay_s, g in ((0.017, 0.45), (0.029, 0.32), (0.043, 0.22)):
        idx = int(delay_s * SR)
        if idx + 2 < n:
            ir[idx:idx + 2] += g * rng.uniform(0.5, 1.0, (2, 2))
    return ir / (np.abs(ir).sum(axis=0).max() + 1e-9) * 3.6


class RoomMix:
    """Stereo single-room foley mixer."""

    def __init__(self, duration, seed=7, t60=1.05):
        self.dur = float(duration)
        self.rng = np.random.default_rng(int(seed))
        self.t60 = float(t60)
        total = max(SR // 4, int(SR * (self.dur + 1.5)))
        self.dry = np.zeros((total, 2), dtype=np.float64)
        self.wet = np.zeros((total, 2), dtype=np.float64)
        self.events = []

    def place(self, sig, t, gain=0.6, pan=0.0, send=0.30, pan_to=None):
        if t < 0.0 or t >= self.dur:
            return
        sig = np.asarray(sig, dtype=np.float64)
        i0 = int(t * SR)
        n = min(len(sig), len(self.dry) - i0)
        if n <= 0:
            return
        sig = sig[:n]
        p = np.linspace(float(pan), float(pan if pan_to is None else pan_to), n)
        p = np.clip(p, -0.75, 0.75)
        left = np.sqrt(0.5 * (1.0 - p))
        right = np.sqrt(0.5 * (1.0 + p))
        self.dry[i0:i0 + n, 0] += sig * gain * left
        self.dry[i0:i0 + n, 1] += sig * gain * right
        self.wet[i0:i0 + n, 0] += sig * gain * send * left
        self.wet[i0:i0 + n, 1] += sig * gain * send * right
        self.events.append(round(float(t), 3))

    def render(self, peak_db=-8.0):
        ir = _room_impulse(self.rng, self.t60)
        rev = np.stack(
            [signal.fftconvolve(self.wet[:, c], ir[:, c])[:len(self.dry)] for c in (0, 1)],
            axis=1,
        )
        m = self.dry + rev * 0.85
        m = np.stack([_hp(m[:, c], 36.0) for c in (0, 1)], axis=1)
        n_out = max(1, int(round(SR * self.dur)))
        m = m[:n_out]
        # Gentle fade-in & fade-out to prevent click artifacts
        fi = min(n_out // 8, int(SR * 0.08))
        fo = min(n_out // 6, int(SR * 0.25))
        if fi > 1:
            m[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
        if fo > 1:
            m[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]
        peak = float(np.abs(m).max())
        if peak > 1e-6:
            m = _sat(m / peak * 0.88, 1.35)
            m = m / (float(np.abs(m).max()) + 1e-9) * (10.0 ** (peak_db / 20.0))
        return m


def synth_foley_score(path, duration, score_obj=None, beacon=None, seed=7):
    """Synthesize a sparse, physical single-room foley score synced to Score motion events."""
    mix = RoomMix(duration, seed=seed, t60=1.0)
    rng = mix.rng

    # Subtle opening glass chime to establish room tone (kept sparse so >= 25% remains quiet!)
    if duration >= 1.5:
        mix.place(mat_glass(rng, 523.25, dur=0.85, bright=0.6), t=0.18, gain=0.22, pan=-0.15, send=0.52)

    if score_obj is not None:
        dt = 0.05
        ts = np.arange(0.0, max(dt, duration - 1e-4), dt)
        samples = [score_obj.at(float(t)) for t in ts]
        lifts = np.array([q["lift"] for q in samples])
        xs = np.array([q["x"] for q in samples])
        shakes = np.array([q.get("shake", 0.0) for q in samples])

        # 1. Detect takeoff & landing moments
        in_air = False
        last_step_t = -1.0
        for i in range(1, len(ts)):
            t = float(ts[i])
            pan = float(np.clip((xs[i] - 540.0) / 480.0, -0.5, 0.5))
            if not in_air and lifts[i] > 10.0 and lifts[i - 1] <= 10.0:
                in_air = True
                mix.place(mat_air(rng, dur=0.36, f0=220.0, f1=1950.0, q=1.4), t=max(0.0, t - 0.05), gain=0.55, pan=pan, send=0.45, pan_to=pan * 0.5)
            elif in_air and lifts[i] <= 4.0 and lifts[i - 1] > 4.0:
                in_air = False
                mix.place(mat_sub(rng, f=58.0, dur=0.55), t=t, gain=0.72, pan=pan, send=0.38)
                mix.place(mat_wood(rng, f=145.0, dur=0.10), t=t, gain=0.34, pan=pan, send=0.20)
                mix.place(mat_wobble(f=140.0, dur=0.32), t=t + 0.04, gain=0.20, pan=pan, send=0.28)
            elif not in_air:
                # Sparse, natural footsteps only when moving briskly (> 55 px/s)
                speed = abs(xs[i] - xs[i - 1]) / dt
                if speed > 55.0 and (t - last_step_t) >= 0.42:
                    last_step_t = t
                    pitch = 165.0 + rng.uniform(-18.0, 22.0)
                    mix.place(mat_wood(rng, f=pitch, dur=0.09), t=t, gain=0.26, pan=pan, send=0.22)
            # Impact shake accent without lift (e.g., dramatic hit)
            if shakes[i] >= 3.0 and shakes[i - 1] < 3.0 and lifts[i] <= 4.0:
                mix.place(mat_sub(rng, f=64.0, dur=0.45), t=t, gain=0.55, pan=pan, send=0.32)

        # 2. Detect prominent head/body gesture turns (subtle air cloth-rustle + warm harmonic)
        last_turn_t = -1.0
        for bname, pts in (score_obj.spec.get("bone_tracks") or {}).items():
            if bname not in ("head", "body", "hinge"):
                continue
            for j in range(1, len(pts)):
                t0, a0 = pts[j - 1][0], pts[j - 1][1]
                t1, a1 = pts[j][0], pts[j][1]
                if abs(a1 - a0) >= 6.0 and (t0 - last_turn_t) >= 0.85:
                    last_turn_t = t0
                    mid_t = t0 + 0.25 * (t1 - t0)
                    f0, f1 = (280.0, 1250.0) if a1 > a0 else (1150.0, 280.0)
                    mix.place(mat_air(rng, dur=min(0.45, max(0.22, t1 - t0)), f0=f0, f1=f1, q=1.1), t=mid_t, gain=0.30, pan=0.0, send=0.40)

    if beacon and isinstance(beacon, dict) and "time" in beacon:
        mix.place(mat_glass(rng, 783.99, dur=1.1, bright=0.85), t=float(beacon["time"]), gain=0.45, pan=0.2, send=0.58)

    # Gentle closing resolution harmonic if few events occurred (e.g. quiet portrait hold)
    if len(mix.events) < 2 and duration >= 2.0:
        mix.place(mat_glass(rng, 659.25, dur=1.0, bright=0.55), t=duration * 0.42, gain=0.24, pan=0.12, send=0.55)

    pcm = mix.render(peak_db=-8.0)
    with wave.open(str(path), "wb") as wf:
        wf.setparams((2, 2, SR, 0, "NONE", ""))
        wf.writeframes((np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    return {"events": len(mix.events), "peak_db": -8.0, "sample_rate": SR}
