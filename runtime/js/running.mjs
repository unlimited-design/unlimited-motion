// One unit of progress is the distance between successive left/right support
// centres. The world coordinate of a planted shoe must not depend on speed.
import {mix, smooth, unit} from './stride.mjs';

const {abs, sin, cos, PI, min, max} = Math;

export function runRoute(distance, total, stride, walkUntil, through) {
  const count = max(1, Math.round(2 * total / stride));
  const step = through ? stride / 2 : total / count;
  const progress = min(distance, total) / step;
  const weight = smooth(progress / .62) * (through ? 1 : smooth((count - progress) / .85));
  const run = smooth((distance - walkUntil) / stride);
  // Enter running flight gradually. The last step shortens into double support.
  const support = i => {
    const speed = smooth((i * step - walkUntil) / stride);
    const braking = through ? 1 : smooth((count - i) / 2);
    return mix(.54, .29, speed * braking);
  };

  function foot(near, scale) {
    const parity = near ? 1 : 0;
    const j = 2 * Math.round((progress - parity) / 2) + parity;
    const rest = near ? 10 : -10;
    const from = j <= 1 ? rest : (j - 1) * step / scale;
    const to = !through && j >= count - 1 ? total / scale + rest : (j + 1) * step / scale;
    const start = max(0, j - 1 + support(j - 1));
    const end = through ? j + 1 - support(j + 1) : min(count, j + 1 - support(j + 1));
    const u = !through && j > count ? 1 : unit((progress - start) / (end - start));
    const arc = sin(PI * u) ** 2;
    const kick = cos(PI * u);
    const power = run * weight;
    // Heel recovers towards the seat before the shin swings through.
    const x = mix(from, to, smooth(u)) - min(distance, total) / scale
      - power * arc * (38 + 38 * kick);
    const lift = arc * mix(min(20, .14 * abs(to - from)), 85 * (1 + .66 * kick), power);
    const pitch = arc * mix(6 + 22 * kick, 30 + 68 * kick, power);
    return {x, lift, pitch};
  }
  return {foot, run, weight, progress};
}
