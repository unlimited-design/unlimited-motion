// All coordinates, including the pixel grid, use the final subject bitmap.
export function makeEyeLens(assets, duration) {
  const a = assets?.subject;
  const f = a?.eye_focus;
  if (!f) {
    return undefined;
  }
  return (t, mode, cx, cy, r) => {
    const pixels = mode === 'pixels';
    const p = Math.min(1, Math.max(0, t / duration / (pixels ? 0.31 : 0.78)));
    const u = p * p * (3 - 2 * p);
    const start = 1.8 * r / Math.hypot(a.width, a.height);
    const eye = r / (3.2 * f.radius);
    const k = pixels ? eye * (r / 8 / eye) ** u : start * (eye / start) ** u;
    // Interpolate target offset in screen space so the eye never leaves the lens.
    const mix = (from, to) => to + (from - to) * (1 - u) * (pixels ? eye : start) / k;
    const x = pixels ? mix(f.x, f.hx) : mix(a.width / 2, f.x);
    const y = pixels ? mix(f.y, f.hy) : mix(a.height / 2, f.y);
    let grid = '';
    if (pixels && u > 0.72) {
      const alpha = (u - 0.72) / 0.28;
      grid = '<g opacity="' + alpha + '" stroke="#142132" stroke-width="' + (0.026 * k) + '">' +
        a.eye_pixels.map((color, i) =>
          `<rect x="${cx + (Math.floor(f.hx) + i % 19 - 9 - x) * k}" y="${cy + (Math.floor(f.hy) + Math.floor(i / 19) - 9 - y) * k}" width="${k}" height="${k}" fill="${color}"/>`
        ).join('') + '</g>';
    }
    return `<g data-eye="${mode}"><defs><clipPath id="measuredEye"><circle cx="${cx}" cy="${cy}" r="${r}"/></clipPath></defs>
      <g clip-path="url(#measuredEye)"><image x="${cx - x * k}" y="${cy - y * k}" width="${a.width * k}" height="${a.height * k}" href="${a.data_uri}"/>${grid}</g>
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="#77dfff" stroke-width="4"/></g>`;
  };
}
