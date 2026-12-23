import {smooth, unit} from './stride.mjs';

export function waveAngles(rig, t) {
  const u = unit(t / rig.duration);
  const lift = smooth((u - 0.16) / 0.20) * (1 - smooth((u - 0.77) / 0.17));
  const phase = unit((u - 0.37) / 0.38);
  const sweep = Math.sin(Math.PI * 2 * rig.count * phase);
  return [lift * 44, lift * 122 + 17 * sweep];
}

// Mirror coordinates for a left-hand wave, then undo the mirror on the
// source image. The head, idle arm, clothes and stance stay pixel-aligned.
export function renderWave(asset, t, x, floor, height) {
  const rig = asset.auto_stride;
  const {w, h, sx, sy, ex, ey, radius: r, edge} = rig;
  const [arm, fore] = waveAngles(rig, t);
  const flip = rig.left ? `translate(${w} 0) scale(-1 1)` : '';
  const start = sy - r * 1.22;
  const cut = pad => `M-1 ${start} H${sx-r*.45} Q${sx+r*1.95} ${sy-r*.9} ${sx+r*.92} ${sy+r*2.0}
    L${edge.map(([x, y]) => [x + (y > .49 * h ? pad : 0), y].join(' ')).join(' L')} H-1 Z`;
  const image = '<use href="#waveSource"/>';
  const rest = `<g transform="${flip}">${image}</g>`;
  const moving = `
    <defs>
      <clipPath id="waveArm"><path d="${cut(-.10*r)}"/></clipPath>
      <clipPath id="waveUpper"><rect width="${w}" height="${ey-.56*r}"/><circle cx="${ex}" cy="${ey}" r="${1.21*r}"/></clipPath>
      <clipPath id="waveLower"><rect width="${w}" y="${ey+.56*r}" height="${h}"/><circle cx="${ex}" cy="${ey}" r="${1.21*r}"/></clipPath>
      <mask id="waveRest" maskUnits="userSpaceOnUse" x="0" y="0" width="${w}" height="${h}">
        <rect width="${w}" height="${h}" fill="white"/><path fill="black" d="${cut(.16*r)}"/>
      </mask>
      <clipPath id="waveFlank"><path d="M${sx-r*.4} ${sy-r*1.1} Q${sx-r*.3} ${sy+r} ${edge[0].join(' ')} L${sx+1.6*r} ${edge[0][1]} V${sy-r}Z"/></clipPath>
      <g id="wavePiece" clip-path="url(#waveArm)">${rest}</g>
    </defs>
    <g clip-path="url(#waveFlank)"><g transform="translate(${r*.98} 0) scale(.72 1) translate(${-r*2.1} 0)">${rest}</g></g>
    <g mask="url(#waveRest)">${rest}</g>
    <g transform="rotate(${arm} ${sx} ${sy})">
      <g clip-path="url(#waveUpper)"><use href="#wavePiece"/></g>
      <g transform="rotate(${fore} ${ex} ${ey})" clip-path="url(#waveLower)"><use href="#wavePiece"/></g>
    </g>`;
  return `<g transform="translate(${x} ${floor}) scale(${height/h}) translate(${-w/2} ${-h})">
    <defs><image id="waveSource" href="${asset.data_uri}" width="${w}" height="${h}"/></defs>
    <ellipse cx="${w/2}" cy="${h-6}" rx="${w*.48}" ry="${h*.017}" fill="#253141" opacity=".20"/>
    <g transform="${flip}">${arm ? moving : rest}</g></g>`;
}
