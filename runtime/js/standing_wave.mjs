import {smooth, unit} from './stride.mjs';

export function waveAngles(rig, t) {
  const u = unit(t / rig.duration);
  const lift = smooth((u - 0.16) / 0.20) * (1 - smooth((u - 0.77) / 0.17));
  if (lift === 0) {
    return [0, 0, 0];
  }
  const phase = unit((u - 0.37) / 0.38);
  const sweep = Math.sin(Math.PI * 2 * rig.count * phase);
  // The hand follows the forearm with a slight delay and settles first.
  const follow = unit((u - 0.385) / 0.38);
  const wrist = 11 * Math.sin(Math.PI * 2 * rig.count * follow) + 6 * Math.sin(Math.PI * lift);
  return [lift * 44 + 2.2 * sweep, lift * 122 + 17 * sweep, wrist];
}

// Mirror coordinates for a left-hand wave, then undo the mirror on the
// source image. The head, idle arm, clothes and stance stay pixel-aligned.
export function renderWave(asset, t, x, floor, height) {
  const rig = asset.auto_stride;
  const {w, h, sx, sy, ex, ey, radius: r, edge} = rig;
  const {er = r, wx, wy, wr} = rig;
  const [arm, fore, wrist] = waveAngles(rig, t);
  const flip = rig.left ? `translate(${w} 0) scale(-1 1)` : '';
  const start = sy - r * 1.22;
  const cut = pad => `M-1 ${start} H${sx-r*.45} Q${sx+r*1.95} ${sy-r*.9} ${sx+r*.92} ${sy+r*2.0}
    L${edge.map(([x, y]) => [x + (y > .49 * h ? pad : 0), y].join(' ')).join(' L')} H-1 Z`;
  const image = '<use href="#waveSource"/>';
  const rest = `<g transform="${flip}">${image}</g>`;
  const piece = '<use href="#wavePiece"/>';
  const distal = wr ? `
    <clipPath id="waveSleeve"><rect width="${w}" height="${wy + 1}"/></clipPath>
    <clipPath id="waveHand"><rect y="${wy - .24*wr}" width="${w}" height="${h}"/></clipPath>
    <g clip-path="url(#waveSleeve)">${piece}</g>
    <g transform="rotate(${wrist} ${wx} ${wy})" clip-path="url(#waveHand)">${piece}</g>` : piece;
  const moving = `
    <defs>
      <clipPath id="waveArm"><path d="${cut(-.10*r)}"/></clipPath>
      <clipPath id="waveUpper"><rect width="${w}" height="${ey+1}"/></clipPath>
      <clipPath id="waveLower"><rect width="${w}" y="${ey-1}" height="${h}"/></clipPath>
      <clipPath id="waveElbow"><circle cx="${ex}" cy="${ey}" r="${er}"/></clipPath>
      <radialGradient id="waveSeam"><stop offset=".45" stop-color="white"/><stop offset="1" stop-color="white" stop-opacity="0"/></radialGradient>
      <mask id="waveFold" maskUnits="userSpaceOnUse" x="0" y="0" width="${w}" height="${h}">
        <circle cx="${ex}" cy="${ey}" r="${er}" fill="url(#waveSeam)"/>
      </mask>
      <mask id="waveRest" maskUnits="userSpaceOnUse" x="0" y="0" width="${w}" height="${h}">
        <rect width="${w}" height="${h}" fill="white"/><path fill="black" d="${cut(.16*r)}"/>
      </mask>
      <clipPath id="waveFlank"><path d="M${sx-r*.4} ${sy-r*1.1} Q${sx-r*.3} ${sy+r} ${edge[0].join(' ')} L${sx+1.6*r} ${edge[0][1]} V${sy-r}Z"/></clipPath>
      <g id="wavePiece" clip-path="url(#waveArm)">${rest}</g>
    </defs>
    <g clip-path="url(#waveFlank)"><g transform="translate(${r*.98} 0) scale(.72 1) translate(${-r*2.1} 0)">${rest}</g></g>
    <g mask="url(#waveRest)">${rest}</g>
    <g transform="rotate(${arm} ${sx} ${sy})">
      <g clip-path="url(#waveElbow)">${piece}</g>
      <g clip-path="url(#waveUpper)">${piece}</g>
      <g transform="rotate(${fore} ${ex} ${ey})" clip-path="url(#waveLower)">${distal}</g>
      <g transform="rotate(${fore*.5} ${ex} ${ey})" mask="url(#waveFold)">${piece}</g>
    </g>`;
  return `<g transform="translate(${x} ${floor}) scale(${height/h}) translate(${-w/2} ${-h})">
    <defs><image id="waveSource" href="${asset.data_uri}" width="${w}" height="${h}"/></defs>
    <ellipse cx="${w/2}" cy="${h-6}" rx="${w*.48}" ry="${h*.017}" fill="#253141" opacity=".20"/>
    <g transform="${flip}">${arm ? moving : rest}</g></g>`;
}
