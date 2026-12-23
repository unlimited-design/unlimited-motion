// Stance is sampled in world space. During swing the same paw moves to its next print.
const {sin, cos, PI, hypot, atan2, sqrt} = Math;
export const unit = x => Math.min(1, Math.max(0, x));
export const smooth = x => unit(x) ** 2 * (3 - 2 * unit(x));
export const mix = (a, b, u) => a + (b - a) * u;
export function printAt(phase, track, duty, clearance) {
  const n = Math.floor(phase);
  const f = phase - n;
  const u = unit((f - duty) / (1 - duty));
  return {
    x: mix(track(n + duty / 2), track(n + 1 + duty / 2), smooth(u)),
    lift: clearance * sin(PI * u) ** 2,
    plant: f <= duty,
    u,
  };
}
export function hinge(x, y, X, Y, a, b, sign = 1) {
  const l = Math.max(.001, hypot(X - x, Y - y));
  const ux = (X - x) / l;
  const uy = (Y - y) / l;
  const s = Math.min(a, (a * a - b * b + l * l) / (2 * l));
  const q = sign * sqrt(Math.max(0, a * a - s * s));
  return [x + ux * s + uy * q, y + uy * s - ux * q];
}
const group = (tr, body) => `<g transform="${tr}">${body}</g>`;
export function quadruped(asset, t, p) {
  const cat = p.species === 'tiger';
  const h = cat ? 330 : 394;
  const sc = p.scale;
  const floor = p.floor;
  const air = unit(p.air || 0);
  const arc = 4 * air * (1 - air);
  const tuck = arc ** 2;
  const step = cat ? 302 : 246;
  const phase = p.distance / sc / step;
  const gait = cat ? 1 : p.weight;
  const bob = (cat ? 8 : 4) * gait * cos(4 * PI * phase) * (1 - arc) + (p.compress || 0) + 1.4 * sin(3 * t);
  const lift = arc * 119;
  const base = h - 13;
  const ink = cat ? '#4f433b' : '#413b3b';
  const fur = cat ? '#fff9ed' : '#474956';
  const gold = cat ? '#fff9ed' : '#d18c4c';
  const path = (d, c, b = 'none', w = 1.3) => `<path d="${d}" fill="${c}" stroke="${b}" stroke-width="${w}"/>`;
  const photo = (name, d) => `<clipPath id="${name}"><path d="${d}"/></clipPath><g clip-path="url(#${name})"><use href="#animalTexture"/></g>`;
  const defs = `<defs><image id="animalTexture" width="480" height="${h}" preserveAspectRatio="none" href="${asset.data_uri}"/></defs>`;
  function bone(a, b, r, R, c, stripes) {
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const l = hypot(dx, dy);
    const shape = path(`M${-r} 0a${r} ${r} 0 1 1 ${2 * r} 0 L${R} ${l}a${R} ${R} 0 1 1 ${-2 * R} 0Z`, c);
    let marks = '';
    if (cat) {
      for (let i = 1; i <= stripes; i++) {
        const k = i / (stripes + 1);
        const w = mix(r, R, k);
        const y = l * k;
        marks += path(`M${-w} ${y - 4} q${w * .6} 7 ${1.73 * w} 9 q${-w} 3 ${-1.73 * w} 0Z`, '#302820');
      }
    }
    return group(`translate(${a}) rotate(${-atan2(dx, dy) * 180 / PI})`, shape + marks);
  }
  function leg(front, near) {
    const offset = (front ? 0 : cat ? .5 : .24) + (near ? 0 : .5);
    const x = front ? (cat ? 332 : 315) : (cat ? 174 : 128);
    const y = (front ? (cat ? 139 : 215) : (cat ? 109 : 190)) + bob +
      (cat && p.flight && front ? 19 * Math.exp(-(((t - p.flight.end - .08) / .073) ** 2)) : 0);
    const foot = printAt(
      phase + offset,
      z => (cat ? (z - offset) * step : Math.min(p.total / sc, Math.max(0, (z - offset) * step))),
      cat ? .44 : .62,
      cat ? 55 : 33,
    );
    const shift = foot.x - p.distance / sc;
    let ax = x + (near ? -14 : 14) + (front ? 9 : -33) + mix(shift, front ? 66 : -82, tuck);
    let ay = base - mix(foot.lift * gait, front ? 60 : 37, tuck);
    if (cat && p.flight) {
      const {start, end, launch, land} = p.flight;
      const dt = t - start;
      const after = t - end;
      const k = smooth((dt + .21) / .15) * (1 - smooth((after - .15) / .20));
      const split = near ? 0 : .035;
      const rearDelay = front ? 0 : .135;
      const contact = after - rearDelay - split;
      // Hind paws push from the last footprint. Forepaws reach the landing first.
      const push = unit((dt + .02) / .27);
      const release = smooth(push);
      const splitPose = smooth((dt + .05) / .26) * (1 - smooth((after + .28) / .28));
      const offsetX = (near ? -1 : 1) * (11 + 32 * splitPose);
      const planted = (launch - p.distance) / sc - 55;
      const reach = (land - p.distance) / sc + (rearDelay + split) * 960 + 58;
      const startX = front ? 45 : Math.max(-118, planted);
      const flightX = mix(front ? 35 : -90, front ? 88 : -40, smooth((air - .34) / .52));
      const endX = Math.max(-100, Math.min(102, reach));
      const landBlend = smooth((contact + .24) / .22);
      ax = mix(ax, x + offsetX + mix(mix(startX, flightX, release), endX, landBlend), k);
      const fold = (front ? 48 : 40) + (near ? 13 : -13) * splitPose;
      const startLift = front ? 55 * smooth((dt + .18) / .17) : 0;
      const sole = mix(startLift, fold, release) * (1 - smooth((contact + .24) / .24));
      ay = mix(ay, base - sole, k);
    }
    const paw = [ax, ay];
    // Rear stifle points forward; hock folds back. Fore elbows flex behind the shoulder.
    const wrist = [ax - (front ? 4 : 27) - (front ? 0 : 10 * sin(PI * foot.u)), ay - (front ? 45 : 61)];
    const knee = hinge(x, y, ...wrist, front ? 76 : 84, front ? 68 : 78, front ? -1 : 1);
    const c = near ? fur : cat ? '#c9bfb0' : '#373642';
    const low = near ? gold : cat ? '#dcd2c2' : '#a56737';
    return bone([x, y], knee, front ? 34 : 42, front ? 23 : 26, c, 3) +
      bone(knee, wrist, front ? 23 : 26, 14, cat ? low : c, 2) + bone(wrist, paw, 14, 11, low, 1) +
      group(`translate(${paw})`, path('M-11 0Q-13 13 -5 13H25Q31 9 23 1Q19 -3 8 -5Z', low) +
        path('M10 6l2 6M17 6l3 6', 'none', ink, 1.5));
  }
  const tailMotion = sin(phase * 2 * PI) * 11 + sin(t * 4) * 6;
  const tail = group(`translate(0 ${bob}) rotate(${tailMotion} ${cat ? '154 88' : '116 188'})`,
    cat ? `<path d="M154 88 C93 39 85 180 32 144 Q4 132 26 92" fill="none" stroke="#fff8e9" stroke-width="19"/>
    <path d="M154 88 C93 39 85 180 32 144 Q4 132 26 92" fill="none" stroke="#292422" stroke-width="19" stroke-dasharray="12 12"/>` :
    path('M138 150 Q78 136 60 219 Q48 262 7 282 Q-10 305 18 303 Q78 294 102 228 L144 195Z', fur));
  const torso = photo('bodyCut', cat ? 'M112 27 L152 0 H365 L414 78 L398 164 Q347 240 236 191 Q189 131 132 188 L103 154Z' :
    'M53 97H336L389 199Q355 309 206 257 Q136 218 82 232 L57 191Z');
  const nod = cat ? 2 * sin(phase * 2 * PI) + 6 * arc * (2 * air - 1) : p.nod;
  const head = group(`rotate(${nod} ${cat ? '361 93' : '331 153'})`,
    photo('headCut', cat ? 'M339 0H480V153L421 169Q306 129 339 0Z' : 'M278 0H480V166L392 197Q334 198 278 111Z'));
  const body = group(`translate(0 ${bob})`, torso + head);
  return group(`translate(${p.x} ${floor}) scale(${sc})`, defs +
    `<ellipse cx="231" cy="2" rx="${174 - arc * 40}" ry="11" fill="#45351e" opacity="${.19 - .09 * arc}"/>` +
    group(`translate(0 ${-h - lift})`, tail + leg(false, false) + leg(true, false) + body + leg(false, true) + leg(true, true)));
}

// Heavy quadrupeds. The shoulders follow the body while each planted sole
// stays at its world anchor until the corresponding transfer window.
export function heavyLegs(p) {
  const {x, y, floor, travel, progress, scale} = p;
  const g = (a, b, c, d, w, color) => '<path d="M' + a + ' ' + b + ' L' + c + ' ' + d +
    '" stroke="' + color + '" stroke-width="' + w + '" stroke-linecap="round"/>';
  function leg([cx, start, end, near, front]) {
    // Split the transfer into two prints to limit splay on long tracks.
    const phase = 2 * progress;
    const cycle = Math.floor(phase);
    const swing = unit((phase - cycle - start) / (end - start));
    const ax = cx * scale + travel * .5 * (cycle + smooth(swing));
    const ay = floor - 18 - 16 * sin(PI * swing) ** 2;
    const hip = x + cx * scale;
    const top = y + (front ? 184 : 190);
    const kx = (hip + ax) / 2 + (front ? -1 : 1) * (3 + 12 * sin(PI * swing));
    const ky = (top + ay) / 2;
    const fill = near ? '#af9180' : '#795e50';
    const edge = '#493327';
    const shape = (c, w) => g(hip, top, kx, ky, 54 + w, c) + g(kx, ky, ax, ay, 42 + w, c) +
      '<ellipse cx="' + (ax + 4) + '" cy="' + (ay + 6) + '" rx="' + (26 + w / 2) + '" ry="' + (12 + w / 2) + '" fill="' + c + '"/>';
    return shape(edge, 3) + shape(fill, 0) + group('translate(' + ax + ' ' + ay + ')',
      '<path d="M0 17q4-15 11 0q3-14 11-2" fill="#efd0aa" stroke="#634b3b"/><path d="M-13 -20q10 5 20 0" fill="none" stroke="#745342"/>');
  }
  return group('translate(' + p.origin + ' 0)',
    group('translate(' + x + ' ' + y + ')', '<path d="M14 175Q18 243 6 281" stroke="#604331" stroke-width="6" fill="none"/><ellipse cx="6" cy="284" rx="5" ry="12" fill="#483529"/>') +
    leg([112, .42, .87, false, false]) + leg([250, .12, .56, false, true]) +
    '<ellipse cx="' + (x + 154 * scale) + '" cy="' + (y + 190) + '" rx="115" ry="55" fill="#af9180"/>' +
    leg([64, 0, .42, true, false]) + leg([199, .59, 1, true, true]));
}
