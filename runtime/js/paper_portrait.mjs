export function paperPortrait(look, scene, motion) {
  // A single vector rig drives the transparent proof and every rendered frame.
  // The caller supplies validated shape choices and RGB swatches only.
  const TRACKS={
    gates: [[0, 0], [.36, 0], [.75, .042], [1.4, .44], [2.12, .91], [2.86, 1], [12, 1]],
    push: [[0, .942], [2, .967], [5.6, 1], [9.3, 1.013], [11.5, 1.005], [12, 1.005]],
    lift: [[0, 16], [1.1, 14], [3.4, 0], [12, 0]],
    nod: [[0, 0], [2.6, 0], [3.25, 1.6], [3.75, 0], [5.28, -1.5], [7.44, -.25], [8.15, 2.25], [8.68, -.3], [10, 0], [12, 0]],
    tilt: [[0, 0], [3.65, 0], [5.3, 2.1], [6.8, 3.25], [7.8, 3.05], [8.5, 1.8], [10.47, 0], [12, 0]],
    breath: [[0, 0], [2.35, -.7], [4.1, .27], [6.45, -.7], [8.8, .27], [10.8, -.54], [12, 0]],
    hair: [[0, 0], [2.45, -1.22], [3.65, .8], [5.6, -1], [6.95, .9], [8.44, -1.35], [10.2, 1.25], [11.75, 0], [12, 0]],
    blink: [[0, 0], [3.02, 0], [3.128, 1], [3.18, 1], [3.36, 0], [7.95, 0], [8.075, 1], [8.15, 1], [8.34, 0], [10.72, 0], [10.825, 1], [10.86, 1], [11.025, 0], [12, 0]],
    look: [[0, 0], [3.9, 0], [4.45, .78], [5.93, 1], [7.6, .91], [8.45, .65], [9.24, .98], [9.94, 0], [12, 0]],
    smile: [[0, 0], [3.11, .03], [4.55, .38], [6.1, .76], [7.35, .92], [8.12, 1], [9.73, .93], [11.42, .64], [12, .64]],
    sway: [[0, -.7], [2, .65], [3.3, -.55], [5.65, .72], [7.47, -.82], [9.35, .67], [11.2, -.25], [12, 0]],
    glow: [[0, 0], [2.6, .15], [5.6, .94], [7.9, .47], [10.58, 1], [12, .77]]
  };
  if (motion!=='butterfly') {
    TRACKS.look=[[0, 0], [12, 0]];
    TRACKS.tilt=motion==='nod'?[[0, 0], [4, -2], [6, 0], [8, 1.4], [10.6, 0], [12, 0]]:[[0, 0], [4, 0], [7, -1.7], [11, 0], [12, 0]];
    TRACKS.nod=motion==='nod'?[[0, 0], [3.4, 0], [4, -1.6], [4.6, 5.8], [4.93, 5.5], [5.62, -.6], [6.2, 0], [7.7, 0], [8.16, 3.6], [8.85, 0], [12, 0]]:[[0, 0], [4, 0], [6.4, -1], [10, 0], [12, 0]];
    TRACKS.blink=[[0, 0], [3, 0], [3.13, 1], [3.23, 1], [3.4, 0], [4.52, 0], [4.67, 1], [4.92, 1], [5.09, 0], [8, 0], [8.13, 1], [8.29, 1], [8.43, 0], [12, 0]];
  }
  const pi=Math.PI;
  const clamp=a => Math.min(1, Math.max(0, a));
  const sm=a => (a=clamp(a), a*a*(3-2*a));
  const f=x => +(+x).toFixed(3);
  const P=(d, c, extra='') => '<path d="'+d+'" fill="'+c+'" '+extra+'/>';
  const S=(d, c, w=1, extra='') => P(d, 'none', 'stroke="'+c+'" stroke-width="'+w+'" stroke-linecap="round" stroke-linejoin="round" '+extra);
  const C=(x, y, r, c, extra='') => '<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'" '+extra+'/>';
  const R=(x, y, w, h, c, extra='') => '<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'" '+extra+'/>';
  const E=(x, y, w, h, c, extra='') => '<ellipse cx="'+x+'" cy="'+y+'" rx="'+w+'" ry="'+h+'" fill="'+c+'" '+extra+'/>';
  const G=(tr, html, extra='') => '<g transform="'+tr+'" '+extra+'>'+html+'</g>';
  const T=(x, y, a=0, k=1) => 'translate('+f(x)+' '+f(y)+') rotate('+f(a)+') scale('+f(k)+')';
  const alpha=a => 'opacity="'+f(clamp(a))+'"';
  const many=(n, fn) => Array.from({length: n}, (_, i) => fn(i)).join('');
  const ref=(id, tr='', extra='') => '<use href="#'+id+'" transform="'+tr+'" '+extra+'/>';
  const u=id => 'url(#'+id+')';
  const ring=(x, y, r, c, w, attr='') => C(x, y, r, 'none', 'stroke="'+c+'" stroke-width="'+w+'" '+attr);
  const noise=n => {
    let x=Math.sin(79.738*n+111.234)*42297;
    return x-Math.floor(x);
  };
  const grad=(id, cols, rad=false, props='') => {
    let tag=rad?'radialGradient':'linearGradient';
    return '<'+tag+' id="'+id+'" '+(props||(!rad?'x1="0" x2=".4" y1="0" y2="1"':''))+'>'+cols.map((c, i) => '<stop offset="'+f(i/(cols.length-1))+'" stop-color="'+c+'"/>').join('')+'</'+tag+'>';
  };
  const trim='#f6cd82';
  const paper='#ffe9bf';
  const dark='#621023';
  const wine='#741026';
  const shapes=() => {
    let fibers='';
    let grain='';
    let darkFibers='';
    for (let i=0; i<370; i++) {
      let seg='M'+f(noise(5*i)*132)+' '+f(noise(5*i+1)*132)+'l'+f((noise(i*5+3)-.5)*(i%6?3:26))+' '+f((noise(i*5+4)-.5)*(i%6?2:7));
      if (i%3===0) {
        fibers+=seg;
      } else if (i%3===1) {
        grain+=seg;
      } else {
        darkFibers+=seg;
      }
    }
    let a=grad('gold', ['#ffe8a5', '#d59442', '#ffdf8e', '#b7662a', '#ffe7a1'], false, 'x1="0" x2=".8" y1="0" y2=".76"')+
 grad('wall', scene==='jade'?['#fff7cf', '#a9d9b3', '#45928a']:scene==='night'?['#344065', '#1e264e', '#101533']:['#ffefd0', '#f3c99a', '#e09c67'], true, 'cx=".49" cy=".41" r=".76"')+
 grad('sky', ['#fff3d0', '#ffdfad', '#f5b077'])+grad('red', ['#eb4532', '#c8202d', '#860f24'])+grad('plum', ['#b4192c', '#841128', '#580f25'])+
 grad('gate', ['#e34232', '#b71528', '#700f24'], true, 'cx=".48" cy=".46" r=".7"')+grad('bud', ['#ff7850', '#de2d2e', '#951228'])+
 grad('leaf', ['#af1525', '#6a1025'])+

 grad('sleeve', ['#b51e2b', '#770f22', '#4a1223'])+
 '<filter id="shade" x="-30%" y="-30%" width="160%" height="170%"><feDropShadow dx="0" dy="5" stdDeviation="4.2" flood-color="#561320" flood-opacity=".27"/></filter>'+
 '<filter id="small" x="-30%" y="-30%" width="160%" height="160%"><feDropShadow dx="1.4" dy="2" stdDeviation="1.45" flood-color="#621121" flood-opacity=".38"/></filter>'+
 '<clipPath id="moon"><circle cx="640" cy="350" r="288"/></clipPath>'+
 '<clipPath id="half"><rect x="0" y="0" width="658" height="720"/></clipPath>'+
 '<pattern id="papergrain" patternUnits="userSpaceOnUse" width="132" height="132">'+S(fibers, '#fff2c7', .72, alpha(.31))+S(grain, '#672a1a', .56, alpha(.23))+S(darkFibers, '#f8ce88', .58, alpha(.32))+'</pattern>'+
 '<pattern id="lattice" width="92" height="92" patternUnits="userSpaceOnUse">'+S('M0 0L92 92M-46 46L46 -46M46 138L138 46M0 92L92 0M-46 46L46 138M46 -46L138 46', '#8f1724', 7)+P('M46 21L71 46 46 71 21 46Z M46 32L32 46 46 60 60 46Z', '#da4936', 'fill-rule="evenodd"')+C(46, 46, 6, '#efa85f')+'</pattern>'+
 '<pattern id="waves" width="52" height="28" patternUnits="userSpaceOnUse">'+many(3, i => S('M'+(i*26-26)+' '+(i%2?28:14)+'a26 23 0 0 1 52 0m-46 0a20 17 0 0 1 40 0m-34 0a14 11 0 0 1 28 0m-22 0a8 5 0 0 1 16 0', '#ffcf76', 1.3))+'</pattern>';
    a+='<g id="cloud">'+S('M0 20H84C76 -5 111 -18 120 2C130 -28 176 -22 179 4C200 -2 209 11 202 18H247M21 30H154C192 30 190 6 172 8C156 10 166 25 173 18M70 40H221M232 40H246M259 18H278M99 13C98 5 109 4 111 12M137 9C144 -5 153 -5 159 0', '#fff0c0', 3)+'</g>';
    a+='<g id="sprig">'+P('M0 0Q16 -28 57 -13Q42 11 0 0 M8 -2Q35 -10 51 -12Q20 -12 8 -2', wine, 'fill-rule="evenodd"')+S('M1 0Q23 -10 52 -12', trim, 1.1)+'</g>';
    a+='<g id="drop">'+P('M0 0C-19 -9 -8 -29 11 -31C15 -14 8 -5 0 0', u('bud'))+P('M0 0L9 -27Q-4 -17 0 0', '#fc8661')+'</g>';
    for (let j=0; j<3; j++) {
      const petals=[u('bud'), u('gold'), '#ffedc1'][j];
      const inset=[paper, wine, '#b81f28'][j];
      const line=[trim, '#9f2226', '#dd682f'][j];
      a+='<g id="flower'+j+'">'+many(5, i => G('rotate('+(72*i)+')',
        P('M0 1C-7 -2 -29 -21 -17 -35Q-10 -44 0 -38Q9 -43 16 -36C30 -21 7 -2 0 1Z', petals, 'stroke="'+line+'" stroke-width=".8"')+
 P('M-2 -7C-9 -15 -15 -24 -10 -30C-10 -19 -4 -17 -2 -7M3 -6Q18 -23 9 -32Q10 -20 3 -6M0 -13Q-6 -22 0 -32Q6 -23 0 -13', inset, alpha(.9))
      ))+C(0, 0, 9, inset)+many(10, i => G('rotate('+36*i+')', S('M0 0V-16', inset, 1.2)+C(0, -15, 1.85, inset)))+C(0, 0, 4, petals)+'</g>';
    }
    a+='<g id="peony">'+many(11, i => G('rotate('+(360*i/11)+')', P('M0 0C-18 -4 -37 -39 -21 -57Q-15 -68 -7 -60Q-2 -72 7 -62Q22 -69 23 -49C34 -26 4 -5 0 0Z', u('red'), 'stroke="#fdb366" stroke-width="1.3"')+P('M0 -7Q-21 -32 -15 -50Q-12 -34 0 -22Q20 -52 11 -55Q24 -44 0 -7M0 -27Q-9 -39 0 -54Q9 -41 0 -27', trim)))+ref('flower2', T(0, 0, 16, 1.04))+ref('flower0', T(0, 0, 52, .65))+'</g>';
    a+='<g id="flame">'+P('M-11 -4L-11 -23Q-4 -20 0 -31Q4 -20 11 -23V-4L0 -14Z', u('gold'))+P('M0 -17L-4 -21 0 -26 4 -21Z', wine)+C(0, -5, 2.3, trim)+'</g>';
    return a;
  };

  // All parts share a 600-square design space. Head and shoulders overlap at the neck.
  const {hair, bangs, outfit, pin, beard, face, eyes, glasses, coat, collar}=look;
  const ink='#341c2b';
  const hue=look.hairColor;
  const skin=look.skin;
  const edge=(w=3, c=ink) => 'stroke="'+c+'" stroke-width="'+w+'" stroke-linejoin="round" stroke-linecap="round"';
  const cut=(d, c, w=3, k=ink) => P(d, c, edge(w, k));
  const pair=fn => fn(1)+G('translate(600 0) scale(-1 1)', fn(-1));
  const mix=(a, b, v) => '#'+[1, 3, 5].map(i => Math.round(parseInt(a.slice(i, i+2), 16)*(1-v)+parseInt(b.slice(i, i+2), 16)*v).toString(16).padStart(2, '0')).join('');
  const deep=a => mix(a, '#150f24', .48);
  const lit=a => mix(a, '#ffcf9c', .33);
  const shade=mix(skin, '#b14231', .41);
  const hairInk=deep(hue);
  const glint=mix(hue, '#ef9785', .4);
  const lens=glasses!=='none';
  const short=hair==='short';
  const bare=hair==='bald';
  const eyeWidth=eyes==='round'?1:.95;
  const sparkle=(x, y, k) => G(T(x, y, 0, k), P('M0 -10Q1 -1 8 0Q1 1 0 10Q-1 1 -8 0Q-1 -1 0 -10Z', '#fff6c5'));
  const blossom='<g id="pinFlower">'+many(5, i => G('rotate('+72*i+')',
    cut('M-2 1C-23 -10 -17 -37 -5 -30L0 -27L5 -30C20 -36 21 -8 -2 1Z', u('ruby'), 1.7, '#a42d2e')+
 P('M0 -5Q-9 -13 -8 -23L0 -10L8 -23Q9 -13 0 -5', '#ffc679')+C(0, -18, 1.75, '#ffe4a4')))+C(0, 0, 8, u('metal'))+C(-2, -3, 3, '#fff3ca')+'</g>';
  const characterDefs=grad('mane', [lit(hue), hue, hairInk, hue])+
 grad('locks', [mix(hue, glint, .42), hue, hairInk])+
 grad('face', [mix(skin, '#fff8de', .64), mix(skin, '#fff3cd', .32), skin], true, 'cx=".49" cy=".42" r=".63"')+
 grad('neck', [shade, skin, lit(skin)])+grad('fabric', [lit(coat), coat, deep(coat)])+
 grad('lapel', [mix(coat, '#cec7fa', .32), coat, deep(coat)])+
 grad('iris', [ink, deep(look.iris), look.iris, mix(look.iris, '#ffa54b', .84)])+
 grad('metal', ['#fff7bc', '#feba51', '#bf5c20'])+grad('ruby', ['#ff7950', '#e52a39', '#9b122d'])+
 '<radialGradient id="rouge"><stop stop-color="#fa655e" stop-opacity=".76"/><stop offset="1" stop-color="#ff826c" stop-opacity="0"/></radialGradient>'+blossom;
  function eye(side, p) {
    const open=1-clamp(p.blink);
    const smile=clamp(p.smile);
    const id=side===1?'eyeLeft':'eyeRight';
    const height=eyes==='round'?52:eyes==='almond'?40:33;
    const high=f(-height*open-15*(1-open)+smile*2);
    const low=f((height-6*smile)*open-15*(1-open)+smile*2);
    const lid='M-39 0C-35 '+high+' 31 '+high+' 37 1';
    const shape=lid+'C31 '+low+' -34 '+low+' -39 0Z';
    const iris=E(0, -1, 30, 37, u('iris'), edge(2.6))+
 E(0, -7, 21, 28, '#241625')+
 P('M-28 7Q0 45 28 7Q24 32 0 34Q-23 31 -28 7', lit(look.iris))+
 C(-11*side, -16, 10, '#fffef4')+C(12*side, -10, 4.3, '#fffce2')+C(-19*side, 6, 2.7, paper)+
 sparkle(10*side, 13, .81)+S('M-17 21Q-15 24 -11 25M10 26Q14 25 18 20', '#ffdb8e', 2);
    const brow=G('translate(0 '+f(-smile*3)+')', P('M-47 -52Q-32 -75 -3 -68Q11 -65 18 -60Q14 -56 10 -58C-12 -63 -35 -66 -47 -52', hairInk));
    return G('translate(224 273) scale('+eyeWidth+' 1)', brow+
  '<clipPath id="'+id+'">'+P(shape, 'white')+'</clipPath>'+
  G('', P(shape, '#fffdf4')+G(T(1.3+5.7*p.look*side, -1.3*smile-2*p.look), iris), 'clip-path="url(#'+id+')" '+alpha(sm(open*4)))+
  S('M-38 0C-34 '+low+' 31 '+low+' 37 1', '#753431', 1.9, alpha(open))+
  S(lid, ink, 5.5)+P('M-40 2Q-41 -8 -49 -16Q-43 -13 -36 -12L-32 -8Z', ink, alpha(open))+
  P('M-41 0L-51 -9L-37 -5Z', ink, alpha(open))+
  S('M-18 39Q-10 44 -2 42', shade, 1.4, alpha(open*.58)));
  }
  function spectacles() {
    if (!lens) {
      return '';
    }
    const frame=glasses==='round'?'M-57 0a57 54 0 1 0 114 0a57 54 0 1 0 -114 0':'M-57 -31Q-56 -44 -42 -44H43Q58 -44 57 -29L53 20Q51 43 29 43H-34Q-53 42 -54 23Z';
    return pair(() => G(T(224, 273), S(frame, '#382638', 6.6)+S('M-54 -8L-86 -19', '#392638', 7)+
    S(glasses==='round'?'M-45 -26Q-37 -42 -20 -45':'M-48 -24Q-48 -36 -35 -36', '#ffdfb4', 3)+C(-55, -11, 2.4, trim)))+
    S('M281 267Q300 254 319 267', '#382638', 6.5);
  }
  function cheeks(p) {
    const joy=clamp(p.smile);
    const wide=face==='wide'?1.055:face==='oval'?.941:1;
    const facePath='M132 215Q136 67 300 67Q463 68 468 225L465 285C460 367 385 414 300 418C215 415 141 371 135 285Z';
    const lip='M'+f(280-joy*4)+' '+f(341-joy*3)+'Q300 350 '+f(320+joy*4)+' '+f(341-joy*3)+'C315 '+f(350+joy*20)+' 285 '+f(350+joy*20)+' '+f(280-joy*4)+' '+f(341-joy*3)+'Z';
    const head=G('translate(300 0) scale('+wide+' 1) translate(-300 0)',
      pair(() => E(132, 304, 29, 34, skin, edge(3.4, '#67333b'))+P('M113 304Q118 276 140 304Q122 297 125 316Q117 315 113 304', shade))+
   cut(facePath, u('face'), 3.9, mix(shade, ink, .6))+
   P('M139 272C145 347 211 399 300 406C389 401 456 348 462 269L462 294Q448 401 300 416Q147 397 139 289Z', shade, alpha(.45)));
    let chin='';
    if (beard==='full') {
      chin=P('M147 298Q164 360 221 373Q239 378 258 371Q300 390 342 371Q361 378 379 373Q436 360 453 298Q447 415 300 424Q153 415 147 298', hue);
    }
    if (beard==='goatee') {
      chin=P('M270 380Q300 392 330 380L320 415Q300 431 280 415Z', hue);
    }
    if (beard!=='none') {
      chin+=pair(() => P('M300 326Q280 313 254 343Q278 337 300 332Z', hue));
    }
    return head+pair(s => E(192, 320, 49, 26, u('rouge'), alpha(.75+.21*joy))+
  many(3, i => S('M'+(177+i*10)+' 319l-4 7', '#d96255', 2.25))+C(182, 313, 2.6, '#fff6dc')+eye(s, p))+
  P('M295 315Q298 307 305 315Q301 320 295 315', shade)+chin+
  '<clipPath id="smileMask">'+P(lip, 'white')+'</clipPath>'+P(lip, '#882339')+
  E(300, 361-2*joy, 22, 10, '#ff8073', 'clip-path="url(#smileMask)"')+
  S(lip, '#652132', 3.6)+spectacles();
  }
  function fringe() {
    if (bare) {
      return '';
    }
    const a=bangs==='center'?300:bangs==='left'?255:359;
    const mirror=bangs==='left';
    const shape=bangs==='fringe'?'M101 256C73 111 178 22 299 23Q509 16 498 254L449 260L435 182L369 197L362 177L357 199H264L255 164L245 198L168 185L146 273Z':
      bangs==='swept'?'M109 270Q79 141 132 109L103 112L186 53L170 38L276 42Q381 4 434 57L416 67Q526 106 490 248L458 252Q434 177 392 137Q295 191 182 182L201 161Q155 167 134 264Z':
        bangs==='none'?'M105 279C78 75 171 36 300 23Q503 22 497 264L469 265Q441 107 300 113Q161 108 135 269Z':
          'M102 279C59 107 191 14 300 23Q513 17 496 270L465 284Q448 186 '+a+' 112Q'+(a-30)+' 146 222 166Q148 191 131 282Z';
    let hairline=cut(shape, u('locks'), 4, hairInk);
    if (bangs==='fringe') {
      hairline+=many(7, i => S('M'+(184+35*i)+' 114q-13 35 -6 66', hairInk, 3));
    } else {
      hairline+=P('M124 211Q137 45 310 51Q253 58 217 95Q155 118 124 211M368 61Q466 88 476 199Q452 104 402 103L418 103Z', glint, alpha(.55))+
   P('M155 138Q175 97 232 79L201 101L233 89Q199 105 155 138M250 71L235 82L272 65ZM405 89L430 104L423 89Q451 106 462 140Z', lit(hue))+
   S('M137 157Q153 74 267 54M179 147Q197 127 226 117M360 58Q400 106 419 118', glint, 2.4);
    }
    if (mirror) {
      hairline=G('translate(600 0) scale(-1 1)', hairline);
    }
    if (short) {
      hairline+=P('M124 160L82 187L97 131L74 129L143 89L145 141Z M475 163L515 199L509 146L528 146L464 98Z', hue);
    }
    return hairline+pair(() => P('M104 185C96 224 109 267 135 292L145 231L152 199Z', u('locks')));
  }
  function hairpin() {
    if (pin==='none'||bare) {
      return '';
    }
    const piece=pin==='plum'?P('M-4 9Q3 -27 20 -53Q33 -27 9 9Q31 -18 58 -11Q48 15 5 10Z', u('metal'))+
 ref('pinFlower', T(13, 16, 20, .64))+ref('pinFlower', T(-9, -6, -10, 1.03)):
      pin==='bow'?cut('M0 0Q-69 -76 -50 16Q-52 35 0 9Q57 42 53 0Q63 -51 0 0Z', u('ruby'), 3, '#73122c')+C(0, 3, 12, u('metal')):
        cut('M0 -39L11 -11L43 -9L17 11L25 43L0 25L-25 43L-17 11L-43 -9L-11 -11Z', u('metal'))+sparkle(0, 0, 1.4);
    return G(T(461, 178, 14), piece);
  }
  function hairBack(p) {
    if (bare) {
      return '';
    }
    const long=hair==='long'||hair==='waves';
    const wave=hair==='waves';
    const tail=hair==='ponytail'?cut('M407 122Q557 50 547 260Q526 426 567 456Q467 477 443 310Z', u('mane'), 4, hairInk):
      hair==='bun'?E(380, 81, 82, 77, u('mane'), edge(4, hairInk))+S('M364 21Q416 8 444 63', glint, 4):'';
    const base=short?'M102 297C34 114 169 13 298 18C462 16 557 148 491 297Q298 397 102 297Z':
      'M86 228C86 83 188 18 300 18C421 18 511 88 514 227L510 311Q516 425 300 431Q85 425 87 311Z';
    let locks='';
    if (long||hair==='bob') {
      const depth=long?527:411;
      locks=pair(s => G('translate(0 210) skewX('+f(s*p.hair)+') translate(0 -210)',
        cut((wave?'M106 193Q40 234 83 301C130 362 24 362 73 446Q101 481 55 492Q123 554 244 526L246 209Z':
          'M101 184Q81 205 82 278Q85 '+(depth-63)+' 51 '+(depth-31)+'Q111 '+(depth+22)+' 252 '+depth+'L241 203Z'), u('locks'), 4, hairInk)+
    S('M110 247Q121 '+(depth-81)+' 88 '+(depth-41)+'M128 315Q142 '+(depth-66)+' 118 '+(depth-24), glint, 2.4)+
    P('M146 307Q196 '+(depth-64)+' 150 '+(depth-10)+'Q172 '+(depth-72)+' 146 307', glint)));
    }
    return tail+cut(base, u('mane'), 4, hairInk)+locks;
  }
  function clothes() {
    const base=cut('M144 544Q155 463 208 441L253 414H347L392 441Q445 463 456 544C383 602 217 602 144 544Z', u('fabric'), 4, deep(coat))+
  cut('M253 389H347L343 447L300 461L257 447Z', u('neck'), 2, shade)+
  pair(() => S('M172 490Q195 508 197 565', deep(coat), 3));
    if (outfit==='hoodie') {
      return base+pair(() => cut('M243 420C169 394 167 464 203 471Q250 475 300 505L300 455Q252 447 243 420Z', collar, 4, deep(coat))+
  S('M207 446L291 486', lit(collar), 3)+S('M263 478L261 545', '#fff2db', 5)+C(263, 478, 4, trim));
    }
    if (outfit==='traditional') {
      return base+P('M224 426L247 414L369 531L341 550Z', collar)+P('M356 416L382 430L234 576L204 567Z', collar)+
  S('M370 430L227 567', trim, 3)+ref('pinFlower', T(383, 491, 0, .72));
    }
    if (outfit==='knit') {
      return base+S('M225 431Q300 541 375 431', collar, 23)+S('M215 438Q300 566 385 438', lit(coat), 3)+
  many(5, i => S('M'+(247+i*26)+' 525l13 12l13 -12', lit(coat), 3));
    }
    const suit=outfit==='suit';
    const center=suit?P('M237 435L254 415Q271 453 300 451Q339 450 346 415L363 435L316 583H284Z', collar):'';
    return base+center+S('M300 455V582', deep(collar), 1.7)+C(308, 511, 4, u('metal'))+C(308, 549, 4, u('metal'))+
   pair(() => (suit?cut('M250 418L205 454L194 483L220 489L207 503L275 582H290L260 461Z', u('lapel'), 3, deep(coat))+
     S('M242 437L207 477L233 485L218 504L273 566', lit(coat), 2):'')+
    cut('M254 408Q253 440 300 451C284 478 258 486 249 465Q231 427 254 408Z', mix(collar, '#ffffff', .34), 2.3, deep(collar)))+
    (pin==='plum'?ref('pinFlower', T(381, 467, 20, .47)):'');
  }
  function avatar(p) {
    const tr='translate(300 '+f(393+2.4*p.nod)+') rotate('+f(1.14*p.tilt)+') translate(-300 -393)';
    return G(tr, hairBack(p))+G('translate(0 '+f(2.8*p.breath)+')', clothes())+
    G(tr, cheeks(p)+fringe()+hairpin());
  }
  function preview() {
    const pose={nod: 0, tilt: 0, breath: 0, look: 0, smile: .74, blink: 0, hair: 0};
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 600" width="1800" height="1800"><defs>'+characterDefs+'</defs>'+avatar(pose)+'</svg>';
  }
  function portrait(p) {
    return G('translate(640 '+f(92+p.lift)+') scale(.975) translate(-300 0)', avatar(p));
  }
  const defs=shapes()+characterDefs;
  const sky=R(320, 40, 640, 620, u('sky'))+
 C(746, 206, 87, '#ffefc1')+ring(746, 206, 96, '#fff1c2', 1.3)+
 P('M310 360Q338 296 380 309Q437 248 487 293Q550 257 610 316L799 380Q848 302 908 297L971 267V660H310Z', '#ef996b')+
 P('M312 390Q362 312 430 345Q481 303 563 355L723 410Q831 302 878 357Q926 323 955 321L945 640H333Z', '#da674d')+
 P('M316 413Q353 362 406 395Q442 348 512 399L753 417Q816 373 860 398Q903 351 961 387L934 631H333Z', '#c34136')+
 P('M308 433Q367 404 444 450Q497 422 573 477L773 506Q846 391 950 413L943 678H311Z', '#a52230')+
 R(314, 436, 647, 178, u('waves'), alpha(.39));
  const bezel=ring(640, 350, 300, '#710d21', 33)+ring(640, 350, 299, '#c52b27', 26)+ring(640, 350, 314, u('gold'), 4)+
 ring(640, 350, 289, '#ffc982', 5)+ring(640, 350, 283, '#8f1323', 2)+ring(640, 350, 311, '#751220', 1.4)+
 many(72, i => G('translate(640 350) rotate('+i*5+') translate(0 -300)',
   P('M-13 0L0 -9L13 0L0 9Z M-7.5 0L0 5.6L7.5 0L0 -5.6Z', trim, 'fill-rule="evenodd"')+(i%2?C(0, 0, 2.4, '#ffc471'):P('M0 -3.7L3.6 0L0 3.7L-3.6 0Z', paper))));
  const hills=P('M0 423Q100 368 183 449Q284 386 395 521L425 750H0ZM866 495Q940 416 1022 437Q1110 391 1190 442Q1258 417 1280 433V720H863Z', '#d26444')+
 P('M0 464Q141 385 222 522Q343 476 447 554L482 735H0ZM854 554Q951 453 1053 513Q1147 417 1280 480V740H854Z', '#bb3433')+
 P('M0 501Q113 459 180 550Q250 552 335 582L389 723H0ZM891 661Q996 506 1118 563Q1161 509 1280 506V720H875Z', u('plum'));
  function branch(t, x, y, ang, sc, flip, delay) {
    let out=P('M-28 42C-19 -43 1 -68 6 -108L3 -171L22 -223L37 -291L68 -363L48 -285L32 -214L16 -172L26 -111Q42 -77 69 -65Q31 -76 21 -92L20 -62L28 18Z', u('leaf'))+
 P('M9 -136L73 -191L131 -202L179 -239L230 -256L180 -231L134 -195L76 -181L9 -117Z M22 -210L-29 -257L-36 -312L-21 -264L29 -219Z M71 -186L80 -228L109 -271L89 -225L83 -184Z M18 -90L85 -114L107 -152L94 -109L19 -75Z', wine)+
 S('M-12 4Q17 -67 11 -109L8 -167L26 -218L40 -287M18 -137L76 -186L133 -198L179 -235M25 -87L88 -111L105 -146', trim, 1.75);
    const leaf=[[42, -284, -29], [41, -270, 176], [58, -343, 162], [46, -300, 20], [94, -243, 2], [79, -220, -124], [122, -198, -48], [139, -202, 17], [172, -228, -87], [183, -234, 14], [205, -249, -38], [7, -145, 204], [27, -212, -76], [16, -94, -141], [67, -103, -54], [90, -119, 27], [-30, -274, -147]];
    out+=leaf.map(([a, b, q], i) => ref('sprig', T(a, b, q+.5*Math.sin(t*1.3+i), .62+.4*sm((t-delay-i*.095)/1)))).join('');
    const blooms=[[13, -119, 1.12], [-8, -241, .72], [40, -290, .88], [70, -355, .61], [80, -186, .72], [106, -268, .74], [147, -210, .92], [219, -253, .5], [102, -137, .57], [13, -194, .46]];
    out+=blooms.map(([a, b, k], i) => {
      const z=clamp((t-delay-.32*i)/1.37);
      const o=sm(z);
      return G(T(a, b, 19*i+z*33, k*(.16+.84*o+.14*Math.sin(pi*z))), ref('flower'+[0, 2, 0, 0, 2, 0, 0, 0, 1, 1][i]), alpha(.57+.43*o));
    }).join('');
    return G(T(x, y, ang, sc)+' scale('+flip+' 1)', out);
  }
  function foot(t, p) {
    let out=P('M-20 559Q95 481 194 572Q278 563 359 603Q466 616 522 675L752 678Q872 598 985 597Q1125 497 1304 559V748H-20Z', u('sleeve'))+
 S('M-20 559Q95 481 194 572Q278 563 359 603Q466 616 522 675L752 678Q872 598 985 597Q1125 497 1304 559', trim, 3);
    for (let side of [1, -1]) {
      let flowers='';
      for (let i=0; i<4; i++) {
        const x=[68, 168, 305, 415][i];
        const y=[610, 570, 645, 615][i]+(side>0?0:14*Math.sin(i*5+4));
        const z=clamp((t-1.36-i*.67-(side<0?.54:0))/1.47);
        const r=[.94, 1.63, 1.18, .86][i]*(.62+.38*sm(z)+.064*Math.sin(pi*z));
        flowers+=G(T(x, y, 22*i+z*12+p.sway, r), many(9, j => ref('sprig', T(0, 0, 40*j, 1.69)))+ref(i===2?'flower2':'peony', T(0, 0, 15, i===2?1.37:1)));
      }
      out+=G('translate('+(side===1?0:1280)+' 0) scale('+side+' 1)', flowers);
    }
    const bottom='M-5 635Q80 586 174 644Q269 622 378 662Q507 716 643 680Q830 718 943 661Q1040 621 1162 640Q1217 611 1290 637V734H-5Z';
    out+=P(bottom, u('plum'))+P(bottom, u('waves'), alpha(.45))+S(bottom, '#f4af69', 3);
    return out;
  }
  function fly(t) {
    let a=sm((t-3.46)/2.9);
    let b=sm((t-7.82)/2.62);
    let q=1-sm((t-5.8)/.64)+sm((t-7.8)/.62);
    let x=1344-358*a+381*b+15*Math.sin(t*3.3)*q;
    let y=347-87*a-159*b-47*Math.sin(3*pi*a)+43*Math.sin(2*pi*b)+4*Math.sin(2*t);
    let speed=6.1*t-2.5*sm((t-6.5)/1.09);
    let spread=.22+.78*Math.pow(.5+.5*Math.cos(2*pi*speed), .57);
    let wing=P('M-1 1C-12 -36 -55 -41 -42 -14Q-38 -5 -27 1Q-42 15 -30 21Q-21 28 -14 23Q-4 14 -1 1Z', u('gold'), 'stroke="#741623" stroke-width="2.6"')+
 P('M-6 -2C-12 -18 -38 -30 -36 -20Q-27 -9 -6 -2M-6 4Q-30 4 -27 16Q-16 19 -6 4', '#bb2230')+
 S('M-5 -2L-15 -17M-6 0L-30 -4M-6 2L-14 18', '#612139', 1.55)+C(-31, -15, 2.4, paper);
    return G(T(x, y, -29+61*b+Math.sin(t*2)*7, .96),
      G('scale('+f(spread)+' 1)', wing)+G('scale('+f(-spread)+' 1)', wing)+
 E(0, 2, 3, 14, '#4d1731')+C(0, -10, 3.8, dark)+S('M0 -11Q2 -21 10 -22M0 -11Q-3 -20 -9 -21', dark, 1.5), 'filter="url(#small)"');
  }
  const gateSide=R(-40, -40, 701, 800, u('gate'))+R(2, 2, 647, 716, u('lattice'), alpha(.76))+
 R(47, 32, 562, 656, 'none', 'stroke="#78101d" stroke-width="19"')+R(55, 41, 546, 638, 'none', 'stroke="#ffba67" stroke-width="2.2"')+
 R(622, 0, 40, 720, u('plum'))+R(628, 0, 3, 720, trim)+R(642, 0, 3, 720, trim)+R(655, 0, 3, 720, '#ffcc80')+
 many(2, i => G(i?'translate(0 720) scale(1 -1)':'',
   S('M87 173V82H194M169 92H101V154M87 132H136V82M95 121H124V102H111V114', trim, 3)+
 ref('flower1', T(160, 156, 23, 1.03))+
 ref('sprig', T(172, 154, -23, 1.27))+ref('sprig', T(157, 175, 78, 1.04))))+
 C(658, 360, 217, '#730d1e')+ring(658, 360, 214, u('gold'), 5)+C(658, 360, 186, u('gate'))+ring(658, 360, 179, trim, 2)+
 many(40, i => ref('flame', 'translate(658 360) rotate('+9*i+') translate(0 -182) scale(.93)'))+
 many(12, i => G('translate(658 360) rotate('+i*30+') translate(0 -138)', ref('flower1', T(0, 0, i*9, .6))))+
 C(658, 360, 107, '#920f23')+ring(658, 360, 102, trim, 3)+ref('peony', T(658, 360, 15, 1.42));
  function render(t, p) {
    let html=R(0, 0, 1280, 720, u('wall'));
    let world=hills;
    world+=G(T(-34+3*t, 144, 0, 1.16), ref('cloud'), alpha(.75))+G(T(903+2*t, 81, 0, .95), ref('cloud'), alpha(.87))+
 G(T(180-1.5*t, 368, 0, .63), ref('cloud'), alpha(.9))+G(T(1112-3*t, 366, 0, .91), ref('cloud'), alpha(.86));
    world+=C(640, 351, 313, '#a21d2a', 'filter="url(#shade)"');
    let inside=sky+ref('cloud', T(342+1.6*t, 257, 0, .64))+ref('cloud', T(737+2.6*t, 204, 0, .8));
    inside+=G('', portrait(p), 'filter="url(#shade)"');
    world+=G('', inside, 'clip-path="url(#moon)"')+bezel;
    if (scene==='jade') {
      world+=bamboo(t, 1)+bamboo(t, -1);
    } else if (scene==='night') {
      world+=lanterns(t);
    } else {
      world+=G('', branch(t, 61, 564, 8+p.sway, 1.19, 1, 1.59)+branch(t, 1220, 594, -11+p.sway*.8, 1.08, -1, 2.5), 'filter="url(#small)"');
      world+=G('', branch(t, 137, -65, 155+p.sway, .78, -1, 1.17)+branch(t, 1186, -26, 202+p.sway, .64, 1, 1.97), 'filter="url(#small)"');
    }
    world+=G('', foot(t, p), 'filter="url(#small)"');
    world+=many(26, i => {
      const a=noise(2*i+17);
      const v=noise(i+14);
      const z=(t*(.064+.07*v)+noise(22*i+2))%1;
      const ox=22+292*a+Math.sin(7*z+i)*41;
      const x=i%2?ox:1280-ox;
      const y=z*800-40;
      return G(T(x, y, 350*z+48*Math.sin(i+t*1.6), .29+.4*v)+' scale('+f(.35+.65*Math.abs(Math.cos(z*13+i)))+' 1)', ref('drop'), alpha(.77));
    });
    world+=many(48, i => C((i%2?1:-1)*(302+noise(i*5)*316)+640, 690-((noise(52*i)*686+t*(7+noise(i+12)*9))%682), 1+1.8*noise(i*19), '#fff3ae', alpha(.5+.47*Math.sin(i+t*2))));
    if (motion==='butterfly') {
      world+=fly(t);
    }
    html+=G('translate(640 352) scale('+f(p.push)+') translate(-640 -352)', world);
    if (p.gates<.9999) {
      let shutter=G('', gateSide, 'clip-path="url(#half)"');
      html+=G('', G('translate('+f(-18-683*p.gates)+' 0)', shutter)+G('translate('+f(1298+683*p.gates)+' 0) scale(-1 1)', shutter), 'filter="url(#shade)"');
    }
    html+=R(0, 0, 1280, 720, u('papergrain'), alpha(.53))+
 R(16, 16, 1248, 688, 'none', 'stroke="#ffd584" stroke-width="1.8" opacity=".85"')+R(22, 22, 1236, 676, 'none', 'stroke="#fff0b5" opacity=".65"')+
 many(4, i => G('translate('+(i%2?1280:0)+' '+(i>1?720:0)+') scale('+(i%2?-1:1)+' '+(i>1?-1:1)+')', S('M18 97V48H49V17H98M29 82V29H82M29 59H59V29', trim, 2.7)+C(39, 39, 4, trim)))+
 R(0, 0, 1280, 720, '#ffdb82', alpha(.035*p.glow));
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720"><defs>'+defs+'</defs>'+html+'</svg>';
  }
  function bamboo(t, side) {
    return G('translate('+(side===1?0:1280)+' 0) scale('+side+' 1)',
      many(3, j => G(T(5+49*j, 607, 10+7*j+Math.sin(t*.85+j)*1.6, 1-j*.14),
        many(6, i => G(T(0, -i*119), P('M-11 0Q-6 -59 -9 -115L8 -115Q5 -60 12 0Z', '#165854')+
      S('M-12 -4H12', '#e4c36c', 3)+
      (i%2===j%2?G(T(2, -100, -50+i*9), many(6, k => G('rotate('+(k*27-60)+')', P('M0 0Q54 14 127 -5Q87 -25 0 0', k%2?'#176d5b':'#204344')))):''))))));
  }
  function lanterns(t) {
    return [155, 1106, 1210, 45].map((x, i) => G(T(x, -2, Math.sin(t+1.4*i)*4, i<2?1:.65),
      S('M0 0V112M0 222V290', trim, 3)+E(0, 170, 54, 69, u('red'), edge(3, trim))+
  E(0, 170, 31, 69, 'none', edge(2.6, trim))+S('M0 105V235', trim, 2)+
  R(-23, 98, 46, 10, trim)+R(-22, 233, 44, 9, trim)+C(0, 267, 7, trim)+
  P('M-4 271L-11 325H11L4 271Z', '#ce3b32')+ref('pinFlower', T(0, 172, 0, .82)))).join('');
  }
  return {TRACKS, render, preview};
}
