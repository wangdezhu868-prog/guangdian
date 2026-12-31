// Geometry is drafted in millimetres and baked to metres. X right, Z down,
// Y up. The origin for every asset is centred on its ground contact plane.
import * as T from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

const pi = Math.PI, tau = pi * 2;
const discPaint = new Map(), shells = [], wheelShapes = new Map();
const coat = (color, metalness = .28, roughness = .4, extra = {}) =>
  new T.MeshStandardMaterial({ color, roughness, metalness, ...extra });

function canvasMap(size, draw) {
  const surface = document.createElement('canvas');
  surface.width = surface.height = size;
  const ctx = surface.getContext('2d');
  draw(ctx, size);
  const t = new T.CanvasTexture(surface);
  t.anisotropy = 4;
  t.colorSpace = T.SRGBColorSpace;
  return t;
}

function bakedMesh(g, material, parent, label) {
  const mesh = new T.Mesh(g, material);
  mesh.name = label;
  mesh.castShadow = mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

// Bake static details together without flattening the moving parts. Keeping
// a batch per finish also lets the clearcoat and black rubber respond differently.
function workshop() {
  const batches = new Map();
  function put(m, g, x, y, z, rx = 0, ry = 0, rz = 0) {
    if (g.index) g = g.toNonIndexed();
    g.applyMatrix4(new T.Matrix4().makeRotationFromEuler(new T.Euler(rx, ry, rz, 'YXZ')));
    g.translate(x, y, z);
    if (!batches.has(m)) batches.set(m, []);
    batches.get(m).push(g);
    return g;
  }
  function box(m, w, h, d, x, y, z, r = 0, ry = 0, rx = 0, rz = 0) {
    const geo = r ? new RoundedBoxGeometry(w, h, d, 1, r) : new T.BoxGeometry(w, h, d);
    return put(m, geo, x, y, z, rx, ry, rz);
  }
  function cyl(m, r, h, x, y, z, n = 24, rx = 0, rz = 0) {
    return put(m, new T.CylinderGeometry(r, r, h, n), x, y, z, rx, 0, rz);
  }
  function panel(m, pts, bottom, height, bevel) {
    const shape = new T.Shape(pts.map(([x,z]) => new T.Vector2(x,-z)));
    const geo = new T.ExtrudeGeometry(shape, {
      depth: height - 2*bevel, bevelSegments: 2, bevelSize: bevel,
      bevelThickness: bevel, bevelEnabled: bevel > 0
    });
    return put(m, geo, 0, bottom + bevel, 0, -pi / 2);
  }
  function finish() {
    return Array.from(batches, ([m, list]) => {
      const g = mergeGeometries(list, false);
      g.scale(.001,.001,.001);
      return [g,m];
    });
  }
  return { put, box, cyl, panel, finish };
}

const graphite = coat(0x222b36, .55, .38);
const bezel = coat(0x10141c, .38, .46);
const alloy = coat(0x8b9aaa, .76, .27);
const rubber = coat(0x12161b, .08, .79);
const glass = coat(0x061021, .46, .13, { emissive: 0x07172f });
const electric = new T.MeshBasicMaterial({color: 0xb5f8ff, toneMapped: false});

// The eight diagonal rollers run in opposing pairs on the two diagonals.
function mecanum(hand) {
  if (wheelShapes.has(hand)) return wheelShapes.get(hand);
  const {put, cyl, finish} = workshop();
  cyl(graphite, 31, 30, 0, 0, 0, 24, 0, pi/2);
  for (const s of [-1,1]) {
    cyl(alloy, 24, 2, s*15, 0, 0, 16, 0, pi/2);
    cyl(bezel, 19, 2, s*16, 0, 0, 16, 0, pi/2);
    cyl(alloy, 8, 4, s*17, 0, 0, 6, 0, pi/2);
  }
  for (let i = 0; i < 8; i++) {
    const a = i * pi / 4;
    const roll = new T.CapsuleGeometry(6.5, 25, 2, 8);
    roll.rotateZ(hand*pi/4).rotateX(a+pi/2);
    put(rubber, roll, 0, 35.5*Math.cos(a), 35.5*Math.sin(a));
  }
  // One vertex-coloured draw per driven wheel.
  const parts = finish().map(([g,m]) => {
    const n = g.attributes.position.count, colors = new Float32Array(3*n);
    for (let i=0; i<n; i++) m.color.toArray(colors, i*3);
    g.setAttribute('color', new T.BufferAttribute(colors,3));
    return g;
  });
  const shape = mergeGeometries(parts);
  wheelShapes.set(hand, shape);
  return shape;
}
const wheelPaint = coat(0xffffff, .27, .55, { vertexColors: true });

// Unlit graphics carry the race number, even under a strong specular highlight.
function livery(team) {
  const t = canvasMap(768, (c, size) => {
    c.scale(size/180, size/230);
    c.translate(90,115);
    const ink = team ? '#081e39' : '#fff9ed';
    const trim = team ? '#00b7ec' : '#ffb32b';
    function stripe(x,z,w,h,color) {
      c.fillStyle = color;
      c.fillRect(x,z,w,h);
    }
    c.save();
    c.transform(1,0,-.32,1,0,0);
    for (const s of [-1,1]) {
      c.save();
      c.scale(s,s);
      stripe(69,-112,14,224,ink);
      stripe(86,-112,5,224,trim);
      stripe(64,-112,2,224,ink);
      c.restore();
    }
    c.restore();
    c.save();
    c.transform(1,0,-.13,1,0,0);
    c.font = '108px Impact, "Arial Black", sans-serif';
    c.textAlign = 'center';
    c.textBaseline = 'middle';
    c.fillStyle = ink;
    c.fillText(team ? '02' : '01',0,6,100);
    c.restore();
    c.fillStyle = team ? ink : '#270e17';
    c.fillRect(-40,56,80,13);
    c.fillStyle = '#ffffff';
    c.font = 'bold 8.8px Bahnschrift, Arial, sans-serif';
    c.textAlign = 'center';
    c.fillText('O M N I    /    4 W D',0,65,72);
    for(let i=0; i<3; i++) {
      c.fillStyle = i === 0 ? trim : ink;
      c.beginPath();
      c.moveTo(-19,79+i*7);
      c.lineTo(0,84+i*7);
      c.lineTo(19,79+i*7);
      c.lineTo(19,83+i*7);
      c.lineTo(0,88+i*7);
      c.lineTo(-19,83+i*7);
      c.fill();
    }
  });
  return new T.MeshBasicMaterial({map: t, alphaTest: .45, toneMapped: false});
}

function chassis(team) {
  const {put, box, cyl, panel, finish} = workshop();
  const paint = coat(team ? 0xf4f9ff : 0xe71c26, .24, .28,
    {emissive: team ? 0x1b232b : 0x390004});
  const trim = coat(team ? 0x0481cf : 0xa60717, .37, .29,
    {emissive: team ? 0x000e24 : 0x190004});
  const tail = new T.MeshBasicMaterial({color: team ? 0x00cfff : 0xff4229, toneMapped: false});
  box(bezel, 168, 66, 261, 0, 45, 0, 8);
  box(graphite, 256, 56, 88, 0, 52, 0, 5);
  box(alloy, 165, 9, 260, 0, 75, 0, 4);
  for (let k=0; k<4; k++) {
    // One continuous 300 mm strike face per direction. The removable top
    // section is sprung and lined; the lower edge sits 1 mm above the floor.
    const a = k*pi/2, s = Math.sin(a), c = Math.cos(a);
    function edge(m,w,h,d,t,y,p,r=0) {
      box(m,w,h,d,c*t+s*p,y,c*p-s*t,r,a);
    }
    edge(rubber, 292, 19, 9, 0, 10.5, 145.5, 1.5);
    edge(alloy, 285, 7, 10, 0, 22, 144, 1);
    edge(graphite, 285, 30, 13, 0, 37, 141.5, 3);
    edge(paint, 260, 20, 6, 0, 38, 146.5, 2);
    edge(trim, 157, 18, 12, 0, 49, 140, 2);
    edge(bezel, 128, 16, 6, 0, 46, 146, 2);
    edge(k===0 ? electric : tail, 111, 5, 3, 0, 46, 148.3, 1);
    edge(k===0 ? electric : tail, 96, 2, 4, 0, 58, 140, .6);
    for (const t of [-1,1]) {
      edge(graphite, 24, 26, 29, 45*t, 37, 124, 2);
      edge(alloy, 10, 23, 31, 45*t, 40, 124, 2);
      edge(bezel, 50, 11, 13, 105*t, 51, 140, 2);
      edge(electric, 36, 4, 6, 105*t, 55, 144.5, 1);
      for (const p of [87,122]) {
        cyl(alloy, 2.6, 2, c*p*t+s*138,57,c*138-s*p*t,6);
      }
    }
  }
  const roof = [[-65,-111],[65,-111],[86,-82],[86,69],[61,109],[-61,109],[-86,69],[-86,-82]];
  panel(bezel, roof, 75, 21, 8);
  panel(paint, roof, 91, 19, 6);
  const decal = new T.ShapeGeometry(new T.Shape(roof.map(([x,z]) => new T.Vector2(x,-z))));
  const pos = decal.attributes.position;
  for (let i=0; i<pos.count; i++) {
    decal.attributes.uv.setXY(i, pos.getX(i)/180+.5, pos.getY(i)/230+.5);
  }
  put(livery(team), decal, 0, 110.08, 0, -pi/2);
  for (const s of [-1,1]) {
    // Armoured pods bridge the wheel bays. Angle-cut shoulder vents.
    const pts = [[94,-82],[114,-69],[127,-43],[127,43],[94,81]].map(([x,z]) => [s*x,z]);
    panel(trim, pts, 64, 28, 4);
    panel(paint, pts, 90, 10, 3);
    for(let i=0; i<6; i++) {
      box(bezel, 23, 2, 6, 111*s,100,-34+i*13, .9, s*.41);
      box(graphite, 21, 2, 1.8, 111*s,101,-32+i*13, .5, s*.41);
    }
    for (const z of [-1,1]) {
      box(trim, 37, 12, 41, s*109,87,z*100,4);
      box(paint, 38, 12, 32, s*109,91,z*107,4);
      box(bezel, 30, 9, 13, s*109,91,z*121,2);
      box(z>0 ? electric : tail, 24, 5, 7, s*109,93,z*125,1);
      box(graphite, 14, 46, 8, s*78,63,z*124,2);
      cyl(bezel, 4, 2, 60*s,110,z*87,12);
      cyl(alloy, 2.6, 2.6, 60*s,110,z*87,6);
      cyl(alloy, 3, 2, 109*s,97,z*108,6);
    }
  }
  // Tracking head, camera, lens retaining rings and stop switch.
  box(graphite, 94, 13, 35, 0, 112,-82,5);
  cyl(bezel, 24, 8, 0,118,-82);
  cyl(alloy, 21, 3, 0,123,-82);
  cyl(glass, 20, 12, 0,130,-82);
  cyl(tail, 20, 2.2, 0,136,-82);
  cyl(graphite, 20, 5, 0,139,-82);
  cyl(bezel, 15, 1, 0,142,-82);
  box(graphite, 70, 20, 21, 0, 90, 117,3);
  cyl(alloy, 11, 7, 0,90,128,24,pi/2);
  cyl(bezel, 9, 5, 0,90,131,24,pi/2);
  cyl(glass, 7, 2, 0,90,134,24,pi/2);
  cyl(electric, 1.7, 1.2, 2,92,135.1,12,pi/2);
  cyl(alloy, 10, 4, -35,119,-82);
  cyl(coat(0xff2c12,.15,.3), 8, 7, -35,124,-82,16);
  for (let i=0; i<3; i++) box(electric, 11,1,2,35,119,-88+i*5);
  return finish();
}

export function createRobot(team) {
  const body = new T.Group();
  body.name = team ? 'Omni 02' : 'Omni 01';
  const shell = shells[team] ??= chassis(team);
  for (const [g,m] of shell) bakedMesh(g,m,body,'Chassis');
  const wheels = [];
  for (const x of [-1,1]) for (const z of [-1,1]) {
    const wheel = bakedMesh(mecanum(x*z), wheelPaint, body, 'Mecanum');
    wheel.position.set(.109*x,.042,.086*z);
    wheels.push([wheel,x*z]);
  }
  const head = new T.Group();
  head.position.set(0,.143,-.082);
  body.add(head);
  const led = bakedMesh(new T.BoxGeometry(.013,.001,.003),electric,head,'Scan');
  led.position.x=.008;
  body.userData.animate = function(dt, vx, vz, time) {
    for (const [wheel,hand] of wheels) wheel.rotation.x += (vz + vx*hand)*dt/.042;
    head.rotation.y = -time*5;
    led.scale.x = .75+.25*Math.cos(7*time);
  };
  return body;
}

// Continuous spun profile: dark edge, bevel, raised rim and recessed face.
// The top UVs are planar. The cylindrical sides sample the black outer border.
const discGeo = new T.LatheGeometry([
  [0,0],[31.9,0],[33.2,.8],[33.5,1.8],[33.5,4.4],[32.95,5.1],[33.5,5.9],
  [33.5,12.8],[33.15,14.7],[32.1,16.2],[30.5,17],[28.8,17],[27.5,16.4],[0,16.4]
].map(([r,h])=>new T.Vector2(.001*r,.001*h)), 48);
const dp = discGeo.attributes.position;
for (let i=0; i<dp.count; i++) {
  discGeo.attributes.uv.setXY(i, .5+dp.getX(i)/.067,.5-dp.getZ(i)/.067);
}

function pieceMaterial(team, glyph) {
  const face = canvasMap(256, (c,n) => {
    c.fillStyle = '#090b11';
    c.fillRect(0,0,n,n);
    c.translate(128,128);
    c.fillStyle = c.strokeStyle = team ? '#fffffa' : '#ff392d';
    c.lineWidth = 10;
    c.beginPath(); c.arc(0,0,111,0,tau); c.stroke();
    c.font = 'bold 172px KaiTi, STKaiti, "Microsoft YaHei", sans-serif';
    const metrics = c.measureText(glyph);
    const dx = (metrics.actualBoundingBoxLeft - metrics.actualBoundingBoxRight)/2;
    const dy = (metrics.actualBoundingBoxAscent - metrics.actualBoundingBoxDescent)/2;
    c.lineWidth = 6;
    c.lineJoin = 'round';
    c.fillText(glyph,dx,dy);
    c.strokeText(glyph,dx,dy);
  });
  return coat(0xffffff,.12,.38, {map:face,emissive:0xffffff,emissiveMap:face,emissiveIntensity:.55});
}

export function createDisc(team, glyph) {
  const key = team + ':' + glyph;
  if (!discPaint.has(key)) discPaint.set(key, pieceMaterial(team,glyph));
  const disc = new T.Group();
  disc.name = key;
  bakedMesh(discGeo,discPaint.get(key),disc,'Chess');
  return disc;
}
