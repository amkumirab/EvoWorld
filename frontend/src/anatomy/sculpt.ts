import {
  BufferGeometry, Color, DoubleSide, Float32BufferAttribute, Group, Material, Mesh,
  MeshStandardMaterial, Object3D, SphereGeometry, Vector3, CatmullRomCurve3,
} from "three";
import type { Form, Motion } from "./form";

type Point = [number, number, number];
const tau = 2 * Math.PI;
const v = (p: Point) => new Vector3(...p);

export function release(root: Object3D) {
  const buffers = new Set<BufferGeometry>();
  const materials = new Set<Material>();
  root.traverse(obj => {
    if (obj instanceof Mesh) {
      buffers.add(obj.geometry);
      for (const mat of [obj.material].flat()) materials.add(mat);
    }
  });
  buffers.forEach(g => g.dispose());
  materials.forEach(m => m.dispose());
}

/** Ring loft with welded seams. Positions are local to the anatomical joint. */
function loft(length: number, slices: number, at: (t: number, a: number) => Point,
              shade?: (t: number, a: number) => Color) {
  const pos: number[] = [], colors: number[] = [], idx: number[] = [];
  for (let i = 0; i <= length; ++i) {
    for (let j = 0; j < slices; ++j) {
      const t = i / length, angle = tau * j / slices;
      pos.push(...at(t, angle));
      if (shade) colors.push(...shade(t, angle).toArray());
      if (i === length) continue;
      const a = i * slices + j, b = i * slices + (j + 1) % slices;
      idx.push(a, b, a + slices, b, b + slices, a + slices);
    }
  }
  const geo = new BufferGeometry();
  geo.setIndex(idx);
  geo.setAttribute("position", new Float32BufferAttribute(pos, 3));
  if (shade) geo.setAttribute("color", new Float32BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  return geo;
}

export function anatomyKit(root: Group, detail: number) {
  const sphere = new SphereGeometry(1, detail * 4, detail * 3);
  const surface = (color: Color | number, roughness = .5, metalness = .08) =>
    new MeshStandardMaterial({ color, roughness, metalness, side: DoubleSide });
  function mesh(parent: Object3D, geo: BufferGeometry, mat: Material, p: Point = [0, 0, 0]) {
    const obj = new Mesh(geo, mat);
    obj.position.set(...p);
    obj.castShadow = true;
    obj.receiveShadow = true;
    parent.add(obj);
    return obj;
  }
  function oval(parent: Object3D, mat: Material, p: Point, size: Point) {
    const m = mesh(parent, sphere, mat, p);
    m.scale.set(...size);
    return m;
  }
  function joint(parent: Object3D, p: Point) {
    const node = new Group();
    node.position.set(...p);
    parent.add(node);
    return node;
  }
  function taper(parent: Object3D, mat: Material, path: Point[], width: number, tip = .005, flat = 1) {
    const curve = new CatmullRomCurve3(path.map(v));
    const segments = Math.max(6, (path.length - 1) * detail);
    const frame = curve.computeFrenetFrames(segments, false);
    const centers = curve.getSpacedPoints(segments);
    return mesh(parent, loft(segments, detail * 2, (t, a) => {
      const i = Math.round(t * segments), w = width * Math.pow(1 - t, .74) + tip * t;
      return centers[i].clone().addScaledVector(frame.normals[i], w * Math.cos(a))
        .addScaledVector(frame.binormals[i], w * flat * Math.sin(a)).toArray();
    }), mat);
  }
  return { root, mesh, oval, taper, joint, surface };
}

export function sculpt(f: Form, lightweight = false) {
  const root = new Group();
  const detail = lightweight ? 3 : 6;
  const { joint, mesh, surface, oval, taper } = anatomyKit(root, detail);
  const chest = joint(root, [0, 0, 0]);
  const dart = f.shape === "predator_dart", forager = f.shape === "hex_forager";
  const length = .78 * f.elongation + (dart ? .23 : .12);
  const girth = .45 + .009 * f.radius + f.mantle * .12 - (dart ? .11 : 0);
  const phase = ((f.seed % 503) / 503 + f.hue / 360) * tau;
  const bands = 4 + Math.round(f.crest * 5);
  const color = (offset: number, sat: number, lum: number) =>
    new Color().setHSL((f.hue + offset + 360) % 360 / 360, sat, lum, "srgb");
  const skin = color(0, .48, .4), dorsal = color(-23, .46, .22);
  const belly = new Color(0xe4cba3).lerp(skin, .28);
  const bone = surface(0xffdfaf, .45);
  const cuticle = surface(dorsal, .31, .22);
  const jointSkin = surface(skin, .49);
  const plate = surface(color(-12, .48, .29 + f.shell * .11), .33, .3);
  const gold = surface(color(46, .78, .68), .3, .12);
  gold.emissive.copy(gold.color).multiplyScalar(.22);
  const membrane = surface(color(24, .59, .54), .35);
  membrane.transparent = true;
  membrane.opacity = .78;
  membrane.depthWrite = false;
  const pupil = surface(0x070c12, .12, .22);
  const bodyMat = surface(0xffffff, .52 - .18 * f.shell);
  bodyMat.vertexColors = true;
  function width(t: number) {
    const arc = Math.max(0, Math.sin(Math.PI * t));
    const ridge = 1 - .04 * Math.cos(t * tau * bands);
    return girth * Math.pow(arc, dart ? .69 : .48) * (.79 + .38 * t) * ridge;
  }
  mesh(chest, loft(detail * 10, detail * 7, (t, a) => {
    const w = width(t);
    const ribs = forager ? 1 + .042 * Math.cos(6 * a) : 1;
    return [(t * 2 - 1) * length, .81 * w * Math.cos(a) * ribs, w * Math.sin(a) * ribs];
  }, (t, a) => {
    const up = Math.cos(a);
    const stripe = Math.pow(.5 + .5 * Math.cos(tau * t * bands + Math.cos(a * 3) * .82 + phase), 3);
    return (up < 0 ? skin.clone().lerp(belly, -up) : skin.clone().lerp(dorsal, up))
      .multiplyScalar(.73 + stripe * .42 + .08 * Math.cos(a * 17 + 20 * t));
  }), bodyMat);

  const n = Math.round(3 + 5 * f.shell + 3 * f.armor);
  for (let i = 0; i < n; i++) {
    const t = .16 + .6 * i / Math.max(n - 1, 1), w = width(t);
    const x = (2 * t - 1) * length;
    const scute = oval(chest, plate, [x, .71 * w, 0],
      [1.01 * length / n, w * (.12 + .25 * f.shell), w * (.4 + .44 * f.shell)]);
    scute.rotation.z = .16 - .44 * (t - .5);
    if (f.shell > .35 || dart) {
      taper(chest, bone, [[x, .82*w, 0], [x-.09,w*(1+.16*f.shell),0],
        [x-.23,w*(1+.56*f.shell),0]], .042 + .045 * f.shell);
    }
  }
  const head = joint(chest, [length * .7, .025, 0]);
  const face = girth * (.65 + f.jaw * .22);
  oval(head, plate, [.08, 0, 0], [.35 + f.jaw * .12, .81 * face, face]);
  const tail = joint(chest, [-length * .75, .02, 0]);
  const reach = .5 + f.fin * .44;
  taper(tail, jointSkin, [[0,0,0],[-.3,0,0],[-reach,.09,0]], girth * .68,.055);
  const jaws: Group[] = [], fins: Group[] = [], limbs: Group[] = [];
  for (const sign of [-1, 1]) {
    const z = face * sign;
    const eye = .064 + .03 * f.crest + .055 * f.ocular;
    const count = 1 + Math.round(f.ocular * 2);
    for (let j = 0; j < count; ++j) {
      const x = .27 - j * .155, y = face * (.27 + .15 * j), scale = eye / (1 + j * .35);
      const sz = z * (.82 - j * .03);
      oval(head, cuticle, [x,y,sz * .89],[1.32*scale,1.14*scale,scale]);
      oval(head, gold, [x,y,sz],[scale,.94*scale,.91*scale]);
      oval(head, pupil,[x+.28*scale,y,sz+.59*scale*sign],[.46*scale,.74*scale,.42*scale]);
      oval(head, bone, [x+.42*scale,y+.34*scale,sz+.92*scale*sign],[.14*scale,.14*scale,.14*scale]);
    }
    const stalk = .25 + .33 * f.crest + .43 * f.ocular;
    const tip: Point = [.4+stalk*.62,face*.38+stalk*.58,z*1.6];
    taper(head, cuticle, [[.13,.53*face,z*.34],[.32,.78*face,z*.75],tip], .036 + f.ocular * .025);
    oval(head, gold, tip, [.045,.034,.034]);
    const jaw = joint(head,[.27,-face*.3,z*.48]);
    jaws.push(jaw);
    const bite = .19 + .43 * f.jaw;
    taper(jaw, cuticle, [[0,0,0],[.22,-.035,z*.27],[.78*bite,-.04,0],[bite,.018,-z*.41]],
      .046+.1*f.jaw,.009,.85);
    if (f.jaw > .48) taper(jaw,bone,[[bite*.52,-.04,0],[bite*.61,-.028,-z*.25],[bite*.72,-.01,-z*.41]],.05);
    const rudder = sign * (.12 + .44 * f.fin);
    oval(tail, membrane, [-reach,.09+rudder*.43,0],[.13+.28*f.fin,.06+.08*f.fin,.026]).rotation.z = -sign*.69;
    taper(tail, gold, [[-reach*.66,.057,0],[-reach,.1+rudder*.42,0],[-reach-.22,.07+rudder,0]],.03);
    const pairs = forager ? 3 : dart ? 1 : 2;
    for (let i=0;i<pairs;++i) {
      const t = pairs===1 ? .57 : .29+.37*i/(pairs-1), w=width(t);
      const limb = joint(chest,[(t*2-1)*length,-w*.16,w*.78*sign]);
      limbs.push(limb);
      const span = (.25+f.fin*.57) * (1-i*.1);
      const fin = joint(limb,[0,0,0]);
      const sail = oval(fin, membrane, [-span*.27,0,sign*span*.41],
        [span*.4,.031+f.mantle*.044,span*.7]);
      sail.rotation.y = -sign*.67;
      taper(fin,plate,[[.09,0,0],[.03,.02,.4*span*sign],[-.5*span,0,span*sign]],.047);
      fins.push(fin);
      if (!dart) {
        const foot: Point = [-.1,-.53,sign*.55];
        taper(limb,cuticle,[[0,0,0],[.13,-.13,sign*.38],[.085,-.29,sign*.53],foot],.092,.023);
        oval(limb,jointSkin,[.09,-.26,sign*.51],[.065,.08,.063]);
        taper(limb,bone,[foot,[-.06,-.55,sign*.57],[.04,-.55,sign*.57]],.027);
      }
    }
    for (let i=0;i<bands;++i) {
      const t=.14+i*.68/bands, w=width(t);
      const node: Point = [(t*2-1)*length,w*.26,sign*w*.945];
      oval(chest,gold,node,[.039,.028,.023]);
      if (f.mantle>.08) {
        const l=.11+.49*f.mantle;
        oval(chest,membrane,[node[0]-.07,w*.49,sign*(w*.88+l*.19)],[.085,l*.57,.034])
          .rotation.x=sign*.47;
      }
    }
  }
  const base = .82 + Math.min(.25, f.radius * .018);
  function animate(seconds: number, m: Motion) {
    const t = m.alive ? seconds : 0, activity = m.alive ? m.speed : 0;
    const breath = m.alive ? Math.sin(t*2.7)*.025 : 0;
    const feeding = m.alive && /eat|consume|hunt|attack/.test(m.behavior);
    chest.scale.set(1,1+breath,1+breath*.6);
    root.scale.setScalar(base);
    head.rotation.z = m.alive ? Math.sin(t*1.6)*.04 : 0;
    tail.rotation.y = Math.sin(t*(3.5+activity*5))*(.08+activity*.3);
    jaws.forEach((g,i)=>g.rotation.y=(i?1:-1)*(.04+(feeding ? .35 : .04)*Math.sin(8*t)));
    fins.forEach((g,i)=>g.rotation.x=Math.sin(t*(2+5*activity)+i*.8)*(.09+activity*.3));
    limbs.forEach((g,i)=>g.rotation.z=Math.sin(t*8+Math.PI*i)*activity*.29);
  }
  return { root, animate };
}
