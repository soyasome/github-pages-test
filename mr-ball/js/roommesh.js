// 立体地図を3Dモデル（四角い面の集まり）に変える。ARでの重ね表示と、3D画面の両方で使う。
import * as THREE from 'three';
import { CHUNK } from './roomfield.js';

const BUDGET = 3;   // AR中に1フレームで使ってよい時間[ms]。一度に全部作ると画面が止まるため

// 1区画（16×16マスの柱）の面を作る。面がなければ null
// Surface Nets という方法：符号が変わるマスに頂点を1つ置き、隣どうしをつなぐ
export function extractChunk(field, photos, cx, cz) {
  const { nx: NX, ny: NY, nz: NZ, voxel, min, sdf, weight, minWeight } = field;
  const x0 = cx * CHUNK, z0 = cz * CHUNK, x1 = Math.min(x0 + CHUNK, NX - 1), z1 = Math.min(z0 + CHUNK, NZ - 1);
  const SX = NY * NZ, SZ = NY;                // x、zが1進んだときの配列番号の増分
  const step = [0, SX, 1, SX + 1, SZ, SX + SZ, SZ + 1, SX + SZ + 1]; // 8つの角
  const W = CHUNK + 1;
  if (_cell.length !== W * W * NY) _cell = new Int32Array(W * W * NY);
  _cell.fill(-1);
  const pos = [], nor = [];

  // 1. 表面が通るマスに頂点を置く。隣の区画とつなぐため、手前側に1マス広く調べる
  const s = new Float32Array(8);
  for (let x = Math.max(x0 - 1, 0); x < x1; x++) for (let z = Math.max(z0 - 1, 0); z < z1; z++) {
    let i = x * SX + z * SZ;
    for (let y = 0; y < NY - 1; y++, i++) {
      if (weight[i] < minWeight) continue;
      let inside = 0, known = true;
      for (let c = 0; c < 8; c++) {
        const j = i + step[c];
        if (weight[j] < minWeight) { known = false; break; } // 未観測の所には面を作らない
        s[c] = sdf[j];
        if (s[c] < 0) inside++;
      }
      if (!known || inside === 0 || inside === 8) continue;
      // マスの12本の辺のうち、表面が横切る点を平均する
      let px = 0, py = 0, pz = 0, n = 0;
      for (const [a, b] of EDGES) {
        if ((s[a] < 0) === (s[b] < 0)) continue;
        const t = s[a] / (s[a] - s[b]);
        px += (a & 1) + ((b & 1) - (a & 1)) * t;
        py += (a >> 1 & 1) + ((b >> 1 & 1) - (a >> 1 & 1)) * t;
        pz += (a >> 2) + ((b >> 2) - (a >> 2)) * t;
        n++;
      }
      _cell[((x - x0 + 1) * W + z - z0 + 1) * NY + y] = pos.length / 3;
      pos.push(min.x + (x + 0.5 + px / n) * voxel, min.y + (y + 0.5 + py / n) * voxel, min.z + (z + 0.5 + pz / n) * voxel);
      const gx = s[1] + s[3] + s[5] + s[7] - s[0] - s[2] - s[4] - s[6];
      const gy = s[2] + s[3] + s[6] + s[7] - s[0] - s[1] - s[4] - s[5];
      const gz = s[4] + s[5] + s[6] + s[7] - s[0] - s[1] - s[2] - s[3];
      const len = Math.hypot(gx, gy, gz) || 1;
      nor.push(gx / len, gy / len, gz / len);
    }
  }
  if (!pos.length) return null;

  // 2. 符号が変わる格子の辺ごとに、それを囲む4つの頂点を四角い面でつなぐ
  const quads = [];
  const at = (x, y, z) => _cell[((x - x0 + 1) * W + z - z0 + 1) * NY + y];
  const quad = (flip, a, b, c, d) => {
    if (a < 0 || b < 0 || c < 0 || d < 0) return;
    if (flip) quads.push(a, d, c, b); else quads.push(a, b, c, d);
  };
  for (let x = x0; x < x1; x++) for (let z = z0; z < z1; z++) for (let y = 0; y < NY - 1; y++) {
    const i = x * SX + z * SZ + y;
    if (weight[i] < minWeight) continue;
    const neg = sdf[i] < 0;
    if (y > 0 && z > 0 && neg !== sdf[i + SX] < 0) quad(!neg, at(x, y - 1, z - 1), at(x, y, z - 1), at(x, y, z), at(x, y - 1, z));
    if (x > 0 && z > 0 && neg !== sdf[i + 1] < 0) quad(!neg, at(x - 1, y, z - 1), at(x - 1, y, z), at(x, y, z), at(x, y, z - 1));
    if (x > 0 && y > 0 && neg !== sdf[i + SZ] < 0) quad(!neg, at(x - 1, y - 1, z), at(x, y - 1, z), at(x, y, z), at(x - 1, y, z));
  }
  if (!quads.length) return null;

  // 3. 面ごとに一番よく写っている写真を選び、頂点に写真の中の位置を付ける。
  //    写真がなければ白い枠を貼り、頂点の色として地図の色（それもなければ灰色）を付ける
  const n = quads.length / 4;
  const out = {
    position: new Float32Array(n * 12), normal: new Float32Array(n * 12), uv: new Float32Array(n * 8),
    color: new Float32Array(n * 12).fill(1),  // 写真を貼る面は白（写真の色がそのまま出る）
    index: new Uint32Array(n * 6), tiles: 0,  // tiles: 使った写真の番号をビットで記録
  };
  for (let q = 0; q < n; q++) {
    const c = [0, 0, 0, 0, 0, 0];
    for (let k = 0; k < 4; k++) {
      const v = quads[q * 4 + k] * 3, o = (q * 4 + k) * 3;
      for (let a = 0; a < 3; a++) {
        c[a] += (out.position[o + a] = pos[v + a]) / 4;
        c[a + 3] += (out.normal[o + a] = nor[v + a]) / 4;
      }
    }
    const tile = photos.bestTile(...c);
    out.tiles |= 1 << tile;
    for (let k = 0; k < 4; k++) {
      const o = (q * 4 + k) * 3;
      const x = out.position[o], y = out.position[o + 1], z = out.position[o + 2];
      photos.writeUv(tile, x, y, z, out.uv, (q * 4 + k) * 2);
      if (tile > 0) continue;
      if (!field.colorAt(x, y, z, _rgb, 0)) _rgb.fill(NO_COLOR);
      for (let a = 0; a < 3; a++) out.color[o + a] = toLinear(_rgb[a] / 255);
    }
    const b = q * 4;
    out.index.set([b, b + 1, b + 2, b, b + 2, b + 3], q * 6);
  }
  return out;
}

const EDGES = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
const NO_COLOR = 140;     // 色が分からない面の灰色（0〜255）
const _rgb = [0, 0, 0];
// 画面用の色の値を、光の強さに比例する値に直す。3Dの頂点の色はこの形で持つ決まり
const toLinear = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
let _cell = new Int32Array(0);   // マス → 頂点の番号。毎回作らず使い回す

// 部屋全体を1つの形にまとめる。3D画面と保存で使う。時間がかかるので、途中で画面の更新をはさむ
export async function extractAll(field, photos) {
  const parts = [];
  for (let cx = 0; cx < field.chunksX; cx++) {
    for (let cz = 0; cz < field.chunksZ; cz++) {
      const p = extractChunk(field, photos, cx, cz);
      if (p) parts.push(p);
    }
    await new Promise((r) => setTimeout(r));
  }
  if (!parts.length) return null;
  const total = (key) => parts.reduce((n, p) => n + p[key].length, 0);
  const all = {
    position: new Float32Array(total('position')), normal: new Float32Array(total('normal')),
    uv: new Float32Array(total('uv')), color: new Float32Array(total('color')), index: new Uint32Array(total('index')),
  };
  let v = 0, i = 0;
  for (const p of parts) {
    all.position.set(p.position, v * 3);
    all.normal.set(p.normal, v * 3);
    all.uv.set(p.uv, v * 2);
    all.color.set(p.color, v * 3);
    for (let k = 0; k < p.index.length; k++) all.index[i + k] = p.index[k] + v;
    v += p.position.length / 3;
    i += p.index.length;
  }
  return all;
}

export function toGeometry(data) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(data.position, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(data.normal, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(data.uv, 2));
  g.setAttribute('color', new THREE.BufferAttribute(data.color, 3));
  g.setIndex(new THREE.BufferAttribute(data.index, 1));
  return g;
}

// ARで現実に重ねる表示
export class RoomOverlay {
  constructor(parent, field, photos) {
    this.field = field;
    this.photos = photos;
    this.mode = 'off';                    // off / shape（形） / photo（写真の色）
    this.group = new THREE.Group();
    this.group.visible = false;
    parent.add(this.group);
    this.chunks = new Map();              // 区画の番号 → { color, mask, tiles }
    this.next = 0;
    photos.onReplace = (tile) => {        // 差し替えた写真を使っている区画を作り直す
      for (const [i, c] of this.chunks) if (c.tiles & (1 << tile)) field.changed[i] = 1;
    };

    // 重なった面が透けて二重に見えないよう、先に奥行きだけを描いて一番手前の面を決める
    // 奥行きだけの面を色の面より少し奥にずらし、計算誤差で色が欠けるのを防ぐ
    const offset = { polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 2 };
    const vertexShader = `
      varying vec3 vP; varying vec3 vN; varying vec2 vUv;
      void main(){ vP = position; vN = normal; vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
    this.maskMaterial = new THREE.ShaderMaterial({
      colorWrite: false, polygonOffset: true, polygonOffsetFactor: 2, polygonOffsetUnits: 16, vertexShader,
      fragmentShader: 'void main(){ gl_FragColor = vec4(1.0); }',
    });
    this.materials = {
      // 面の向きで色分けし、10cmごとの格子線を引く
      shape: new THREE.ShaderMaterial({
        transparent: true, depthWrite: false, ...offset, vertexShader,
        fragmentShader: `
          varying vec3 vP; varying vec3 vN;
          void main(){
            vec3 n = normalize(vN), g = vP / 0.1;
            vec3 d = abs(fract(g - 0.5) - 0.5) / max(fwidth(g), 1e-4);  // 一番近い格子線までの画素数
            d += step(0.75, abs(n)) * 1e3;                              // 面と平行な格子は線にならないので除く
            float line = 1.0 - smoothstep(0.8, 2.0, min(d.x, min(d.y, d.z)));
            vec3 c = mix(vec3(0.1, 0.55, 0.95), vec3(0.15, 0.85, 0.5), smoothstep(0.5, 0.9, n.y));
            c = mix(c, vec3(0.75, 0.4, 0.95), smoothstep(0.5, 0.9, -n.y));    // 天井など下向きの面
            c = mix(c, vec3(1.0, 0.55, 0.2), smoothstep(0.5, 0.9, abs(n.x)));
            gl_FragColor = vec4(mix(c, vec3(1.0), line * 0.6), mix(0.35, 0.95, line));
          }`,
      }),
      // 写真の色をそのまま出す。現実と見分けられるよう少し透かす
      photo: new THREE.ShaderMaterial({
        transparent: true, depthWrite: false, ...offset, vertexColors: true,
        vertexShader: `
          varying vec3 vColor; varying vec2 vUv;
          void main(){ vColor = pow(color, vec3(1.0 / 2.2)); vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
        uniforms: { map: { value: null } },
        fragmentShader: 'uniform sampler2D map; varying vec3 vColor; varying vec2 vUv; void main(){ gl_FragColor = vec4(texture2D(map, vUv).rgb * vColor, 0.85); }',
      }),
    };
  }

  setMode(mode) {
    this.mode = mode;
    this.group.visible = mode !== 'off';
    if (mode !== 'off') for (const c of this.chunks.values()) c.color.material = this.materials[mode];
  }

  clear() {
    for (const i of [...this.chunks.keys()]) this.#remove(i);
    this.setMode('off');
  }

  #remove(i) {
    const c = this.chunks.get(i);
    if (!c) return;
    this.group.remove(c.color, c.mask);
    c.color.geometry.dispose();
    this.chunks.delete(i);
  }

  // 変化のあった区画を、時間の許す分だけ作り直す
  update() {
    if (this.mode === 'off') return;
    this.materials.photo.uniforms.map.value = this.photos.atlas?.texture ?? null;
    const { changed, chunksZ } = this.field;
    const start = performance.now();
    for (let k = 0; k < changed.length; k++) {
      const i = this.next;
      this.next = (i + 1) % changed.length;
      if (!changed[i]) continue;
      changed[i] = 0;
      this.#build(i, Math.floor(i / chunksZ), i % chunksZ);
      if (performance.now() - start > BUDGET) break;
    }
  }

  #build(i, cx, cz) {
    const data = extractChunk(this.field, this.photos, cx, cz);
    this.#remove(i);
    if (!data) return;
    const geometry = toGeometry(data);
    const mask = new THREE.Mesh(geometry, this.maskMaterial);
    const color = new THREE.Mesh(geometry, this.materials[this.mode]);
    mask.renderOrder = -3;
    color.renderOrder = -2;
    this.group.add(mask, color);
    this.chunks.set(i, { color, mask, tiles: data.tiles });
  }
}
