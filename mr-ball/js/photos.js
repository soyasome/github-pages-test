// 部屋の色を塗るための写真集。カメラの位置や向きが十分変わったら自動で1枚撮る。
// 写真は1枚の大きな画像（アトラス）に並べてGPUに置く。
// 撮影時のカメラの位置と距離画像も残し、「この面はどの写真のどこに写っているか」を計算できるようにする。
import * as THREE from 'three';

export const TILE_W = 512, TILE_H = 1024;  // 写真1枚の大きさ
export const COLS = 8, ROWS = 4;           // 並べる数。全体は4096×4096で、ほぼ全てのスマホのGPUで使える上限
const MAX_PHOTOS = COLS * ROWS - 1;        // 0番の枠は白で塗り、写真を貼らない面に使う
const SMALL_W = 128, SMALL_H = 256;        // 地図へ色を移すときの縮小サイズ。5cmのマスには十分細かい
const MOVE = 0.7;                          // この距離[m]か、
const TURN = 25 * Math.PI / 180;           // この角度だけ動いたら、別の眺めとみなして撮る（横の視野が約35°なので重なりが残る）
const REFRESH = 8000;                      // 同じ眺めでも、これだけ古ければ撮り直す[ms]。動かした物に追従するため
const MAX_SPEED = 0.4, MAX_TURN_SPEED = 0.5; // これより速く動いている間は、ぶれるので撮らない[m/s, rad/s]

export class PhotoStore {
  constructor(renderer) {
    this.renderer = renderer;
    this.list = [];            // 写真ごとの情報。list[i] の画像は i+1 番の枠にある
    this.atlas = null;
    this.available = false;    // カメラ画像を受け取れているか
    this.maxPhotos = MAX_PHOTOS;
    this.onDiscard = null;     // 写真を捨てる直前に呼ばれる。引数は写真の情報と、縮小した画像が届く約束（Promise）
    this.onReplace = null;     // 写真を差し替えたときに呼ばれる。引数は枠の番号
    this.last = null;

    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
      uniforms: { map: { value: null } },
      depthTest: false, depthWrite: false,
      vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
      fragmentShader: 'uniform sampler2D map; varying vec2 vUv; void main(){ gl_FragColor = vec4(texture2D(map, vUv).rgb, 1.0); }',
    }));
    this.quad.frustumCulled = false;
    // アトラスの1枠を縦横1/4に縮める。4×4画素を漏れなく平均するため、4か所を読む
    this.shrink = new THREE.Mesh(this.quad.geometry, new THREE.ShaderMaterial({
      uniforms: { map: { value: null }, tile: { value: new THREE.Vector2() } },
      depthTest: false, depthWrite: false,
      vertexShader: this.quad.material.vertexShader,
      fragmentShader: `
        uniform sampler2D map; uniform vec2 tile; varying vec2 vUv;
        void main(){
          vec2 grid = vec2(${COLS}.0, ${ROWS}.0), d = 1.0 / (grid * vec2(${TILE_W}.0, ${TILE_H}.0));
          vec2 p = (tile + vUv) / grid;
          vec3 c = texture2D(map, p + d).rgb + texture2D(map, p - d).rgb
            + texture2D(map, p + vec2(d.x, -d.y)).rgb + texture2D(map, p + vec2(-d.x, d.y)).rgb;
          gl_FragColor = vec4(c / 4.0, 1.0);
        }`,
    }));
    this.shrink.frustumCulled = false;
    this.camera = new THREE.Camera();
  }

  clear() {
    this.list = [];
    this.available = false;
    this.last = null;
  }

  // 毎フレーム呼ぶ。撮るべき場面なら撮る
  update(time, view, depth, rootMatrix) {
    const texture = view.camera && this.renderer.xr.getCameraTexture(view.camera);
    this.available = !!texture?.sourceTexture;
    if (!this.available || !depth.ready) { this.last = null; return; }

    // 地図の座標から見たカメラの位置と向き
    const m = rootMatrix.clone().invert().multiply(_m.fromArray(view.transform.matrix));
    const pose = { time, position: new THREE.Vector3(), rotation: new THREE.Quaternion() };
    m.decompose(pose.position, pose.rotation, _v);

    const last = this.last;
    this.last = pose;
    if (!last || time <= last.time) return;
    const dt = (time - last.time) / 1000;
    if (last.position.distanceTo(pose.position) / dt > MAX_SPEED
      || last.rotation.angleTo(pose.rotation) / dt > MAX_TURN_SPEED) return;

    const slot = this.#chooseSlot(pose);
    if (slot < 0) return;
    const clip = depth.viewProjection.clone().multiply(rootMatrix);
    const replaced = slot < this.list.length;
    if (replaced) this.onDiscard?.(this.list[slot], this.#readSmall(slot + 1));
    this.list[slot] = new Photo({
      ...pose,
      clipFromRoot: clip.elements,
      depthFromRoot: depth.depthFromClip.clone().multiply(clip).elements,
      width: depth.width, height: depth.height, meters: depth.meters.slice(), quality: depth.quality.slice(),
    });
    this.#copy(texture, slot + 1);
    if (replaced) this.onReplace?.(slot + 1);
  }

  // どこに保存するか。撮る必要がなければ -1
  #chooseSlot(pose) {
    const L = this.list;
    let near = -1, nearDist = Infinity;
    L.forEach((p, i) => { const d = difference(p, pose); if (d < nearDist) { nearDist = d; near = i; } });
    if (near >= 0 && nearDist < 0.6 && pose.time - L[near].time > REFRESH) return near;
    if (nearDist < 1) return -1;
    if (L.length < this.maxPhotos) return L.length;
    // 満杯なら、最も似ている2枚の古い方を捨てる。全体としていろいろな眺めが残る。
    // 捨てる写真の色は地図に移すので、新しい眺めは見送らずに必ず撮る
    let best = Infinity, drop = -1;
    for (let i = 0; i < L.length; i++) for (let j = i + 1; j < L.length; j++) {
      const d = difference(L[i], L[j]);
      if (d < best) { best = d; drop = L[i].time < L[j].time ? i : j; }
    }
    return drop;
  }

  // 枠の写真を縮小して読み出す。GPUを待って画面が止まらないよう、結果は後で届く
  #readSmall(tile) {
    const r = this.renderer;
    this.small ??= new THREE.WebGLRenderTarget(SMALL_W, SMALL_H, { depthBuffer: false });
    const { map, tile: at } = this.shrink.material.uniforms;
    map.value = this.atlas.texture;
    at.value.set(tile % COLS, Math.floor(tile / COLS));
    const target = r.getRenderTarget(), xr = r.xr.enabled;
    r.xr.enabled = false;
    r.setRenderTarget(this.small);
    r.render(this.shrink, this.camera);
    r.setRenderTarget(target);
    r.xr.enabled = xr;
    const data = new Uint8Array(SMALL_W * SMALL_H * 4);
    return r.readRenderTargetPixelsAsync(this.small, 0, 0, SMALL_W, SMALL_H, data)
      .then(() => ({ width: SMALL_W, height: SMALL_H, data }));
  }

  // カメラ画像をアトラスの枠へ写す。カメラ画像はこのフレームの間しか使えない
  #copy(texture, tile) {
    const r = this.renderer;
    const target = r.getRenderTarget(), xr = r.xr.enabled, autoClear = r.autoClear;
    r.xr.enabled = false;
    r.autoClear = false;
    if (!this.atlas) {
      this.atlas = new THREE.WebGLRenderTarget(COLS * TILE_W, ROWS * TILE_H, { depthBuffer: false });
      this.atlas.scissorTest = true;
    }
    this.quad.material.uniforms.map.value = texture;
    this.#setTile(tile);
    r.setRenderTarget(this.atlas);
    r.render(this.quad, this.camera);
    if (this.list.length === 1) {          // 最初の1枚のときに、0番の枠を白で塗る
      const color = r.getClearColor(new THREE.Color()), alpha = r.getClearAlpha();
      this.#setTile(0);
      r.setRenderTarget(this.atlas);
      r.setClearColor(new THREE.Color(1, 1, 1), 1);
      r.clear(true, false, false);
      r.setClearColor(color, alpha);
    }
    r.setRenderTarget(target);
    r.autoClear = autoClear;
    r.xr.enabled = xr;
  }

  #setTile(tile) {
    const x = tile % COLS * TILE_W, y = Math.floor(tile / COLS) * TILE_H;
    this.atlas.viewport.set(x, y, TILE_W, TILE_H);
    this.atlas.scissor.set(x, y, TILE_W, TILE_H);
  }

  // 中心 c、向き n の面が一番よく写っている枠の番号。なければ 0
  bestTile(cx, cy, cz, nx, ny, nz) {
    let best = 0, bestScore = 0;
    for (let i = 0; i < this.list.length; i++) {
      const p = this.list[i];
      const dx = p.position.x - cx, dy = p.position.y - cy, dz = p.position.z - cz;
      const dist = Math.hypot(dx, dy, dz);
      const facing = (dx * nx + dy * ny + dz * nz) / dist;   // 1=正面から、0=真横から見ている
      if (facing < 0.15) continue;
      const score = facing / Math.max(dist, 0.4);            // 正面で近い写真ほど細かく写っている
      if (score <= bestScore) continue;
      const m = p.clipFromRoot;
      const w = m[3] * cx + m[7] * cy + m[11] * cz + m[15];
      if (w < 0.2) continue;
      const x = (m[0] * cx + m[4] * cy + m[8] * cz + m[12]) / w;
      const y = (m[1] * cx + m[5] * cy + m[9] * cz + m[13]) / w;
      if (Math.abs(x) > 0.95 || Math.abs(y) > 0.95) continue;
      if (p.visiblePixel(cx, cy, cz) < 0) continue;
      best = i + 1;
      bestScore = score;
    }
    return best;
  }

  // 頂点がアトラスのどこに写っているか（0〜1）を out[o], out[o+1] に入れる
  writeUv(tile, x, y, z, out, o) {
    let u = 0.5, v = 0.5;
    if (tile > 0) {
      const m = this.list[tile - 1].clipFromRoot;
      const w = m[3] * x + m[7] * y + m[11] * z + m[15];
      u = THREE.MathUtils.clamp((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * 0.5 + 0.5, 0.002, 0.998);
      v = THREE.MathUtils.clamp((m[1] * x + m[5] * y + m[9] * z + m[13]) / w * 0.5 + 0.5, 0.002, 0.998);
    }
    out[o] = (tile % COLS + u) / COLS;
    out[o + 1] = (Math.floor(tile / COLS) + v) / ROWS;
  }

  // アトラスをGPUから読み出してcanvasにする（3D画面と保存用）。使っていない段は省く
  toCanvas() {
    if (!this.atlas || !this.list.length) return null;
    const rows = Math.ceil((this.list.length + 1) / COLS);
    const canvas = document.createElement('canvas');
    canvas.width = COLS * TILE_W;
    canvas.height = rows * TILE_H;
    const g = canvas.getContext('2d');
    const image = new ImageData(TILE_W, TILE_H);
    const bytes = new Uint8Array(image.data.buffer);
    for (let tile = 0; tile <= this.list.length; tile++) {
      const x = tile % COLS * TILE_W, y = Math.floor(tile / COLS) * TILE_H;
      this.renderer.readRenderTargetPixels(this.atlas, x, y, TILE_W, TILE_H, bytes);
      g.putImageData(image, x, y);
    }
    return { canvas, vScale: ROWS / rows };
  }
}

const _m = new THREE.Matrix4(), _v = new THREE.Vector3();

// 2つの眺めの違い。1以上なら別の眺め
function difference(a, b) {
  return a.position.distanceTo(b.position) / MOVE + a.rotation.angleTo(b.rotation) / TURN;
}

// 撮った写真1枚の情報（画像そのものはアトラスにある）
class Photo {
  constructor(values) { Object.assign(this, values); }

  // その点が手前の物に隠れずに写っていれば、距離画像の画素番号を返す。写っていなければ -1
  visiblePixel(x, y, z) {
    const m = this.depthFromRoot, { width, height, meters: d } = this;
    const w = m[3] * x + m[7] * y + m[11] * z + m[15];
    if (w < 0.2) return -1;
    const col = Math.floor((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * width);
    const row = Math.floor((m[1] * x + m[5] * y + m[9] * z + m[13]) / w * height);
    if (!(col >= 1 && row >= 1 && col < width - 1 && row < height - 1)) return -1;
    const tolerance = 0.06 + 0.03 * w;       // 距離の誤差は遠いほど大きい
    const i = row * width + col;
    if (!(d[i] > 0) || Math.abs(d[i] - w) > tolerance) return -1;
    // 隣の画素に手前の物が写っていたら、その色がにじむので使わない
    return Math.min(d[i - 1], d[i + 1], d[i - width], d[i + width]) > w - tolerance ? i : -1;
  }

  // その点が写真のどこに写っているか（u, v は0〜1）と、測定の良さ。写っていなければ null
  look(x, y, z) {
    const i = this.visiblePixel(x, y, z);
    if (i < 0) return null;
    const m = this.clipFromRoot;
    const w = m[3] * x + m[7] * y + m[11] * z + m[15];
    const u = (m[0] * x + m[4] * y + m[8] * z + m[12]) / w * 0.5 + 0.5;
    const v = (m[1] * x + m[5] * y + m[9] * z + m[13]) / w * 0.5 + 0.5;
    if (!(u >= 0 && u < 1 && v >= 0 && v < 1)) return null;
    _seen.u = u; _seen.v = v; _seen.quality = this.quality[i];
    return _seen;
  }
}
const _seen = { u: 0, v: 0, quality: 0 };
