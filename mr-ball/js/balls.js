// ボールの動き（球の物理）と見た目。座標はすべて「地図の座標」（yが真上）。
import * as THREE from 'three';

const RADIUS = 0.05;        // 半径[m]。直径10cmのゴムボール
const GRAVITY = 9.8;        // 重力加速度[m/s²]
const STEP = 1 / 180;       // 計算の刻み[s]。6m/sでも1回に3.3cmしか進まず、面をすり抜けない
const BOUNCE = 0.65;        // 跳ね返りの強さ（0=跳ねない、1=同じ速さで跳ねる）
const FRICTION = 0.5;       // 摩擦の強さ
const ROLL_DRAG = 0.5;      // 転がりの減速[m/s²]。1m/sで転がすと約1m先で止まる
const REST_SPEED = 0.3;     // これより遅い衝突では跳ねない[m/s]。細かい震えを防ぐ
const MAX_PUSH = 0.01;      // めり込みを1回に直す量の上限[m]。地図が急に変わっても飛ばさない
const MAX_BALLS = 30;
const COLORS = ['#e4472b', '#2b7de4', '#1f9d63', '#f3a81d', '#8a4fd3'];
const UP = new THREE.Vector3(0, 1, 0);

export class Balls {
  constructor(parent, depth, field) {
    this.parent = parent;
    this.field = field;
    this.floorY = null;     // 床の高さ。どこまでも続く面として扱う
    this.planes = [];       // Chromeが見つけた水平な面（机など）。{ y, polygon: [{x, z}, ...] }
    this.list = [];
    this.time = 0;
    this.count = 0;

    this.geometry = new THREE.SphereGeometry(RADIUS, 32, 20);
    this.materials = COLORS.map((c) => depth.addOcclusion(
      new THREE.MeshStandardMaterial({ map: ballTexture(c), roughness: 0.45 })));
    this.shadowGeometry = new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2);
    this.shadowMap = shadowTexture();
    this.depth = depth;
  }

  add(position, velocity) {
    if (this.list.length >= MAX_BALLS) this.#remove(0);
    const mesh = new THREE.Mesh(this.geometry, this.materials[this.count++ % this.materials.length]);
    const shadow = new THREE.Mesh(this.shadowGeometry, this.depth.addOcclusion(
      new THREE.MeshBasicMaterial({ map: this.shadowMap, color: 0, depthWrite: false })));
    mesh.renderOrder = 2;
    shadow.renderOrder = 1;
    shadow.visible = false;
    mesh.position.copy(position);
    this.parent.add(mesh, shadow);
    this.list.push({ mesh, shadow, p: mesh.position, v: velocity.clone(), w: new THREE.Vector3() });
  }

  clear() { while (this.list.length) this.#remove(0); }

  #remove(i) {
    const [b] = this.list.splice(i, 1);
    this.parent.remove(b.mesh, b.shadow);
    b.shadow.material.dispose();
  }

  update(dt) {
    this.time = Math.min(this.time + dt, 0.05); // 処理が遅れても、一度に進めるのは0.05秒まで
    while (this.time >= STEP) {
      this.time -= STEP;
      for (const b of this.list) this.#move(b);
      this.#collidePairs();
    }
    for (let i = this.list.length - 1; i >= 0; i--) {
      const { p } = this.list[i];
      if (p.length() > 10 || p.y < (this.floorY ?? 0) - 2.5) this.#remove(i);
      else this.#placeShadow(this.list[i]);
    }
  }

  #move(b) {
    b.v.y -= GRAVITY * STEP;
    b.p.addScaledVector(b.v, STEP);

    // 立体地図の表面（机・壁・箱など）との衝突
    const dist = this.field.surface(b.p, _n);
    if (dist !== null && dist < RADIUS) {
      if (_n.y > 0.94) _n.copy(UP); // ほぼ水平（傾き約20°以下）なら水平とみなし、勝手に転がるのを防ぐ
      this.#hit(b, _n, RADIUS - dist);
    }
    // 平らな面（床・机）との衝突。カメラから陰になり、地図が空白の場所を補う
    const y = this.#planeBelow(b.p, 0.3);
    if (y !== null && b.p.y - RADIUS < y) this.#hit(b, UP, y + RADIUS - b.p.y);

    const angle = b.w.length() * STEP;
    if (angle > 1e-5) b.mesh.quaternion.premultiply(_q.setFromAxisAngle(_a.copy(b.w).normalize(), angle));
  }

  // 向き n の面に depth だけめり込んだボールを押し戻し、速度と回転を変える
  #hit(b, n, depth) {
    b.p.addScaledVector(n, Math.min(depth, MAX_PUSH));
    const vn = b.v.dot(n);
    if (vn >= 0) return;
    const jn = -vn * (1 + (-vn > REST_SPEED ? BOUNCE : 0)); // 面が押し返す速度の変化量
    b.v.addScaledVector(n, jn);

    // 接点の滑り速度 = 進む速度 + 回転による速度。摩擦はこれを0に近づける
    _r.copy(n).multiplyScalar(-RADIUS);
    _slip.crossVectors(b.w, _r).add(b.v);
    _slip.addScaledVector(n, -_slip.dot(n));
    const slip = _slip.length();
    if (slip > 1e-4) {
      // 中身の詰まった球では、滑りの2/7を進む速度が、残り5/7を回転が受け持つと滑りが止まる
      const jt = Math.min(FRICTION * jn, slip * 2 / 7);
      _slip.multiplyScalar(-jt / slip);
      b.v.add(_slip);
      b.w.addScaledVector(_a.crossVectors(_r, _slip), 2.5 / (RADIUS * RADIUS));
    }
    // 転がりの減速。十分遅ければ止める
    const speed = b.v.length();
    const k = speed > ROLL_DRAG * STEP ? 1 - ROLL_DRAG * STEP / speed : 0;
    b.v.multiplyScalar(k);
    b.w.multiplyScalar(k);
  }

  #collidePairs() {
    const L = this.list;
    for (let i = 0; i < L.length; i++) for (let j = i + 1; j < L.length; j++) {
      const a = L[i], b = L[j];
      _n.subVectors(b.p, a.p);
      const d = _n.length();
      if (d >= 2 * RADIUS || d < 1e-6) continue;
      _n.divideScalar(d);
      const push = Math.min(RADIUS - d / 2, MAX_PUSH);
      a.p.addScaledVector(_n, -push);
      b.p.addScaledVector(_n, push);
      const vn = _a.subVectors(b.v, a.v).dot(_n);
      if (vn >= 0) continue;
      const jn = -vn * (1 + (-vn > REST_SPEED ? BOUNCE : 0)) / 2; // 同じ重さなので半分ずつ
      a.v.addScaledVector(_n, -jn);
      b.v.addScaledVector(_n, jn);
    }
  }

  // ボールの下にある平らな面のうち、一番高いものの高さ。なければ null
  // sink: 中心が面よりこの深さまで沈んでいても「下にある」とみなす[m]
  #planeBelow(p, sink) {
    let best = null;
    const check = (y) => {
      if (y > p.y + sink || (best !== null && y <= best)) return;
      if (!this.field.isFree(p.x, y, p.z)) best = y; // 空気だと観測済みなら、面はそこまで続いていない
    };
    if (this.floorY !== null) check(this.floorY);
    for (const s of this.planes) if (inPolygon(p, s.polygon)) check(s.y);
    return best;
  }

  // 真下の面に丸い影を置く。高いほど大きく薄くする
  #placeShadow(b) {
    const mapY = this.field.heightBelow(b.p), planeY = this.#planeBelow(b.p, 0);
    const y = mapY === null ? planeY : Math.max(mapY, planeY ?? -Infinity);
    b.shadow.visible = y !== null;
    if (y === null) return;
    const h = Math.max(0, b.p.y - RADIUS - y);
    b.shadow.position.set(b.p.x, y + 0.004, b.p.z);
    b.shadow.scale.setScalar(RADIUS * (2.8 + h * 5));
    b.shadow.material.opacity = 0.6 / (1 + h * 5);
  }
}

// 計算用の使い回し変数（毎回作ると、ごみ集めで動きがカクつくため）
const _n = new THREE.Vector3(), _a = new THREE.Vector3(), _r = new THREE.Vector3(), _slip = new THREE.Vector3();
const _q = new THREE.Quaternion();

// 点pが多角形の内側か。点から横に線を伸ばし、辺と奇数回交われば内側
function inPolygon(p, polygon) {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const a = polygon[i], b = polygon[j];
    if ((a.z > p.z) !== (b.z > p.z) && p.x < (b.x - a.x) * (p.z - a.z) / (b.z - a.z) + a.x) inside = !inside;
  }
  return inside;
}

// 転がりが見えるよう、白い帯の入った模様にする
function ballTexture(color) {
  const c = document.createElement('canvas');
  c.width = 256; c.height = 128;
  const g = c.getContext('2d');
  g.fillStyle = color; g.fillRect(0, 0, 256, 128);
  g.fillStyle = '#fff';
  g.fillRect(0, 54, 256, 20);
  for (let i = 0; i < 4; i++) g.fillRect(i * 64 + 26, 0, 12, 128);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function shadowTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d');
  const r = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  r.addColorStop(0, '#fff'); r.addColorStop(0.35, '#ffffffb0'); r.addColorStop(1, '#fff0');
  g.fillStyle = r; g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}
