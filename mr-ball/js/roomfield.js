// 部屋の立体地図。空間を5cm角のマスに区切り、各マスに「一番近い表面までの距離」を記録する。
// 表面の外側（空気）はプラス、内側（物の中）はマイナス。TSDFと呼ばれる方式。
// 距離画像を何枚も平均するので、1枚ごとのノイズが減り、画面の外に出た場所も覚えていられる。
import * as THREE from 'three';
import { FULL_QUALITY } from './depth.js';

const VOXEL = 0.05;                // 1マスの大きさ[m]
const NX = 256, NY = 96, NZ = 256; // マスの数。12.8m × 高さ4.8m × 12.8m の範囲になる（色も含めてメモリ約57MB）
const BELOW = 1.6;                 // そのうち、最初に見つけた面より下の分[m]。残りの3.2mが上になる
const TRUNC = 0.2;                 // 記録する距離の上限[m]。これより遠い所は「空気」とだけ分かればよい
const MAX_RANGE = 4;               // これより遠い距離は誤差が大きいので使わない[m]
// マスの信頼度は、測定の点数（depth.js の quality）を足したもの。近くて正面からの測定ほど早くたまる
const MAX_WEIGHT = 12 * FULL_QUALITY;    // 信頼度の上限。一番良い測定12回分。小さいほど、動かした物に早く追従する
const MIN_WEIGHT = 5;                    // これ以上のマスだけ使う。悪い測定は5回重ねないと使わない。良い測定なら1回で届く
const SLICES = 8;                  // 全体の更新を何フレームに分けるか
export const CHUNK = 16;           // 3Dモデルを作り直す単位。16×16マス（80cm角）の柱

export class RoomField {
  constructor() {
    this.sdf = new Float32Array(NX * NY * NZ);
    this.weight = new Uint8Array(NX * NY * NZ); // 信頼度。0は未観測
    this.color = new Uint8Array(NX * NY * NZ * 4);  // 赤・緑・青と、色の信頼度（0は色なし）。colors.js が書き込む
    // 原点は最初に見つけた面。床なら3m以下の天井まで、机や棚（高さ1.4mまで）なら床まで入る
    this.min = new THREE.Vector3(-NX * VOXEL / 2, -BELOW, -NZ * VOXEL / 2);
    this.slice = 0;
    // 3Dモデルを作る側に渡す情報
    Object.assign(this, { nx: NX, ny: NY, nz: NZ, voxel: VOXEL, minWeight: MIN_WEIGHT, maxRange: MAX_RANGE });
    this.chunksX = NX / CHUNK;
    this.chunksZ = NZ / CHUNK;
    this.changed = new Uint8Array(this.chunksX * this.chunksZ); // 前回モデルを作ってから変化した区画
    this.clear();
  }

  clear() {
    this.sdf.fill(TRUNC);
    this.weight.fill(0);
    this.color.fill(0);
    this.changed.fill(0);
    this.empty = true;
  }

  // マス(ix, iz)を含む区画を、3Dモデルを作り直す対象にする
  markChanged(ix, iz) {
    this.changed[Math.floor(ix / CHUNK) * this.chunksZ + Math.floor(iz / CHUNK)] = 1;
  }

  // 今の距離画像で地図の1/8を更新する。rootMatrix: 地図の座標 → WebXRの座標
  integrate(depth, rootMatrix) {
    if (!depth.ready) return;
    const { width, height, meters, quality } = depth;
    // マスの位置 → 距離画像の座標、を1つの行列にまとめる。割り算前の w がカメラからの距離になる
    const m = new THREE.Matrix4()
      .multiplyMatrices(depth.depthFromClip, depth.viewProjection)
      .multiply(rootMatrix).elements;

    const x0 = Math.floor(NX * this.slice / SLICES), x1 = Math.floor(NX * (this.slice + 1) / SLICES);
    this.slice = (this.slice + 1) % SLICES;
    const du = m[4] * VOXEL, dv = m[5] * VOXEL, dw = m[7] * VOXEL; // yが1マス進んだときの増分
    const y = this.min.y + VOXEL / 2;

    for (let ix = x0; ix < x1; ix++) {
      const x = this.min.x + (ix + 0.5) * VOXEL;
      for (let iz = 0; iz < NZ; iz++) {
        const z = this.min.z + (iz + 0.5) * VOXEL;
        let u = m[0] * x + m[4] * y + m[8] * z + m[12];
        let v = m[1] * x + m[5] * y + m[9] * z + m[13];
        let w = m[3] * x + m[7] * y + m[11] * z + m[15];
        let i = (ix * NZ + iz) * NY;
        let touched = false;
        for (let iy = 0; iy < NY; iy++, i++, u += du, v += dv, w += dw) {
          if (w < 0.15 || w > MAX_RANGE) continue;
          const col = u / w * width, row = v / w * height;
          if (!(col >= 0 && col < width && row >= 0 && row < height)) continue;
          const pixel = (row | 0) * width + (col | 0);
          const d = meters[pixel];
          if (d <= 0) continue;
          const s = d - w;           // 現実の表面までの残り距離
          if (s < -TRUNC) continue;  // 表面のずっと裏側は見えていないので、何も分からない
          const old = this.sdf[i], q = quality[pixel];
          let n = this.weight[i];
          // 「面がある」という記録と「空気」という測定、またはその逆。物が動いたらしいので、
          // 古い記録の信頼度を半分にする。1回だけの測定ミスなら半分で済み、続けば急速に入れ替わる
          const removed = old < 0.05 && s >= TRUNC, appeared = old > TRUNC * 0.75 && s < 0.05;
          if (removed || appeared) {
            n = Math.max(n >> 1, Math.min(n, MIN_WEIGHT));
            this.color[i * 4 + 3] >>= 1;   // 前にあった物の色も信用しない
          }
          this.sdf[i] = old + (Math.min(s, TRUNC) - old) * q / (n + q); // 点数の重みを付けた平均
          this.weight[i] = Math.min(n + q, MAX_WEIGHT);
          touched = true;
        }
        if (touched) {
          this.markChanged(ix, iz);
          this.empty = false;
        }
      }
    }
  }

  // 位置(x,y,z)の値を周囲8マスから補間する。まだ観測していない場所なら null
  sample(x, y, z) {
    const fx = (x - this.min.x) / VOXEL - 0.5;
    const fy = (y - this.min.y) / VOXEL - 0.5;
    const fz = (z - this.min.z) / VOXEL - 0.5;
    const ix = Math.floor(fx), iy = Math.floor(fy), iz = Math.floor(fz);
    if (ix < 0 || iy < 0 || iz < 0 || ix >= NX - 1 || iy >= NY - 1 || iz >= NZ - 1) return null;
    const tx = fx - ix, ty = fy - iy, tz = fz - iz;
    let sum = 0, total = 0;
    for (let c = 0; c < 8; c++) {
      const cx = c & 1, cy = (c >> 1) & 1, cz = c >> 2;
      const i = ((ix + cx) * NZ + iz + cz) * NY + iy + cy;
      if (this.weight[i] < MIN_WEIGHT) continue;
      const k = (cx ? tx : 1 - tx) * (cy ? ty : 1 - ty) * (cz ? tz : 1 - tz);
      sum += this.sdf[i] * k;
      total += k;
    }
    return total > 0.5 ? sum / total : null;
  }

  // 位置(x,y,z)の色を周囲8マスから補間し、out[o]〜out[o+2] に入れる。色がなければ false
  colorAt(x, y, z, out, o) {
    const fx = (x - this.min.x) / VOXEL - 0.5, fy = (y - this.min.y) / VOXEL - 0.5, fz = (z - this.min.z) / VOXEL - 0.5;
    const ix = Math.floor(fx), iy = Math.floor(fy), iz = Math.floor(fz);
    if (ix < 0 || iy < 0 || iz < 0 || ix >= NX - 1 || iy >= NY - 1 || iz >= NZ - 1) return false;
    const tx = fx - ix, ty = fy - iy, tz = fz - iz;
    let r = 0, g = 0, b = 0, total = 0;
    for (let c = 0; c < 8; c++) {
      const cx = c & 1, cy = (c >> 1) & 1, cz = c >> 2;
      const i = (((ix + cx) * NZ + iz + cz) * NY + iy + cy) * 4;
      if (!this.color[i + 3]) continue;
      const k = (cx ? tx : 1 - tx) * (cy ? ty : 1 - ty) * (cz ? tz : 1 - tz) + 1e-3;
      r += this.color[i] * k; g += this.color[i + 1] * k; b += this.color[i + 2] * k;
      total += k;
    }
    if (!total) return false;
    out[o] = r / total; out[o + 1] = g / total; out[o + 2] = b / total;
    return true;
  }

  // 近くに表面があれば、そこまでの距離を返し、normal に表面の向きを入れる。なければ null
  surface(p, normal) {
    const s = this.sample(p.x, p.y, p.z);
    if (s === null || s > TRUNC * 0.9) return null;
    // 値が最も増える向き（勾配）が、表面から離れる向き
    const h = VOXEL;
    const g = (x, y, z) => this.sample(x, y, z) ?? s;
    normal.set(
      g(p.x + h, p.y, p.z) - g(p.x - h, p.y, p.z),
      g(p.x, p.y + h, p.z) - g(p.x, p.y - h, p.z),
      g(p.x, p.y, p.z + h) - g(p.x, p.y, p.z - h)).divideScalar(2 * h);
    const len = normal.length();
    if (len < 0.3) return null;
    normal.divideScalar(len);
    // 記録したのは視線方向の距離で、斜めから見た面では実際より長い。勾配の大きさで割ると補正できる
    return s / THREE.MathUtils.clamp(len, 0.7, 4);
  }

  // その場所が「空気だと観測済み」か
  isFree(x, y, z) {
    const s = this.sample(x, y, z);
    return s !== null && s > TRUNC * 0.9;
  }

  // 真下にある表面の高さ。見つからなければ null
  heightBelow(p, maxDrop = 1.6) {
    for (let y = p.y; y > p.y - maxDrop; y -= VOXEL * 0.8) {
      const s = this.sample(p.x, y, p.z);
      if (s !== null && s < 0.03) {
        const s2 = this.sample(p.x, y + 0.04, p.z) ?? s + 0.04;
        return y - s * 0.04 / Math.max(s2 - s, 0.01); // 値が0になる高さを直線で推定
      }
    }
    return null;
  }
}
