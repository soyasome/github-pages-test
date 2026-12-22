// 写真の色を立体地図に移す係。写真は31枚で入れ替わるので、捨てる直前にその色を地図のマスへ書き写す。
// 5cmごとの粗い色になるが、写真がなくなっても残る。
const REACH = 1.5;        // 表面から何マス以内を塗るか。表面のすぐ裏と表のマスに色があれば、間を補間できる
const MAX_COLOR = 64;     // 色の信頼度の上限。大きいほど、後から見た色に変わりにくい
const COLUMNS = 16;       // 1フレームで塗る範囲（x方向のマスの数）。全体は16フレームで終わる

export class ColorWriter {
  constructor(field) {
    this.field = field;
    this.clear();
  }

  clear() {
    this.jobs = [];                   // 塗る順番を待つ写真
    this.column = 0;                  // 先頭の写真をどこまで塗ったか
    this.waiting = new Set();         // GPUからの読み出し待ち
  }

  // photo: 撮影時の位置や距離画像、pixels: 縮小した写真が届く約束（Promise）
  add(photo, pixels) {
    const waiting = this.waiting;     // clear() の後に届いた古い写真は、古い Set に入っているので無視できる
    const task = pixels.then((image) => {
      if (waiting === this.waiting) this.jobs.push({ photo, image });
    }).catch((e) => console.warn('写真の色を読み出せませんでした', e)).finally(() => waiting.delete(task));
    waiting.add(task);
  }

  // 毎フレーム呼ぶ。先頭の写真の1/16を塗る
  update() {
    const job = this.jobs[0];
    if (!job) return;
    const end = Math.min(this.column + COLUMNS, this.field.nx);
    this.#paint(job, this.column, end);
    this.column = end;
    if (end === this.field.nx) { this.jobs.shift(); this.column = 0; }
  }

  // 残りを全部塗り終える（3Dモデルを作る前に呼ぶ）
  async finish() {
    await Promise.all(this.waiting);
    while (this.jobs.length) this.update();
  }

  #paint({ photo, image }, x0, x1) {
    const f = this.field, { nx: NX, ny: NY, nz: NZ, voxel, min, sdf, weight, color, minWeight } = f;
    const SX = NY * NZ, SZ = NY, reach = REACH * voxel;
    const c = photo.position;
    for (let x = Math.max(x0, 1); x < Math.min(x1, NX - 1); x++) {
      const px = min.x + (x + 0.5) * voxel;
      if (Math.abs(px - c.x) > f.maxRange) continue;
      for (let z = 1; z < NZ - 1; z++) {
        const pz = min.z + (z + 0.5) * voxel;
        if (Math.abs(pz - c.z) > f.maxRange) continue;
        let touched = false;
        for (let y = 1, i = x * SX + z * SZ + 1; y < NY - 1; y++, i++) {
          const s = sdf[i];
          if (s > reach || s < -reach || weight[i] < minWeight) continue;
          // マスの中心から、一番近い表面の点へずらす。中心のままだと、斜めから見たとき隣の色を拾う
          let gx = sdf[i + SX] - sdf[i - SX], gy = sdf[i + 1] - sdf[i - 1], gz = sdf[i + SZ] - sdf[i - SZ];
          const g2 = gx * gx + gy * gy + gz * gz;
          if (g2 < 1e-6) continue;
          const k = s * 2 * voxel / g2;
          const seen = photo.look(px - gx * k, min.y + (y + 0.5) * voxel - gy * k, pz - gz * k);
          if (!seen) continue;
          const p = (Math.floor(seen.v * image.height) * image.width + Math.floor(seen.u * image.width)) * 4;
          const o = i * 4, q = seen.quality, n = color[o + 3], t = q / (n + q); // 形と同じく、良い測定ほど重い平均
          for (let a = 0; a < 3; a++) color[o + a] = Math.round(color[o + a] + (image.data[p + a] - color[o + a]) * t);
          color[o + 3] = Math.min(n + q, MAX_COLOR);
          touched = true;
        }
        if (touched) f.markChanged(x, z);
      }
    }
  }
}
