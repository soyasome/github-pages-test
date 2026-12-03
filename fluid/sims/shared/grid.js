// 一様格子による近傍探索（粒子法で共用）。
//
// 1 辺 cellSize のマスに粒子を振り分け（計数ソート）、周囲のマスだけを調べて
// 距離 radius 未満の粒子を集める。radius / cellSize = k のとき、調べるのは (2k+1) × (2k+1) マス。
//
// マスの大きさ: 小さいほど無駄な候補（円の外の粒子）が減るが、調べる行が増える。
// 1 行分のマスは並びの上で連続しているので 1 行を 1 回で読める。実測では radius / 2 が最も速い
// （radius と同じ大きさより 15〜30% 速い。radius / 3 では行が増えて逆に遅くなる）。
//
// reorder に配列を渡すと、それらを「マス順」に並べ替えてから近傍を集める。空間的に近い粒子が
// メモリ上でも近くに並ぶので、近傍ループでキャッシュに当たりやすくなる（粒子が多いほど効く）。
// 位置の配列 xs, ys も必ず reorder に含めること。
//
// 結果は「粒子ごとの開始位置」と「近傍の番号を並べた配列」の 2 つで持つ:
//   粒子 i の近傍は list[start[i]] 〜 list[start[i + 1] − 1]（自分自身は含まない）

export class NeighborGrid {
    constructor(cellSize) {
        this.cellSize = cellSize;
        this.cols = 0;
        this.rows = 0;
        this.cellStart = new Int32Array(1);
        this.cursor = new Int32Array(1);
        this.cellX = new Int32Array(0);
        this.cellY = new Int32Array(0);
        this.sorted = new Int32Array(0);     // マス順に並べた粒子の番号
        this.tmpInt = new Int32Array(0);
        this.tmpFloat = new Float32Array(0);
        this.start = new Int32Array(1);
        this.list = new Int32Array(1024);
    }

    build(xs, ys, n, width, height, radius, reorder = null) {
        const cs = this.cellSize;
        const cols = Math.max(1, Math.ceil(width / cs));
        const rows = Math.max(1, Math.ceil(height / cs));
        const cells = cols * rows;
        if (this.cellStart.length < cells + 1) {
            this.cellStart = new Int32Array(cells + 1);
            this.cursor = new Int32Array(cells + 1);
        }
        if (this.sorted.length < n) {
            this.cellX = new Int32Array(n);
            this.cellY = new Int32Array(n);
            this.sorted = new Int32Array(n);
            this.tmpInt = new Int32Array(n);
            this.tmpFloat = new Float32Array(n);
            this.start = new Int32Array(n + 1);
        }
        this.cols = cols;
        this.rows = rows;
        const { cellStart, cursor, cellX, cellY, sorted } = this;

        // マスごとの粒子数を数え、累積和で各マスの開始位置にする
        cellStart.fill(0, 0, cells + 1);
        for (let i = 0; i < n; i++) {
            let cx = Math.floor(xs[i] / cs), cy = Math.floor(ys[i] / cs);
            cx = cx < 0 ? 0 : cx >= cols ? cols - 1 : cx;
            cy = cy < 0 ? 0 : cy >= rows ? rows - 1 : cy;
            cellX[i] = cx;
            cellY[i] = cy;
            cellStart[cy * cols + cx + 1]++;
        }
        for (let c = 0; c < cells; c++) cellStart[c + 1] += cellStart[c];
        cursor.set(cellStart.subarray(0, cells));
        for (let i = 0; i < n; i++) sorted[cursor[cellY[i] * cols + cellX[i]]++] = i;

        if (reorder) this.applyOrder(n, reorder);

        // 周囲 (2k+1) × (2k+1) マスから近傍を集める
        const k = Math.ceil(radius / cs);
        const r2 = radius * radius;
        const start = this.start;
        let list = this.list;
        let m = 0;
        for (let i = 0; i < n; i++) {
            start[i] = m;
            const xi = xs[i], yi = ys[i];
            const cx = cellX[i], cy = cellY[i];
            const y0 = cy > k ? cy - k : 0, y1 = cy + k < rows ? cy + k : rows - 1;
            const x0 = cx > k ? cx - k : 0, x1 = cx + k < cols ? cx + k : cols - 1;
            for (let gy = y0; gy <= y1; gy++) {
                const rowBase = gy * cols;
                const s0 = cellStart[rowBase + x0], s1 = cellStart[rowBase + x1 + 1];
                for (let s = s0; s < s1; s++) {
                    const j = sorted[s];
                    if (j === i) continue;
                    const dx = xi - xs[j], dy = yi - ys[j];
                    if (dx * dx + dy * dy >= r2) continue;
                    if (m >= list.length) {
                        const grown = new Int32Array(list.length * 2);
                        grown.set(list);
                        list = this.list = grown;
                    }
                    list[m++] = j;
                }
            }
        }
        start[n] = m;
        return m;
    }

    // 渡された配列をマス順に並べ替える。以後、粒子 i はマス順で i 番目になる
    applyOrder(n, arrays) {
        const { sorted, cellX, cellY, tmpInt, tmpFloat } = this;
        for (const a of arrays) {
            for (let i = 0; i < n; i++) tmpFloat[i] = a[sorted[i]];
            a.set(tmpFloat.subarray(0, n));
        }
        for (let i = 0; i < n; i++) tmpInt[i] = cellX[sorted[i]];
        cellX.set(tmpInt.subarray(0, n));
        for (let i = 0; i < n; i++) tmpInt[i] = cellY[sorted[i]];
        cellY.set(tmpInt.subarray(0, n));
        for (let i = 0; i < n; i++) sorted[i] = i;
    }
}
