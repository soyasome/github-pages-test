// 処理時間とfpsの計測。0.5秒ごとの平均を文字列にする。
// 測るのはJavaScriptの計算時間だけで、GPUが絵を描く時間は含まない。
export class Stats {
  constructor() {
    this.text = '';
    this.reset();
  }

  reset() {
    this.sums = new Map();   // 処理の名前 → 合計時間[ms]
    this.frames = 0;
    this.total = 0;
    this.since = 0;
  }

  // 1フレームの始まりと終わりに呼ぶ
  begin(time) {
    if (!this.since) this.since = time;
    if (time - this.since >= 500) {
      const parts = [...this.sums].map(([name, ms]) => `${name} ${(ms / this.frames).toFixed(1)}`);
      this.fps = this.frames * 1000 / (time - this.since);
      this.text = `${this.fps.toFixed(0)} fps｜計算 ${(this.total / this.frames).toFixed(1)}ms\n${parts.join(' ')}`;
      this.reset();
      this.since = time;
    }
    this.start = performance.now();
  }

  end() {
    this.total += performance.now() - this.start;
    this.frames++;
  }

  // 処理 fn にかかった時間を name の合計に足す
  measure(name, fn) {
    const t = performance.now();
    fn();
    this.sums.set(name, (this.sums.get(name) ?? 0) + performance.now() - t);
  }
}
