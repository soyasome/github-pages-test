# My Digital Laboratory

GitHub Pages で公開している、制作物・実験用ページの置き場です。ビルド不要の静的 HTML のみで構成されています。

## ページ一覧

| ファイル | 内容 |
|---|---|
| [`index.html`](index.html) | トップページ（各ページへのリンク集） |
| [`page_opencvjs_demo.html`](page_opencvjs_demo.html) | OpenCV.js によるカメラ映像のリアルタイム画像処理（オリジナル / カートゥーン / グレースケール / 2値化 / Canny エッジ抽出） |
| [`page_text_processer.html`](page_text_processer.html) | テキスト加工ツール（文字数・行数カウント、連番付与、行ソート、置換、行頭・行末への付与、改行⇔文字列変換） |
| [`page_text_diff.html`](page_text_diff.html) | テキスト差分比較（行 / 単語 / 文字単位、左右に並べる / まとめて表示、空白・大文字小文字・全角半角・空行の無視、変更箇所へのジャンプ、diff -u 形式でコピー、ファイルのドラッグ＆ドロップ） |
| [`page_sensor_viewer.html`](page_sensor_viewer.html) | スマホのセンサー情報ビューア（傾き・方位・加速度・ジャイロ・位置情報・マイク音量・タッチ・端末情報・バイブ） |
| [`page_fluid.html`](page_fluid.html) | 液体シミュレーション（① 波紋 / ④ PBF / ⑥ MLS-MPM（WebGPU）。案を切り替えて表示。本体は `fluid/` 以下） |
| [`page_mr_ball.html`](page_mr_ball.html) | MRボール転がし（WebXR）。本物の床や机でボールが跳ね、物の裏に隠れる。部屋の形を写真の色付きで記録し、3D 表示・GLB 保存もできる。Android の Chrome 用。本体は [`mr-ball/`](mr-ball/README.md) 以下 |
| `opencv.js` | OpenCV.js 本体（CDN ではなく同梱して読み込み） |

## ローカルでの確認

カメラ・マイク・センサーは `file://` や HTTP では動作しない場合があるため、簡易サーバー経由で開いてください。液体シミュレーションは ES Modules を使うため、`file://` では動きません。

```sh
python3 -m http.server 8000
# → http://localhost:8000/ を開く
```

## ページの追加方法

1. `page_xxx.html` を作成する（先頭に `<a href="index.html">← トップへ戻る</a>` を置く）
2. `index.html` の `<ul class="menu-list">` に `<li class="menu-item">` を追加する

## センサー情報ビューアの注意点

- iPhone では「センサーを開始」をタップしたときに傾き・加速度の許可ダイアログが出ます。
- 位置情報・マイクはカードごとのボタンで開始します（それぞれ許可が必要）。
- バッテリー・通信情報・バイブ・絶対方位は主に Android の Chrome で利用できます。
- 実機で試すときは GitHub Pages（HTTPS）の URL を開いてください。

## 液体シミュレーションの構成

`page_fluid.html` が入口で、共通部分と各シミュレーションを `fluid/` に分けています。

| ファイル | 役割 |
|---|---|
| `fluid/host.js` | 読み込み・切り替え、canvas の管理、描画ループ、一時停止・リセット |
| `fluid/input.js` | タッチ・マウス、傾き（重力の向き）、シェイク、矢印キー |
| `fluid/ui.js` | `params` の定義からパラメータ操作パネルを自動生成 |
| `fluid/camera.js` | カメラ映像を格子サイズの RGBA として取り出す（背面 / 前面、前面は左右反転） |
| `fluid/sims/registry.js` | シミュレーションの一覧 |
| `fluid/sims/ripple.js` | ① 波紋（2 次元の波動方程式）。背景はタイル / カメラ映像 |
| `fluid/sims/pbf.js` | ④ PBF の入力（傾き・指・シェイク）と描画 |
| `fluid/sims/pbf-solver.js` | ④ PBF の計算本体（DOM に依存しないので Node.js でも動く） |
| `fluid/sims/shared/grid.js` | 一様格子による近傍探索（粒子法で共用）。マスの大きさは影響半径の半分、粒子をマス順に並べ替えてキャッシュに乗せる |
| `fluid/sims/shared/kernels.js` | 2 次元の SPH カーネル関数（粒子法で共用） |
| `fluid/sims/mpm2d.js` | ⑥ MLS-MPM 2D（WebGPU）。バッファの用意、入力の受け渡し、計算と描画の呼び出し |
| `fluid/sims/mpm2d.wgsl.js` | ⑥ の WGSL シェーダ（計算 3 パス：粒子→格子、格子の更新、格子→粒子 / 描画：粒子、液体（にじみの足し込み → 水面の合成）） |
| `fluid/gpu/device.js` | WebGPU の対応確認、デバイスの作成・破棄、canvas の設定（GPU を使う案で共用） |
| `fluid/gpu/compute.js` | バッファ・バインドグループ・コンピュートパイプライン作成の補助（GPU を使う案で共用） |

新しいシミュレーションを追加するには:

1. `fluid/sims/xxx.js` を作り、`description` / `context` / `inputs` / `params` / `create()` を持つオブジェクトを `export default` する（形は `fluid/host.js` 冒頭のコメントと `ripple.js` を参照）
2. `fluid/sims/registry.js` の `SIMS` に 1 行追加する

`page_fluid.html#ripple` のように、URL の `#` で表示するシミュレーションを指定できます。
