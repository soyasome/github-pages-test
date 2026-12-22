// 距離画像（カメラから現実の物までの距離を並べた小さな画像）を扱う。
//  - 毎フレーム WebXR から受け取り、メートル単位の配列とGPU用テクスチャにする
//  - CGの材質に「現実の物より奥なら消す」処理を足す
import * as THREE from 'three';

export const FULL_QUALITY = 16; // 一番良い測定の点数。1m以内を正面から測ったとき
const LOW_QUALITY = 1;          // 一番悪い測定の点数。0にすると、遠くの場所がいつまでも記録されない
const SPAN = 3;                 // 面の傾きを調べるとき、何画素離れた所と比べるか。近すぎるとノイズを傾きと間違える
const NO_DATA = 100; // 距離が取れなかった画素の代用値[m]。十分遠い値なのでCGは隠れない

export class DepthCamera {
  constructor() {
    this.ready = false;
    this.width = 0;
    this.height = 0;
    this.meters = null;                      // 距離[m]の配列（行ごと）。0はデータなし
    this.quality = null;                     // 各画素の測定の良さ（LOW_QUALITY〜FULL_QUALITY）
    this.depthFromClip = new THREE.Matrix4(); // クリップ座標 → 距離画像の座標(0〜1)
    this.viewProjection = new THREE.Matrix4();
    this.uniforms = {                        // 全材質で共有するシェーダー変数
      uDepthTex: { value: null },
      uDepthFromScreen: { value: new THREE.Matrix3() },
      uResolution: { value: new THREE.Vector2(1, 1) },
      uDepthOn: { value: 0 },
    };
  }

  reset() {
    this.ready = false;
    this.uniforms.uDepthOn.value = 0;
  }

  // frame: XRFrame, view: XRView, viewport: 描画先の大きさ
  update(frame, view, viewport) {
    let info = null;
    try { info = frame.getDepthInformation?.(view); } catch { /* 起動直後などは取れない */ }
    if (!info) { this.reset(); return; }

    const { width, height } = info;
    if (!this.meters || width !== this.width || height !== this.height) this.#allocate(width, height);

    // Android版Chromeは16bit整数(mm)で返す。rawValueToMeters を掛けると[m]になる
    const n = width * height;
    const raw = info.data.byteLength === n * 4 ? new Float32Array(info.data) : new Uint16Array(info.data);
    const scale = info.rawValueToMeters;
    const texels = this.texture.image.data;
    for (let i = 0; i < n; i++) {
      const m = raw[i] * scale;
      this.meters[i] = m;
      texels[i] = m > 0 ? m : NO_DATA;
    }
    this.texture.needsUpdate = true;

    // 距離画像はセンサーの向き（横長）のままなので、画面座標との対応を行列で受け取る。
    // 画面座標は左上が原点。クリップ座標は中央が原点で上向きなので、先に変換する。
    const D = new THREE.Matrix4().fromArray(info.normDepthBufferFromNormView.matrix);
    const screenFromClip = new THREE.Matrix4().set(
      0.5, 0, 0, 0.5,
      0, -0.5, 0, 0.5,
      0, 0, 0, 0,
      0, 0, 0, 1);
    this.depthFromClip.multiplyMatrices(D, screenFromClip);
    this.viewProjection
      .fromArray(view.projectionMatrix)
      .multiply(new THREE.Matrix4().fromArray(view.transform.inverse.matrix));

    this.#updateQuality(view.projectionMatrix);

    // シェーダーの gl_FragCoord は左下が原点なので、上下を反転してから D を掛ける
    const e = D.elements;
    this.uniforms.uDepthFromScreen.value.set(
      e[0], -e[4], e[12] + e[4],
      e[1], -e[5], e[13] + e[5],
      0, 0, 1);
    this.uniforms.uResolution.value.set(viewport.width, viewport.height);
    this.uniforms.uDepthOn.value = 1;
    this.ready = true;
  }

  // 各画素の測定がどれだけ信用できるかを点数にする。近いほど、面を正面から見ているほど高い
  #updateQuality(P) {
    const { width, height, meters, quality } = this;
    // 視線の傾き(x, y) → 距離画像の座標(u, v) の関係 u = a*x + b*y + c, v = d*x + e*y + f を求める
    const m = this.depthFromClip.elements;
    const a = m[0] * P[0], b = m[4] * P[5], c = m[12] - m[0] * P[8] - m[4] * P[9];
    const d = m[1] * P[0], e = m[5] * P[5], f = m[13] - m[1] * P[8] - m[5] * P[9];
    const det = a * e - b * d;
    const ku = width / (2 * SPAN), kv = height / (2 * SPAN);
    for (let row = 0, i = 0; row < height; row++) for (let col = 0; col < width; col++, i++) {
      quality[i] = LOW_QUALITY;
      const z = meters[i];
      if (!(z > 0) || col < SPAN || row < SPAN || col >= width - SPAN || row >= height - SPAN) continue;
      const l = meters[i - SPAN], r = meters[i + SPAN], t = meters[i - SPAN * width], o = meters[i + SPAN * width];
      if (!(l > 0 && r > 0 && t > 0 && o > 0)) continue;
      // 平面では「距離の逆数」が画像の中で直線的に変わる。その変化の速さから面の向きが分かる
      const gu = (1 / r - 1 / l) * ku, gv = (1 / o - 1 / t) * kv;
      const nx = gu * a + gv * d, ny = gu * b + gv * e;
      const u = (col + 0.5) / width - c, v = (row + 0.5) / height - f;
      const x = (u * e - v * b) / det, y = (v * a - u * d) / det;
      const nz = nx * x + ny * y - 1 / z;
      // facing: 1 = 正面から、0 = 真横から見ている。物の輪郭も傾いて見えるので低くなる
      const facing = 1 / (z * Math.sqrt((nx * nx + ny * ny + nz * nz) * (x * x + y * y + 1)));
      const near = Math.min(1, 1 / (z * z)); // 誤差は遠いほど急に増えるので、距離の2乗で下げる
      quality[i] = Math.max(LOW_QUALITY, Math.round(FULL_QUALITY * near * facing));
    }
  }

  #allocate(width, height) {
    this.width = width;
    this.height = height;
    this.meters = new Float32Array(width * height);
    this.quality = new Uint8Array(width * height);
    this.texture?.dispose();
    this.texture = new THREE.DataTexture(
      new Float32Array(width * height), width, height, THREE.RedFormat, THREE.FloatType);
    this.texture.internalFormat = 'R16F';    // 16bit小数なら、どの端末でも滑らかに補間できる
    this.texture.minFilter = this.texture.magFilter = THREE.LinearFilter;
    this.uniforms.uDepthTex.value = this.texture;
  }

  // 材質に「現実の物に隠れる」処理を足す
  addOcclusion(material) {
    material.transparent = true;
    material.onBeforeCompile = (shader) => {
      Object.assign(shader.uniforms, this.uniforms);
      shader.fragmentShader = `
        uniform sampler2D uDepthTex;
        uniform mat3 uDepthFromScreen;
        uniform vec2 uResolution;
        uniform float uDepthOn;
      ` + shader.fragmentShader.replace('#include <dithering_fragment>', `
        #include <dithering_fragment>
        if (uDepthOn > 0.5) {
          vec2 depthUv = (uDepthFromScreen * vec3(gl_FragCoord.xy / uResolution, 1.0)).xy;
          float realDepth = texture2D(uDepthTex, depthUv).r;
          float cgDepth = 1.0 / gl_FragCoord.w;          // カメラからこの画素のCGまでの距離[m]
          float margin = 0.03 + 0.02 * cgDepth;          // 距離の誤差で消えないための余裕
          float soft = 0.02 + 0.01 * cgDepth;            // 境目をぼかす幅
          gl_FragColor.a *= smoothstep(0.0, 1.0, (realDepth - cgDepth + margin) / soft);
          if (gl_FragColor.a < 0.01) discard;
        }
      `);
    };
    return material;
  }

  // 距離画像を色で重ねる確認用の板（近い=赤、遠い=青）
  createDebugView() {
    const mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(2, 2),
      new THREE.ShaderMaterial({
        uniforms: this.uniforms,
        transparent: true, depthTest: false, depthWrite: false,
        vertexShader: 'void main(){ gl_Position = vec4(position.xy, 0.0, 1.0); }',
        fragmentShader: `
          uniform sampler2D uDepthTex; uniform mat3 uDepthFromScreen;
          uniform vec2 uResolution; uniform float uDepthOn;
          void main(){
            if (uDepthOn < 0.5) discard;
            float d = texture2D(uDepthTex, (uDepthFromScreen * vec3(gl_FragCoord.xy / uResolution, 1.0)).xy).r;
            if (d > 50.0) discard;
            float t = clamp(d / 4.0, 0.0, 1.0) * 0.7;
            vec3 c = clamp(abs(fract(t + vec3(0.0, 2.0, 1.0) / 3.0) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
            float line = smoothstep(0.92, 1.0, fract(d * 5.0));   // 20cmごとの等距離線
            gl_FragColor = vec4(mix(c, vec3(1.0), line), 0.55);
          }`,
      }));
    mesh.frustumCulled = false;
    mesh.renderOrder = -1;
    mesh.visible = false;
    return mesh;
  }
}
