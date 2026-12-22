// 距離画像（カメラから現実の物までの距離を並べた小さな画像）を扱う。
//  - 毎フレーム WebXR から受け取り、メートル単位の配列とGPU用テクスチャにする
//  - CGの材質に「現実の物より奥なら消す」処理を足す
import * as THREE from 'three';

const NO_DATA = 100; // 距離が取れなかった画素の代用値[m]。十分遠い値なのでCGは隠れない

export class DepthCamera {
  constructor() {
    this.ready = false;
    this.width = 0;
    this.height = 0;
    this.meters = null;                      // 距離[m]の配列（行ごと）。0はデータなし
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

  #allocate(width, height) {
    this.width = width;
    this.height = height;
    this.meters = new Float32Array(width * height);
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
