// 記録した部屋を、指で回して見る3D画面。GLB（3Dモデルの標準的なファイル形式）で保存もできる。
// ARの描画とは別のcanvasを使うので、AR中でも終了後でも開ける。
import * as THREE from 'three';
import { OrbitControls } from '../vendor/OrbitControls.js';
import { extractAll, toGeometry } from './roommesh.js';

export class RoomViewer {
  constructor(container) {
    this.container = container;      // canvasを入れる要素
    this.isOpen = false;
    this.mesh = null;
    this.mode = 'photo';
  }

  // 地図から3Dモデルを作って表示する。戻り値は説明文。記録がなければ null
  async open(field, photos) {
    const data = await extractAll(field, photos);
    if (!data) return null;
    this.#prepare();
    this.#disposeModel();

    const atlas = photos.toCanvas();
    if (atlas) for (let i = 1; i < data.uv.length; i += 2) data.uv[i] *= atlas.vScale;
    const geometry = toGeometry(data);
    if (!atlas) geometry.deleteAttribute('color'); // 写真が1枚もなければ、色の情報はない
    let texture = null;
    if (atlas) {
      texture = new THREE.CanvasTexture(atlas.canvas);
      texture.flipY = false;         // 縦の向きをGLBの決まりに合わせてある
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.minFilter = THREE.LinearFilter;  // 縮小版を作ると、隣の写真の色が混ざるため
      texture.generateMipmaps = false;
      texture.userData.mimeType = 'image/jpeg';
    }
    this.materials = {
      photo: texture ? new THREE.MeshBasicMaterial({ map: texture, vertexColors: true }) : null,
      shape: new THREE.MeshLambertMaterial({ color: '#d9d4c8' }),
      wire: new THREE.MeshBasicMaterial({ color: '#7fd0ff', wireframe: true }),
    };
    this.mesh = new THREE.Mesh(geometry, this.materials.shape);
    this.mesh.name = 'room';
    this.scene.add(this.mesh);
    this.setMode(texture ? 'photo' : 'shape');

    // 部屋の全体が入る位置から、斜めに見下ろす
    geometry.computeBoundingBox();
    const size = geometry.boundingBox.getSize(new THREE.Vector3());
    const center = geometry.boundingBox.getCenter(new THREE.Vector3());
    const distance = Math.max(size.length(), 0.5) * 1.1;
    this.controls.target.copy(center);
    this.camera.position.copy(center).add(new THREE.Vector3(0.5, 0.9, 1).normalize().multiplyScalar(distance));
    this.controls.update();
    this.isOpen = true;
    return `${size.x.toFixed(1)} × ${size.z.toFixed(1)} m・高さ ${size.y.toFixed(1)} m\n`
      + `${(data.index.length / 3).toLocaleString()} 面・写真 ${photos.list.length} 枚`;
  }

  get hasPhoto() { return !!this.materials?.photo; }

  setMode(mode) {
    this.mode = mode;
    if (this.mesh) this.mesh.material = this.materials[mode];
  }

  close() {
    this.isOpen = false;
    this.#disposeModel();
  }

  render() {
    const { clientWidth: w, clientHeight: h } = this.container;
    if (!this.isOpen || !w || !h) return;
    if (this.width !== w || this.height !== h) {
      this.width = w;
      this.height = h;
      this.renderer.setSize(w, h);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  // GLBファイルの中身を作る。表示の切り替えに関係なく、写真があれば写真付きで出す
  async exportGlb() {
    const { GLTFExporter } = await import('../vendor/GLTFExporter.js');
    const mesh = new THREE.Mesh(this.mesh.geometry, this.materials.photo ?? new THREE.MeshStandardMaterial({ color: '#d9d4c8' }));
    mesh.name = 'room';
    const buffer = await new GLTFExporter().parseAsync(mesh, { binary: true });
    return new Blob([buffer], { type: 'model/gltf-binary' });
  }

  #prepare() {
    if (this.renderer) return;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.container.append(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#1c2430');
    const sun = new THREE.DirectionalLight('#fff', 2);
    sun.position.set(0.5, 1, 0.8);
    this.scene.add(new THREE.HemisphereLight('#fff', '#556', 1.5), sun);
    this.camera = new THREE.PerspectiveCamera(50, 1, 0.05, 100);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
  }

  #disposeModel() {
    if (!this.mesh) return;
    this.scene.remove(this.mesh);
    this.mesh.geometry.dispose();
    this.materials.photo?.map.dispose();
    for (const m of Object.values(this.materials)) m?.dispose();
    this.mesh = null;
  }
}
