// 全体の進行：ARの開始と終了、床さがし、位置の固定、操作、毎フレームの更新
import * as THREE from 'three';
import { XREstimatedLight } from '../vendor/XREstimatedLight.js';
import { DepthCamera } from './depth.js';
import { RoomField } from './roomfield.js';
import { Balls } from './balls.js';
import { PhotoStore } from './photos.js';
import { ColorWriter } from './colors.js';
import { RoomOverlay } from './roommesh.js';
import { RoomViewer } from './viewer.js';
import { Stats } from './stats.js';

const $ = (id) => document.getElementById(id);
const hintText = $('hint').firstElementChild;

// ---- 描画の準備 ----
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.xr.enabled = true;
renderer.xr.setReferenceSpaceType('local');
renderer.domElement.hidden = true;
document.body.append(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, 1, 0.05, 20);

// 光：最初は仮の光。部屋の明るさが推定できたら差し替える
const defaultLight = new THREE.Group();
const sun = new THREE.DirectionalLight('#fff', 1.6);
sun.position.set(0.4, 1, 0.3);
defaultLight.add(new THREE.HemisphereLight('#fff', '#998877', 1.6), sun);
scene.add(defaultLight);
const roomLight = new XREstimatedLight(renderer, false);
roomLight.addEventListener('estimationstart', () => { scene.add(roomLight); scene.remove(defaultLight); });
roomLight.addEventListener('estimationend', () => { scene.remove(roomLight); scene.add(defaultLight); });

// ---- 主なデータ ----
const depth = new DepthCamera();
const field = new RoomField();
const root = new THREE.Group();         // 地図とボールの置き場。アンカーに合わせて動く
root.matrixAutoUpdate = false;
scene.add(root);
const balls = new Balls(root, depth, field);
const photos = new PhotoStore(renderer); // 地図に色を付けるための写真
const colors = new ColorWriter(field);   // 捨てる写真の色を地図に移す
photos.onDiscard = (photo, pixels) => colors.add(photo, pixels);
const overlay = new RoomOverlay(root, field, photos);
const viewer = new RoomViewer($('stage'));
const stats = new Stats();

const reticle = new THREE.Mesh(         // 床や机の上に出る輪の目印
  new THREE.RingGeometry(0.055, 0.07, 40).rotateX(-Math.PI / 2),
  depth.addOcclusion(new THREE.MeshBasicMaterial({ color: '#fff', depthTest: false, depthWrite: false })));
reticle.matrixAutoUpdate = false;
reticle.visible = false;
scene.add(reticle);

const depthView = depth.createDebugView();
scene.add(depthView);

let session = null;
let hitSource = null;
let started = false;                    // 最初の面が見つかり、遊べる状態か
let anchor = null;                      // 現実の位置に固定された基準点
let rootFromAnchor = null;              // アンカーから見た root の位置
let lastTime = 0;
let hitCount = 0;                       // 面が連続で見つかった回数
let lowCount = 0;                       // 今の床より低い面が連続で見つかった回数

// ---- 開始画面 ----
checkSupport();
async function checkSupport() {
  let problem = '';
  if (!window.isSecureContext) problem = 'https:// のURLで開いてください。';
  else if (!navigator.xr) problem = 'このブラウザはWebXRに対応していません。AndroidのChromeで開いてください。';
  else if (!await navigator.xr.isSessionSupported('immersive-ar').catch(() => false)) {
    problem = 'この端末ではARを開始できません。「Google Play開発者サービス（AR）」が入っているか確認してください。';
  }
  $('start').disabled = !!problem;
  $('start').textContent = problem ? 'ARを開始できません' : 'ARを開始';
  $('message').textContent = problem;
}

$('start').addEventListener('click', async () => {
  $('message').textContent = '';
  $('start').disabled = true;
  try {
    session = await navigator.xr.requestSession('immersive-ar', {
      requiredFeatures: ['hit-test', 'dom-overlay'],
      optionalFeatures: ['anchors', 'depth-sensing', 'plane-detection', 'light-estimation', 'camera-access'],
      domOverlay: { root: $('overlay') },
      depthSensing: {
        usagePreference: ['cpu-optimized'],                 // 当たり判定に使うのでJavaScriptで読める形式
        dataFormatPreference: ['luminance-alpha', 'float32'],
      },
    });
    session.addEventListener('end', onEnd);
    resetPlay();
    $('home').hidden = true;
    $('hud').hidden = false;
    renderer.domElement.hidden = false;
    await renderer.xr.setSession(session);
    const viewer = await session.requestReferenceSpace('viewer');
    hitSource = await session.requestHitTestSource({ space: viewer }); // 画面中央の先を調べる
    renderer.setAnimationLoop(onFrame);
  } catch (e) {
    console.error(e);
    $('message').textContent = `ARを開始できませんでした（${e.name}: ${e.message}）`;
    if (session) session.end().catch(() => {});
  }
  $('start').disabled = false;
});

function resetPlay() {
  started = false;
  anchor = rootFromAnchor = hitSource = null;
  lastTime = hitCount = lowCount = 0;
  balls.clear();
  balls.floorY = null;
  balls.planes = [];
  field.clear();
  photos.clear();
  colors.clear();
  overlay.clear();
  updateMapButton();
  stats.reset();
  stats.text = '';
  depth.reset();
  reticle.visible = false;
  setDepthView(false);
}

function onEnd() {                       // ARが終わったとき（失敗したときも）
  renderer.setAnimationLoop(null);
  session = null;
  hitSource = null;
  started = false;
  balls.clear();
  depth.reset();
  // 地図と写真は、次にARを始めるまで残す
  $('review').hidden = field.empty;
  $('home').hidden = false;
  $('hud').hidden = true;
  viewerLoop();                          // 3D画面を開いたまま終わったら、描画を引き継ぐ
  renderer.domElement.hidden = true;
}

// ---- 毎フレームの処理 ----
function onFrame(time, frame) {
  if (!frame || !session) return;
  if (viewer.isOpen || viewerBusy) {     // 3D画面の間は、ARの処理を止めて地図を固定する
    lastTime = 0;
    stats.reset();
    renderer.clear();
    viewer.render();
    return;
  }
  stats.begin(time);
  const dt = lastTime ? (time - lastTime) / 1000 : 0;
  lastTime = time;
  const space = renderer.xr.getReferenceSpace();
  const pose = frame.getViewerPose(space);

  if (pose) {
    const size = renderer.getDrawingBufferSize(new THREE.Vector2());
    stats.measure('距離', () => depth.update(frame, pose.views[0], size));
    updateAnchor(frame, space);
    updateHit(frame, space);
    if (started) {
      stats.measure('地図', () => field.integrate(depth, root.matrix));
      stats.measure('色', () => {
        photos.update(time, pose.views[0], depth, root.matrix);
        colors.update();
      });
      updatePlanes(frame, space);
    }
  } else {
    depth.reset();
    reticle.visible = false;
  }
  if (started) {
    stats.measure('ボール', () => balls.update(dt));
    stats.measure('重畳', () => overlay.update());
  }
  updateText(!!pose);
  stats.measure('描画', () => renderer.render(scene, camera));
  stats.end();
}

// 画面中央の先にある水平な面を調べる
function updateHit(frame, space) {
  const hit = hitSource && frame.getHitTestResults(hitSource)[0];
  const hitPose = hit?.getPose(space);
  reticle.visible = !!hitPose;
  if (!hitPose) { hitCount = lowCount = 0; return; }
  reticle.matrix.fromArray(hitPose.transform.matrix);
  reticle.matrixWorldNeedsUpdate = true;

  const e = reticle.matrix.elements;
  if (e[5] < 0.95) { hitCount = lowCount = 0; return; } // 面の向きが真上でなければ、床や机ではない
  const position = new THREE.Vector3(e[12], e[13], e[14]);

  if (!started) {
    if (++hitCount < 15) return;                 // 約0.5秒続けて見つかったら確定
    started = true;
    root.matrix.makeTranslation(position);
    root.updateMatrixWorld(true);
    balls.floorY = 0;
    hit.createAnchor?.().then((a) => { anchor = a; }).catch((err) => console.warn('アンカーなしで続行', err));
    return;
  }
  // より低い面が続けて見つかったら、そちらが本当の床
  const y = root.worldToLocal(position).y;
  lowCount = y < balls.floorY - 0.01 ? lowCount + 1 : 0;
  if (lowCount >= 10) { balls.floorY = y; lowCount = 0; }
}

// Chromeが見つけた水平な面を、地図の座標に直してボールの計算に渡す
function updatePlanes(frame, space) {
  if (!frame.detectedPlanes) return;
  const toRoot = root.matrixWorld.clone().invert();
  balls.planes = [];
  for (const plane of frame.detectedPlanes) {
    if (plane.orientation !== 'horizontal') continue;
    const pose = frame.getPose(plane.planeSpace, space);
    if (!pose) continue;
    const m = new THREE.Matrix4().fromArray(pose.transform.matrix).premultiply(toRoot);
    if (m.elements[5] < 0.95) continue;                            // 天井など、上向きでない面は除く
    balls.planes.push({
      y: m.elements[13],
      polygon: plane.polygon.map((q) => new THREE.Vector3(q.x, q.y, q.z).applyMatrix4(m)),
    });
  }
}

// 端末の位置推定は使ううちに少しずつ補正される。アンカーは補正後も現実の同じ場所を指すので、追従させる
function updateAnchor(frame, space) {
  if (!anchor || !frame.trackedAnchors?.has(anchor)) return;
  const pose = frame.getPose(anchor.anchorSpace, space);
  if (!pose) return;
  const world = new THREE.Matrix4().fromArray(pose.transform.matrix);
  if (!rootFromAnchor) { rootFromAnchor = world.invert().multiply(root.matrix); return; }
  world.multiply(rootFromAnchor);
  // 重力の向きがずれないよう、傾きを捨てて水平方向の回転だけ残す
  const e = world.elements;
  root.matrix.makeRotationY(Math.atan2(e[8], e[10])).setPosition(e[12], e[13], e[14]);
  root.updateMatrixWorld(true);
}

function updateText(tracking) {
  let hint = '';
  if (!tracking) hint = '位置を見失いました。ゆっくり周りを映してください';
  else if (!started) hint = 'スマホをゆっくり動かし、床や机を映してください';
  else if (!balls.count) hint = 'タップか、上にはじいてボールを投げる';
  if (hintText.textContent !== hint) hintText.textContent = hint;
  hintText.hidden = !hint;
  const status = (depth.ready ? '距離：取得中' : '距離：未取得（平らな面だけで跳ねます）')
    + (photos.available ? `｜写真 ${photos.list.length}枚` : started ? '｜写真：カメラ画像なし' : '')
    + `\n${stats.text}`;
  if ($('status').textContent !== status) $('status').textContent = status;
}

// ---- 操作 ----
$('overlay').addEventListener('beforexrselect', (e) => e.preventDefault());
let press = null;
$('hud').addEventListener('pointerdown', (e) => {
  if (e.target.closest('button')) return;
  press = { id: e.pointerId, y: e.clientY, time: e.timeStamp };
});
$('hud').addEventListener('pointercancel', () => { press = null; });
$('hud').addEventListener('pointerup', (e) => {
  if (!press || e.pointerId !== press.id) return;
  const seconds = Math.max((e.timeStamp - press.time) / 1000, 0.03);
  const flick = (press.y - e.clientY) / innerHeight / seconds;    // 1秒あたり画面何枚分はじいたか
  press = null;
  if (started) throwBall(e.clientX, e.clientY, THREE.MathUtils.clamp(2 + flick, 1.5, 6));
});

// 画面の(x,y)の方向へ、speed[m/s]で投げる
function throwBall(x, y, speed) {
  const eye = renderer.xr.getCamera().cameras[0];
  if (!eye) return;
  const from = new THREE.Vector3().setFromMatrixPosition(eye.matrixWorld);
  const dir = new THREE.Vector3(x / innerWidth * 2 - 1, 1 - y / innerHeight * 2, 0.5)
    .applyMatrix4(eye.projectionMatrixInverse).applyMatrix4(eye.matrixWorld).sub(from).normalize();
  from.addScaledVector(dir, 0.25);                                 // カメラの25cm先から出す
  dir.y += 0.15;                                                   // 少し上向きにして山なりにする
  const toRoot = root.matrixWorld.clone().invert();
  balls.add(from.applyMatrix4(toRoot), dir.transformDirection(toRoot).multiplyScalar(speed));
}

$('drop').addEventListener('click', () => {
  if (!started || !reticle.visible) return;
  const p = root.worldToLocal(new THREE.Vector3().setFromMatrixPosition(reticle.matrix));
  p.y += 0.4;                                                      // 目印の40cm上から落とす
  balls.add(p, new THREE.Vector3());
});
$('clear').addEventListener('click', () => balls.clear());
$('exit').addEventListener('click', () => session?.end());
$('depth').addEventListener('click', () => setDepthView(!depthView.visible));
function setDepthView(on) {
  depthView.visible = on;
  $('depth').setAttribute('aria-pressed', on);
}

// 地図の重ね表示を、切 → 形 → 写真 → 切 と切り替える
const MAP_MODES = { off: '切', shape: '形', photo: '写真の色' };
$('map').addEventListener('click', () => {
  const order = photos.list.length ? ['off', 'shape', 'photo'] : ['off', 'shape'];
  overlay.setMode(order[(order.indexOf(overlay.mode) + 1) % order.length]);
  updateMapButton();
});
function updateMapButton() {
  $('map').querySelector('b').textContent = MAP_MODES[overlay.mode];
  $('map').setAttribute('aria-pressed', overlay.mode !== 'off');
}

// ---- 記録した部屋の3D画面 ----
let viewerBusy = false;                 // モデルを作っている途中か
$('model').addEventListener('click', openViewer);
$('review').addEventListener('click', openViewer);

async function openViewer() {
  if (viewerBusy || viewer.isOpen) return;
  viewerBusy = true;
  $('viewer').hidden = false;
  $('info').textContent = '3Dモデルを作っています…';
  setToolsEnabled(false);
  try {
    await colors.finish();
    const info = await viewer.open(field, photos);
    $('info').textContent = info ?? 'まだ記録がありません。床や机を映してから開いてください';
    if (info) { setToolsEnabled(true); showViewerMode(viewer.mode); }
  } catch (e) {
    console.error(e);
    $('info').textContent = `3Dモデルを作れませんでした（${e.message}）`;
  }
  viewerBusy = false;
  viewerLoop();
}

// ARの外では、自分で繰り返し描く。AR中は onFrame から描く
function viewerLoop() {
  if (!viewer.isOpen || session) return;
  viewer.render();
  requestAnimationFrame(viewerLoop);
}

function setToolsEnabled(on) {
  for (const b of $('tools').children) if (b.id !== 'close') b.disabled = !on;
}

function showViewerMode(mode) {
  viewer.setMode(mode);
  for (const b of $('tools').querySelectorAll('[data-mode]')) {
    b.setAttribute('aria-pressed', b.dataset.mode === mode);
    if (b.dataset.mode === 'photo') b.disabled = !viewer.hasPhoto;
  }
}
$('tools').addEventListener('click', (e) => {
  const mode = e.target.closest('[data-mode]')?.dataset.mode;
  if (mode) showViewerMode(mode);
});

$('close').addEventListener('click', () => {
  if (viewerBusy) return;
  viewer.close();
  $('viewer').hidden = true;
});

$('save').addEventListener('click', async () => {
  const info = $('info').textContent;
  setToolsEnabled(false);
  $('info').textContent = 'ファイルを作っています…';
  try {
    if (session) await session.end();   // ファイルの保存はAR中にはできないことがあるので、先に終了する
    const blob = await viewer.exportGlb();
    const t = new Date(), two = (n) => String(n).padStart(2, '0');
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = `room-${t.getFullYear()}${two(t.getMonth() + 1)}${two(t.getDate())}-${two(t.getHours())}${two(t.getMinutes())}.glb`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 60000);
    $('info').textContent = `${info}\n保存しました：${link.download}（${(blob.size / 1e6).toFixed(1)}MB）`;
  } catch (e) {
    console.error(e);
    $('info').textContent = `${info}\n保存できませんでした（${e.message}）`;
  }
  setToolsEnabled(true);
  showViewerMode(viewer.mode);
});

// ?debug を付けて開いたときだけ、内部の状態をコンソールから見られるようにする
if (new URLSearchParams(location.search).has('debug')) window.mr = { photos, colors, overlay, viewer, stats, balls, field, depth, root, scene, renderer };
