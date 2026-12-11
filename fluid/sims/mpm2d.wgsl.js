// 案6a: 2D MLS-MPM のシェーダー（WGSL）。
//
// 単位: 格子 1 マス = 1。粒子の質量は 1、静止時は 1 マスに 4 粒子（基準密度 4）。座標は y が下向き。
// 1 ステップ = 3 パス:
//   p2g        粒子 → 格子: 質量と運動量（APIC の回転成分 C、圧力・粘性の力を含む）を周囲 3×3 マスに配る
//   gridUpdate 格子の速度 = 運動量 / 質量。重力・指・衝撃・壁を適用し、次のステップ用に 0 に戻す
//   g2p        格子 → 粒子: 速度・C・密度を集め、粒子を動かす
//
// WGSL には浮動小数点の atomicAdd がないため、格子への足し込みは FIXED 倍した整数（固定小数点）で行う。
// 1 マスの質量は 4〜20、運動量は ±100 程度なので、FIXED = 1e6 でも i32 の範囲（約 ±2147）に十分収まる。

export const WORKGROUP = 64;
export const FIXED = 1e6;

const common = /* wgsl */ `
struct Params {
    gridSize: vec2f,
    gravity: vec2f,
    pointerPos: vec2f,
    pointerVel: vec2f,
    impulse: vec2f,
    dt: f32,
    stiffness: f32,
    restDensity: f32,
    viscosity: f32,
    pointerRadius: f32,
    pointerMode: f32,      // 0: なし, 1: かき混ぜる, 2: 押しのける
    numParticles: u32,
    vMax: f32,
}

struct Particle {
    pos: vec2f,
    vel: vec2f,
    C: mat2x2f,
}

const FIXED: f32 = ${FIXED};
const MASS: f32 = 1.0;
const VOLUME_FLOOR: f32 = 0.5;
const DENSITY_RELAX: f32 = 0.05;   // 格子の密度へ寄せる割合（1 ステップあたり）

fn toFixed(v: f32) -> i32 { return i32(round(v * FIXED)); }
fn fromFixed(v: i32) -> f32 { return f32(v) / FIXED; }

// 2 次の B スプラインの重み（粒子の位置から見た周囲 3 マス分、x と y それぞれ）
fn bsplineWeights(pos: vec2f) -> array<vec2f, 3> {
    let d = pos - floor(pos) - 0.5;
    return array<vec2f, 3>(
        0.5 * (0.5 - d) * (0.5 - d),
        0.75 - d * d,
        0.5 * (0.5 + d) * (0.5 + d),
    );
}
`;

export const computeShader = /* wgsl */ `
${common}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> grid: array<atomic<i32>>;   // マスごとに 質量, 運動量 x, 運動量 y
@group(0) @binding(3) var<storage, read_write> gridVel: array<vec4f>;  // 速度 x, y, 質量, 未使用
@group(0) @binding(4) var<storage, read_write> density: array<f32>;

fn cellIndex(c: vec2i) -> u32 {
    return u32(c.y) * u32(P.gridSize.x) + u32(c.x);
}

@compute @workgroup_size(${WORKGROUP})
fn p2g(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.numParticles) { return; }
    let p = particles[i];
    var w = bsplineWeights(p.pos);   // 実行時の添字で読むので var に置く
    let base = vec2i(floor(p.pos));

    // 状態方程式: 密度が基準より高いほど強く押し返す（引っ張りは少しだけ許す）
    // 密度は前のステップの g2p で求めたもの（1 ステップ遅れるが、パスと atomic 演算を 4 割減らせる）
    let dens = density[i];
    let r = dens / P.restDensity;
    let pressure = max(-0.1, P.stiffness * (r * r * r * r - 1.0));
    var stress = mat2x2f(-pressure, 0.0, 0.0, -pressure);
    stress += P.viscosity * (p.C + transpose(p.C));
    // 飛び散った粒子は密度が小さく体積が大きく出るので、体積に上限を設けて力が強くなりすぎないようにする
    let volume = MASS / max(dens, VOLUME_FLOOR * P.restDensity);
    // 圧力・粘性の力（運動量の変化）と APIC の回転成分 C をまとめた行列
    let affine = -volume * 4.0 * P.dt * stress + MASS * p.C;

    for (var gx = 0; gx < 3; gx++) {
        for (var gy = 0; gy < 3; gy++) {
            let weight = w[gx].x * w[gy].y;
            let cell = base + vec2i(gx - 1, gy - 1);
            let cellDist = vec2f(cell) - p.pos + 0.5;
            let mom = weight * (MASS * p.vel + affine * cellDist);
            let k = cellIndex(cell) * 3u;
            atomicAdd(&grid[k], toFixed(weight * MASS));
            atomicAdd(&grid[k + 1u], toFixed(mom.x));
            atomicAdd(&grid[k + 2u], toFixed(mom.y));
        }
    }
}

@compute @workgroup_size(${WORKGROUP})
fn gridUpdate(@builtin(global_invocation_id) id: vec3u) {
    let gx = u32(P.gridSize.x);
    let gy = u32(P.gridSize.y);
    let idx = id.x;
    if (idx >= gx * gy) { return; }
    let k = idx * 3u;
    let m = fromFixed(atomicLoad(&grid[k]));
    var v = vec2f(0.0);
    if (m > 1e-6) {
        v = vec2f(fromFixed(atomicLoad(&grid[k + 1u])), fromFixed(atomicLoad(&grid[k + 2u]))) / m;
        v += P.dt * P.gravity + P.impulse;

        let x = idx % gx;
        let y = idx / gx;
        let center = vec2f(f32(x), f32(y)) + 0.5;

        // 指: かき混ぜる（指の速度に近づける）/ 押しのける（円の内側へ向かう速度を消す）
        let toCell = center - P.pointerPos;
        let dist = length(toCell);
        if (P.pointerMode > 0.5 && dist < P.pointerRadius) {
            if (P.pointerMode < 1.5) {
                let blend = 0.5 * (1.0 - dist / P.pointerRadius);
                v = mix(v, P.pointerVel, blend);
            } else {
                let n = select(vec2f(0.0, -1.0), toCell / dist, dist > 1e-4);
                var rel = v - P.pointerVel;
                let vn = dot(rel, n);
                if (vn < 0.0) { rel -= vn * n; }
                v = rel + P.pointerVel;
            }
        }

        // 壁: 水が入れる範囲（粒子の位置 3 〜 格子の大きさ - 4）の外のマスでは、壁に向かう速度を 0 にする
        if (x < 3u || x > gx - 5u) { v.x = 0.0; }
        if (y < 3u || y > gy - 5u) { v.y = 0.0; }
    }
    gridVel[idx] = vec4f(v, m, 0.0);
    atomicStore(&grid[k], 0);
    atomicStore(&grid[k + 1u], 0);
    atomicStore(&grid[k + 2u], 0);
}

@compute @workgroup_size(${WORKGROUP})
fn g2p(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.numParticles) { return; }
    var p = particles[i];
    var w = bsplineWeights(p.pos);   // 実行時の添字で読むので var に置く
    let base = vec2i(floor(p.pos));

    var vel = vec2f(0.0);
    var B = mat2x2f(0.0, 0.0, 0.0, 0.0);
    var dens = 0.0;
    for (var gx = 0; gx < 3; gx++) {
        for (var gy = 0; gy < 3; gy++) {
            let weight = w[gx].x * w[gy].y;
            let cell = base + vec2i(gx - 1, gy - 1);
            let cellDist = vec2f(cell) - p.pos + 0.5;
            let g = gridVel[cellIndex(cell)];
            let wv = g.xy * weight;
            B += mat2x2f(wv * cellDist.x, wv * cellDist.y);
            vel += wv;
            // 壁の中のマスは水で満たされているとみなす（壁ぎわの密度が低く出て、水が支えられずに滑り落ちるのを防ぐ）
            let inWall = any(cell < vec2i(3)) || any(cell > vec2i(P.gridSize) - 5);
            dens += select(g.z, max(g.z, P.restDensity), inWall) * weight;
        }
    }
    p.C = B * 4.0;
    // 粒子の密度: 速度の発散（C の対角和）で増減させ（連続の式）、格子から集めた密度へ少しずつ寄せて
    // 誤差がたまらないようにする。格子の密度だけを使うと 1 ステップ遅れになり、圧力が振動してしまう。
    let div = clamp(P.dt * (p.C[0][0] + p.C[1][1]), -0.5, 0.5);
    density[i] = mix(density[i] * exp(-div), dens, DENSITY_RELAX);

    // 1 ステップで 1 マス以上動かないように速さを抑える（計算が壊れるのを防ぐ）
    let speed = length(vel);
    if (speed > P.vMax) { vel *= P.vMax / speed; }
    p.pos += vel * P.dt;

    // 押しのける円の内側に入った粒子は外へ出す
    if (P.pointerMode > 1.5) {
        let d = p.pos - P.pointerPos;
        let l = length(d);
        if (l < P.pointerRadius) {
            p.pos = P.pointerPos + select(vec2f(0.0, -1.0), d / l, l > 1e-4) * P.pointerRadius;
        }
    }

    // 箱の中に収める（壁は格子の境界条件で表す。ここは計算範囲の外に出ないための保険）
    p.pos = clamp(p.pos, vec2f(1.0), P.gridSize - 2.0);
    p.vel = vel;
    particles[i] = p;
}
`;

// 粒子を小さな円として描く（インスタンス描画: 1 粒子 = 四角形 1 枚 = 頂点 6 個）
export const renderShader = /* wgsl */ `
struct Particle {
    pos: vec2f,
    vel: vec2f,
    C: mat2x2f,
}

struct View {
    scale: vec2f,        // 格子座標 → クリップ座標
    offset: vec2f,
    radius: vec2f,       // 粒子の半径（クリップ座標）
    mode: f32,           // 0: 速さで色分け, 1: 密度で色分け
    speedRef: f32,
    restDensity: f32,
    densityRef: f32,
    gridSize: vec2f,
}

@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> density: array<f32>;

struct VOut {
    @builtin(position) pos: vec4f,
    @location(0) local: vec2f,
    @location(1) color: vec3f,
}

const CORNERS = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0),
    vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
);

fn ramp(stops: array<vec3f, 4>, t: f32) -> vec3f {
    var s = stops;   // 実行時の添字で読むので var に置く
    let x = clamp(t, 0.0, 1.0) * 3.0;
    let i = min(u32(x), 2u);
    return mix(s[i], s[i + 1u], x - f32(i));
}

@vertex
fn vsParticle(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
    let p = particles[ii];
    var corners = CORNERS;
    let corner = corners[vi];
    var out: VOut;
    out.pos = vec4f(p.pos * V.scale + V.offset + corner * V.radius, 0.0, 1.0);
    out.local = corner;
    if (V.mode < 0.5) {
        // 遅い: 濃い青 → 速い: 水色 → 白
        let stops = array<vec3f, 4>(
            vec3f(0.086, 0.275, 0.627), vec3f(0.157, 0.549, 0.863),
            vec3f(0.471, 0.824, 0.961), vec3f(0.922, 0.980, 1.0));
        out.color = ramp(stops, length(p.vel) / V.speedRef);
    } else {
        // 疎: 青 → 基準: 白 → 密: 赤
        let stops = array<vec3f, 4>(
            vec3f(0.196, 0.431, 0.902), vec3f(0.922, 0.941, 0.961),
            vec3f(0.922, 0.941, 0.961), vec3f(0.902, 0.275, 0.196));
        out.color = ramp(stops, 0.5 + (density[ii] / V.restDensity - 1.0) / V.densityRef * 0.5);
    }
    return out;
}

@fragment
fn fsParticle(in: VOut) -> @location(0) vec4f {
    if (dot(in.local, in.local) > 1.0) { discard; }
    return vec4f(in.color, 1.0);
}

// 箱（シミュレーションの範囲）の背景
@vertex
fn vsBox(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    var corners = CORNERS;
    let c = corners[vi] * 0.5 + 0.5;
    return vec4f(c * V.gridSize * V.scale + V.offset, 0.0, 1.0);
}

@fragment
fn fsBox() -> @location(0) vec4f {
    return vec4f(0.051, 0.067, 0.090, 1.0);
}
`;

// 液体として描く（2 パス）
//   splat     粒子を「にじみ」として半解像度のテクスチャに足し込む
//             r: 重み（密度の場）, g: 重み × 速さ, b: 重み × しぶき度
//   composite 場が閾値を超えたところを水とみなし、場の傾きを水面の向きとして
//             背景の屈折・光の反射・深さによる色の変化・泡を合成する
export const liquidShader = /* wgsl */ `
struct Particle {
    pos: vec2f,
    vel: vec2f,
    C: mat2x2f,
}

struct View {
    scale: vec2f,
    offset: vec2f,
    radius: vec2f,       // にじみの半径（クリップ座標）
    mode: f32,
    speedRef: f32,       // この速さで泡立ち始める
    restDensity: f32,
    densityRef: f32,
    gridSize: vec2f,
}

struct Comp {
    boxMin: vec2f,       // 箱の左上（画面の uv）
    boxSize: vec2f,      // 箱の大きさ（画面の uv）
    gridSize: vec2f,
    gravityDir: vec2f,   // 画面上での重力の向き（深さの計算に使う）
    texel: vec2f,        // 場のテクスチャ 1 画素の大きさ（uv）
    threshold: f32,      // 水とみなす場の値（静止した水の中を 1 とする）
    fieldRest: f32,      // 静止した水の中での場の値
}

@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> density: array<f32>;

const CORNERS = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0),
    vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
);

struct SOut {
    @builtin(position) pos: vec4f,
    @location(0) local: vec2f,
    @location(1) data: vec3f,   // 重みの倍率, 速さ, しぶき度
}

@vertex
fn vsSplat(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SOut {
    let p = particles[ii];
    var corners = CORNERS;
    let corner = corners[vi];
    var out: SOut;
    out.pos = vec4f(p.pos * V.scale + V.offset + corner * V.radius, 0.0, 1.0);
    out.local = corner;
    // 周りに粒子が少ない（しぶき）ほど重みを大きくして、1 粒でも水滴として見えるようにする
    let spray = 1.0 - smoothstep(0.15, 0.4, density[ii] / V.restDensity);
    out.data = vec3f(1.0 + 3.0 * spray, length(p.vel) / V.speedRef, spray);
    return out;
}

@fragment
fn fsSplat(in: SOut) -> @location(0) vec4f {
    let r2 = dot(in.local, in.local);
    if (r2 >= 1.0) { discard; }
    let k = 1.0 - r2;
    let w = k * k * k;
    return vec4f(w * in.data.x, w * in.data.y, w * in.data.z, 0.0);
}
`;

export const compositeShader = /* wgsl */ `
struct Comp {
    boxMin: vec2f,
    boxSize: vec2f,
    gridSize: vec2f,
    gravityDir: vec2f,
    texel: vec2f,
    threshold: f32,
    fieldRest: f32,
}

@group(0) @binding(0) var<uniform> U: Comp;
@group(0) @binding(1) var field: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

const CLEAR = vec3f(0.024, 0.031, 0.043);
const LIGHT = vec3f(-0.45, -0.65, 0.62);   // 左上から当たる光（画面は y が下向き）

struct FOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vsFull(@builtin(vertex_index) vi: u32) -> FOut {
    // 画面全体を覆う大きな三角形 1 枚
    let c = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    var out: FOut;
    out.pos = vec4f(c * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2f(c.x, 1.0 - c.y);
    return out;
}

fn fieldAt(uv: vec2f) -> vec4f {
    return textureSampleLevel(field, samp, uv, 0.0) / U.fieldRest;
}

fn height(uv: vec2f) -> f32 {
    return smoothstep(U.threshold - 0.3, U.threshold + 0.4, fieldAt(uv).r);
}

// 箱の中の背景: プールのタイル（格子座標で 4 マスごと）
fn background(cell: vec2f) -> vec3f {
    if (any(cell < vec2f(0.0)) || any(cell > U.gridSize)) { return CLEAR; }
    let t = cell / 4.0;
    let f = fract(t);
    let edge = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
    let grout = 1.0 - smoothstep(0.03, 0.08, edge);
    let id = floor(t);
    let shade = 0.92 + 0.08 * fract(sin(dot(id, vec2f(12.9898, 78.233))) * 43758.5453);
    let tile = vec3f(0.22, 0.27, 0.33) * shade;
    return mix(tile, vec3f(0.10, 0.12, 0.15), grout);
}

@fragment
fn fsComposite(in: FOut) -> @location(0) vec4f {
    let uv = in.uv;
    let cellPerUv = U.gridSize / U.boxSize;
    let cell = (uv - U.boxMin) * cellPerUv;

    let f = fieldAt(uv);
    let d = f.r;
    // 水面の高さ h の傾き（1 マスあたり）から水面の向きを求める。
    // h は水の中で 1 に飽和させ、内部の粒子のばらつきで表面がでこぼこに見えないようにする
    let e = U.texel;
    let gx = (height(uv + vec2f(e.x, 0.0)) - height(uv - vec2f(e.x, 0.0))) / (2.0 * e.x * cellPerUv.x);
    let gy = (height(uv + vec2f(0.0, e.y)) - height(uv - vec2f(0.0, e.y))) / (2.0 * e.y * cellPerUv.y);
    let n = normalize(vec3f(-gx, -gy, 1.0));

    // 水面から重力と逆向きにたどって、上にある水の厚さ（深さ）を見積もる
    var above = 0.0;
    for (var i = 1; i <= 16; i++) {
        let q = uv - U.gravityDir * (f32(i) * 1.5) / cellPerUv;
        above += clamp(fieldAt(q).r, 0.0, 1.0);
    }
    let depth = smoothstep(0.0, 1.0, above / 16.0);

    let aa = max(fwidth(d), 0.02);
    let inside = smoothstep(U.threshold - aa, U.threshold + aa, d);

    let bgDry = background(cell);
    if (inside <= 0.0) { return vec4f(bgDry, 1.0); }

    // 屈折: 水面の傾きに応じて背景をずらして見る
    let bgWet = background(cell + n.xy * 4.0);
    // 吸収: 深いほど赤が抜けて青く暗くなる
    let transmit = mix(vec3f(0.80, 0.93, 0.97), vec3f(0.22, 0.45, 0.62), depth);
    var color = bgWet * transmit + vec3f(0.02, 0.10, 0.18) * (0.6 + 0.6 * depth);
    // 反射: 光のハイライトと、水面が傾いたところの縁の明るさ
    let h = normalize(normalize(LIGHT) + vec3f(0.0, 0.0, 1.0));
    let spec = pow(max(dot(n, h), 0.0), 60.0);
    let rim = 1.0 - n.z;
    color += vec3f(0.9, 0.95, 1.0) * spec * 0.9 + vec3f(0.35, 0.55, 0.7) * rim * 0.6;
    // 泡: 速く動いているところと、しぶき
    let speed = f.g / max(f.r, 1e-4);
    let spray = f.b / max(f.r, 1e-4);
    let foam = clamp(smoothstep(0.45, 1.1, speed) * 0.5 + spray * 0.8, 0.0, 1.0);
    color = mix(color, vec3f(0.90, 0.96, 1.0), foam);

    return vec4f(mix(bgDry, color, inside), 1.0);
}
`;
