// 案6a: 2D MLS-MPM のシェーダー（WGSL）。
//
// 単位: 格子 1 マス = 1。粒子の質量は 1、静止時は 1 マスに 4 粒子（基準密度 4）。座標は y が下向き。
// 1 ステップ = 4 パス:
//   p2g1       粒子 → 格子: 質量と運動量（APIC の回転成分 C を含む）を周囲 3×3 マスに配る
//   p2g2       格子から粒子の密度を求め、状態方程式で圧力を出し、その力を格子の運動量に足す
//   gridUpdate 格子の速度 = 運動量 / 質量。重力・指・衝撃・壁を適用し、次のステップ用に 0 に戻す
//   g2p        格子 → 粒子: 速度と C を集め、粒子を動かす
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
@group(0) @binding(3) var<storage, read_write> gridVel: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> density: array<f32>;

fn cellIndex(c: vec2i) -> u32 {
    return u32(c.y) * u32(P.gridSize.x) + u32(c.x);
}

@compute @workgroup_size(${WORKGROUP})
fn p2g1(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.numParticles) { return; }
    let p = particles[i];
    var w = bsplineWeights(p.pos);   // 実行時の添字で読むので var に置く
    let base = vec2i(floor(p.pos));
    for (var gx = 0; gx < 3; gx++) {
        for (var gy = 0; gy < 3; gy++) {
            let weight = w[gx].x * w[gy].y;
            let cell = base + vec2i(gx - 1, gy - 1);
            let cellDist = vec2f(cell) - p.pos + 0.5;
            let q = p.C * cellDist;
            let m = weight * MASS;
            let mom = m * (p.vel + q);
            let k = cellIndex(cell) * 3u;
            atomicAdd(&grid[k], toFixed(m));
            atomicAdd(&grid[k + 1u], toFixed(mom.x));
            atomicAdd(&grid[k + 2u], toFixed(mom.y));
        }
    }
}

@compute @workgroup_size(${WORKGROUP})
fn p2g2(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.numParticles) { return; }
    let p = particles[i];
    var w = bsplineWeights(p.pos);   // 実行時の添字で読むので var に置く
    let base = vec2i(floor(p.pos));

    // 周囲の格子の質量から、この粒子の位置の密度を求める
    var dens = 0.0;
    for (var gx = 0; gx < 3; gx++) {
        for (var gy = 0; gy < 3; gy++) {
            let weight = w[gx].x * w[gy].y;
            let cell = base + vec2i(gx - 1, gy - 1);
            dens += fromFixed(atomicLoad(&grid[cellIndex(cell) * 3u])) * weight;
        }
    }
    density[i] = dens;
    let volume = MASS / max(dens, 1e-4);

    // 状態方程式: 密度が基準より高いほど強く押し返す（引っ張りは少しだけ許す）
    let r = dens / P.restDensity;
    let pressure = max(-0.1, P.stiffness * (r * r * r * r - 1.0));
    var stress = mat2x2f(-pressure, 0.0, 0.0, -pressure);
    let strain = p.C + transpose(p.C);
    stress += P.viscosity * strain;
    let term = -volume * 4.0 * P.dt * stress;

    for (var gx = 0; gx < 3; gx++) {
        for (var gy = 0; gy < 3; gy++) {
            let weight = w[gx].x * w[gy].y;
            let cell = base + vec2i(gx - 1, gy - 1);
            let cellDist = vec2f(cell) - p.pos + 0.5;
            let mom = (term * weight) * cellDist;
            let k = cellIndex(cell) * 3u;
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

        // 壁: 端の 2 マスでは壁に向かう速度を 0 にする
        if (x < 2u || x > gx - 3u) { v.x = 0.0; }
        if (y < 2u || y > gy - 3u) { v.y = 0.0; }
    }
    gridVel[idx] = v;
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
    for (var gx = 0; gx < 3; gx++) {
        for (var gy = 0; gy < 3; gy++) {
            let weight = w[gx].x * w[gy].y;
            let cell = base + vec2i(gx - 1, gy - 1);
            let cellDist = vec2f(cell) - p.pos + 0.5;
            let wv = gridVel[cellIndex(cell)] * weight;
            B += mat2x2f(wv * cellDist.x, wv * cellDist.y);
            vel += wv;
        }
    }
    p.C = B * 4.0;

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

    // 箱の中に収め、壁へ向かう速度を先回りして弱める
    p.pos = clamp(p.pos, vec2f(1.0), P.gridSize - 2.0);
    let next = p.pos + vel;
    let wallMin = vec2f(3.0);
    let wallMax = P.gridSize - 4.0;
    if (next.x < wallMin.x) { vel.x += wallMin.x - next.x; }
    if (next.x > wallMax.x) { vel.x += wallMax.x - next.x; }
    if (next.y < wallMin.y) { vel.y += wallMin.y - next.y; }
    if (next.y > wallMax.y) { vel.y += wallMax.y - next.y; }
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
