// 案6a: 2D MLS-MPM（WebGPU のコンピュートシェーダーで計算）
//
// 計算はすべて GPU 上で行い、CPU からは毎フレーム数十バイトの設定値（重力・指・パラメータ）を送るだけ。
// 描画も GPU 上の粒子バッファを直接読む（CPU への読み戻しはしない）。
// シェーダーは mpm2d.wgsl.js を参照。
//
// 格子の大きさは粒子数と canvas の縦横比から決める（水が箱の約 35% を占める）。
// 作成後に canvas の縦横比が変わったときは、箱はそのままで画面の中央に収めて描く。
//
// 粒子数を変えても「同じ水槽を細かく計算する」ように見せるため、格子の高さ gy に合わせて
//   重力 ∝ 1 / gy    … 底の水圧（= 縮み具合）と最大の速さが粒子数によらず一定になる
//   ステップ数 ∝ gy  … 水槽を横切るのにかかる実時間が一定になる
// とする。重力を一定のままにすると、粒子が多いほど水が深くなって底が潰れ、硬さを上げると振動してしまう。

import { isWebGPUSupported, createDevice, destroyDevice, configureCanvas, UNSUPPORTED_MESSAGE } from '../gpu/device.js';
import { createBuffer, createBindGroupLayout, createBindGroup, createComputePipelines, readBuffer } from '../gpu/compute.js';
import { computeShader, renderShader, WORKGROUP } from './mpm2d.wgsl.js';

const FILL_RATIO = 0.35;
const PER_CELL = 4;             // 静止時の 1 マスあたりの粒子数（= 基準密度）
const DT = 0.2;                 // 1 ステップの時間（シミュレーション内の単位）
const REF_GY = 100;             // 重力とステップ数の基準にする格子の高さ
const BASE_GRAVITY = 0.3;       // 格子の高さが REF_GY のときの重力
const BASE_STEPS = 6;           // 格子の高さが REF_GY のときの 1 フレームあたりのステップ数
const FRAME = 1 / 60;
const PARTICLE_FLOATS = 8;      // pos(2) + vel(2) + C(4)
const PARAMS_SIZE = 80;
const VIEW_SIZE = 48;
const SHAKE_THRESHOLD = 12;
const SHAKE_COOLDOWN = 0.2;
const SHAKE_IMPULSE = 0.15;

export default {
    description:
        'MLS-MPM（Material Point Method）で、粒子と格子の間で質量と速度をやりとりしながら水の流れを計算します。' +
        '計算はすべて WebGPU のコンピュートシェーダーで GPU 上で行うので、数万〜数十万粒子を動かせます。' +
        '指でかき混ぜたり押しのけたりでき、「傾きセンサーを使う」で端末の傾きが重力になります（PC は矢印キー）。',
    context: 'webgpu',
    inputs: ['pointer', 'tilt'],
    unsupportedMessage: UNSUPPORTED_MESSAGE,
    isSupported: isWebGPUSupported,
    params: [
        { key: 'count', label: '粒子数', type: 'select', options: [10000, 30000, 100000, 300000], value: 30000, reset: true },
        { key: 'speed', label: '時間の進む速さ', type: 'range', min: 0.25, max: 2, step: 0.25, value: 1 },
        { key: 'gravity', label: '重力の強さ', type: 'range', min: 0, max: 2, step: 0.1, value: 1 },
        { key: 'stiffness', label: '硬さ（圧縮されにくさ）', type: 'range', min: 5, max: 100, step: 5, value: 50 },
        { key: 'viscosity', label: '粘性', type: 'range', min: 0, max: 1, step: 0.05, value: 0.1 },
        {
            key: 'tool', label: '指の操作', type: 'select', value: 'stir',
            options: [{ value: 'stir', label: 'かき混ぜる' }, { value: 'push', label: '押しのける' }],
        },
        { key: 'toolSize', label: '指の大きさ（箱の短辺に対する %）', type: 'range', min: 5, max: 25, step: 1, value: 10 },
        {
            key: 'view', label: '表示', type: 'select', value: 'speed',
            options: [{ value: 'speed', label: '粒子（速さで色分け）' }, { value: 'density', label: '粒子（密度で色分け）' }],
        },
    ],
    async create(canvas, ctx, params, host) {
        const sim = new MPM2D(canvas, ctx, params, host);
        await sim.init();
        return sim;
    },
};

function gridSize(count, width, height) {
    const cells = count / (PER_CELL * FILL_RATIO);
    const gx = Math.max(16, Math.round(Math.sqrt(cells * width / height)));
    const gy = Math.max(16, Math.round(cells / gx));
    return [gx, gy];
}

// 箱の左下に水の塊を置く（1 マスに 2×2 粒子）
function damBreak(count, gx, gy) {
    const data = new Float32Array(count * PARTICLE_FLOATS);
    const spacing = 1 / Math.sqrt(PER_CELL);
    let cols = Math.max(1, Math.floor((gx * 0.45 - 4) / spacing));
    let rows = Math.ceil(count / cols);
    const maxRows = Math.floor((gy - 8) / spacing);
    if (rows > maxRows) {
        rows = maxRows;
        cols = Math.ceil(count / rows);
    }
    for (let i = 0; i < count; i++) {
        const c = i % cols, r = Math.floor(i / cols);
        const o = i * PARTICLE_FLOATS;
        data[o] = 3 + spacing * (c + 0.5);
        data[o + 1] = gy - 3 - spacing * (r + 0.5);
    }
    return data;
}

class MPM2D {
    constructor(canvas, ctx, params, host) {
        this.canvas = canvas;
        this.ctx = ctx;
        this.p = params;
        this.host = host;
        this.n = params.count;
        this.acc = 0;
        this.shakeCooldown = 0;
        this.view = { cellPx: 1, offX: 0, offY: 0 };
        this.paramsData = new ArrayBuffer(PARAMS_SIZE);
        this.viewData = new Float32Array(VIEW_SIZE / 4);
    }

    async init() {
        const device = this.device = await createDevice((info) => {
            this.host.showMessage(`GPU がリセットされました（${info.message || info.reason}）。「リセット」で再開できます。`);
        });
        this.format = configureCanvas(this.ctx, device);
        const [gx, gy] = gridSize(this.n, this.canvas.width, this.canvas.height);
        this.gx = gx;
        this.gy = gy;
        const cells = gx * gy;

        const U = GPUBufferUsage;
        this.paramsBuffer = createBuffer(device, PARAMS_SIZE, U.UNIFORM | U.COPY_DST);
        this.particleBuffer = createBuffer(device, this.n * PARTICLE_FLOATS * 4, U.STORAGE | U.COPY_SRC | U.COPY_DST,
            damBreak(this.n, gx, gy));
        this.gridBuffer = createBuffer(device, cells * 3 * 4, U.STORAGE);
        this.gridVelBuffer = createBuffer(device, cells * 2 * 4, U.STORAGE);
        this.densityBuffer = createBuffer(device, this.n * 4, U.STORAGE | U.COPY_SRC);
        this.viewBuffer = createBuffer(device, VIEW_SIZE, U.UNIFORM | U.COPY_DST);

        device.pushErrorScope('validation');

        // 計算用: 4 つのパスが同じバインディングを共有する
        const computeLayout = createBindGroupLayout(device, [
            { type: 'uniform' }, { type: 'storage' }, { type: 'storage' }, { type: 'storage' }, { type: 'storage' },
        ]);
        this.pipelines = createComputePipelines(device, computeShader, ['p2g1', 'p2g2', 'gridUpdate', 'g2p'], computeLayout);
        this.computeBindGroup = createBindGroup(device, computeLayout, [
            this.paramsBuffer, this.particleBuffer, this.gridBuffer, this.gridVelBuffer, this.densityBuffer,
        ]);

        // 描画用
        const renderLayout = createBindGroupLayout(device, [
            { type: 'uniform' }, { type: 'read-only-storage' }, { type: 'read-only-storage' },
        ], GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT);
        const module = device.createShaderModule({ code: renderShader });
        const layout = device.createPipelineLayout({ bindGroupLayouts: [renderLayout] });
        const pipeline = (vs, fs) => device.createRenderPipeline({
            layout,
            vertex: { module, entryPoint: vs },
            fragment: { module, entryPoint: fs, targets: [{ format: this.format }] },
            primitive: { topology: 'triangle-list' },
        });
        this.particlePipeline = pipeline('vsParticle', 'fsParticle');
        this.boxPipeline = pipeline('vsBox', 'fsBox');
        this.renderBindGroup = createBindGroup(device, renderLayout, [this.viewBuffer, this.particleBuffer, this.densityBuffer]);

        const error = await device.popErrorScope();
        if (error) throw new Error(error.message);
    }

    resize(width, height) {
        // 箱の縦横比を保ったまま、画面の中央に収める
        const cellPx = Math.min(width / this.gx, height / this.gy);
        this.view = {
            width, height, cellPx,
            offX: (width - this.gx * cellPx) / 2,
            offY: (height - this.gy * cellPx) / 2,
        };
    }

    onParam(key, value) {
        this.p[key] = value;
    }

    step(dt, input) {
        if (!this.device) return;
        this.acc = Math.min(this.acc + dt, FRAME * 2);
        const frames = Math.floor(this.acc / FRAME);
        this.acc -= frames * FRAME;
        const { gx, gy } = this;
        const stepsPerFrame = Math.max(1, Math.round(BASE_STEPS * this.p.speed * gy / REF_GY));
        const substeps = frames * stepsPerFrame;
        if (substeps === 0) return;

        const { width, height, cellPx, offX, offY } = this.view;
        // 実時間 1 秒あたりに進むシミュレーション時間（指の速度の換算に使う）
        const simPerSec = 60 * stepsPerFrame * DT;

        // 指（最初に触れている 1 本だけ）
        const ptr = input.pointers.find((q) => q.down);
        let mode = 0, px = -1e4, py = -1e4, pvx = 0, pvy = 0;
        if (ptr) {
            mode = this.p.tool === 'push' ? 2 : 1;
            px = (ptr.x * width - offX) / cellPx;
            py = (ptr.y * height - offY) / cellPx;
            pvx = ptr.vx * width / cellPx / simPerSec;
            pvy = ptr.vy * height / cellPx / simPerSec;
        }

        // シェイク: ランダムな向きに水全体を揺さぶる（このフレームのステップに分けて加える）
        let ix = 0, iy = 0;
        this.shakeCooldown -= dt;
        if (input.shake > SHAKE_THRESHOLD && this.shakeCooldown <= 0) {
            const a = Math.random() * Math.PI * 2;
            const m = (input.shake - SHAKE_THRESHOLD * 0.5) * SHAKE_IMPULSE;
            ix = Math.cos(a) * m / substeps;
            iy = Math.sin(a) * m / substeps;
            this.shakeCooldown = SHAKE_COOLDOWN;
        }

        const g = BASE_GRAVITY * this.p.gravity * REF_GY / gy;
        const f = new Float32Array(this.paramsData);
        f.set([
            gx, gy,
            input.gravity.x * g, input.gravity.y * g,
            px, py,
            pvx, pvy,
            ix, iy,
            DT, this.p.stiffness, PER_CELL, this.p.viscosity,
            this.p.toolSize / 100 * Math.min(gx, gy), mode,
        ]);
        new Uint32Array(this.paramsData)[16] = this.n;
        f[17] = 1 / DT;     // 1 ステップで最大 1 マス
        this.device.queue.writeBuffer(this.paramsBuffer, 0, this.paramsData);

        const encoder = this.device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setBindGroup(0, this.computeBindGroup);
        const particleGroups = Math.ceil(this.n / WORKGROUP);
        const cellGroups = Math.ceil(gx * gy / WORKGROUP);
        for (let s = 0; s < substeps; s++) {
            pass.setPipeline(this.pipelines.p2g1);
            pass.dispatchWorkgroups(particleGroups);
            pass.setPipeline(this.pipelines.p2g2);
            pass.dispatchWorkgroups(particleGroups);
            pass.setPipeline(this.pipelines.gridUpdate);
            pass.dispatchWorkgroups(cellGroups);
            pass.setPipeline(this.pipelines.g2p);
            pass.dispatchWorkgroups(particleGroups);
        }
        pass.end();
        this.device.queue.submit([encoder.finish()]);
    }

    render() {
        if (!this.device) return;
        this.renderTo(this.ctx.getCurrentTexture().createView());
    }

    // 描画先を指定して描く（テストではオフスクリーンのテクスチャに描いて読み戻す）
    renderTo(target) {
        const { width, height, cellPx, offX, offY } = this.view;
        const r = Math.max(1, cellPx * 0.3);
        this.viewData.set([
            2 * cellPx / width, -2 * cellPx / height,
            2 * offX / width - 1, 1 - 2 * offY / height,
            2 * r / width, 2 * r / height,
            this.p.view === 'density' ? 1 : 0, 3, PER_CELL, 0.2,
            this.gx, this.gy,
        ]);
        this.device.queue.writeBuffer(this.viewBuffer, 0, this.viewData);

        const encoder = this.device.createCommandEncoder();
        const pass = encoder.beginRenderPass({
            colorAttachments: [{
                view: target,
                clearValue: { r: 0.024, g: 0.031, b: 0.043, a: 1 },
                loadOp: 'clear',
                storeOp: 'store',
            }],
        });
        pass.setBindGroup(0, this.renderBindGroup);
        pass.setPipeline(this.boxPipeline);
        pass.draw(6);
        pass.setPipeline(this.particlePipeline);
        pass.draw(6, this.n);
        pass.end();
        this.device.queue.submit([encoder.finish()]);
    }

    // デバッグ・テスト用: 粒子（pos, vel, C）と密度を読み戻す
    async readBack() {
        const particles = new Float32Array(await readBuffer(this.device, this.particleBuffer, this.n * PARTICLE_FLOATS * 4));
        const density = new Float32Array(await readBuffer(this.device, this.densityBuffer, this.n * 4));
        return { particles, density, gx: this.gx, gy: this.gy };
    }

    dispose() {
        try { this.ctx.unconfigure(); } catch { /* 既に外れている */ }
        destroyDevice(this.device);
        this.device = null;
    }
}
