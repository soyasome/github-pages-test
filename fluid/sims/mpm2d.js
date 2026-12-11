// 案6a: 2D MLS-MPM（WebGPU のコンピュートシェーダーで計算）
//
// 計算はすべて GPU 上で行い、CPU からは毎フレーム数十バイトの設定値（重力・指・パラメータ）を送るだけ。
// 描画も GPU 上の粒子バッファを直接読む（CPU への読み戻しはしない）。
// シェーダーは mpm2d.wgsl.js を参照。
//
// 格子の大きさは粒子数と canvas の縦横比から決める（水が箱の約 35% を占める）。
// 作成後に canvas の縦横比が変わったときは、箱はそのままで画面の中央に収めて描く。
//
// 時間刻みと重力の決め方（計算が壊れず、水が縮みすぎないようにする）
//   - 圧力の波（音）が 1 ステップに進む距離は 1 マスより十分短くないと、圧縮と反発を繰り返して止まらなくなる。
//     そこで 1 ステップの時間 DT と状態方程式の係数 K_EOS は固定し、音速 c0 = √K_EOS（0.7 マス / ステップ）とする。
//   - 水が縮む割合は おおよそ（落下の速さ / 音速）² で決まる。「硬さ」= 音速 / 箱の高さを落ちたときの速さ とし、
//     そうなるように重力を決める（硬さ 1.5 で底が 8% ほど、全体で 4% ほど縮む）。
//   - 水が箱の高さを落ちきるのが実時間 FALL_TIME 秒になるように、1 フレームのステップ数を決める。
//     硬さを上げたり粒子を増やしたり（格子が細かくなる）すると、ステップ数が増えて計算が重くなる。

import { isWebGPUSupported, createDevice, destroyDevice, configureCanvas, UNSUPPORTED_MESSAGE } from '../gpu/device.js';
import { createBuffer, createBindGroupLayout, createBindGroup, createComputePipelines, readBuffer } from '../gpu/compute.js';
import { computeShader, renderShader, liquidShader, compositeShader, WORKGROUP } from './mpm2d.wgsl.js';

const FILL_RATIO = 0.35;
const PER_CELL = 4;             // 静止時の 1 マスあたりの粒子数（= 基準密度）
const DT = 0.2;                 // 1 ステップの時間（シミュレーション内の単位）
const K_EOS = 12;               // 状態方程式の係数（音速 = √K_EOS マス / 時間）
const FALL_TIME = 0.7;          // 水が箱の高さを落ちきるまでの実時間（秒）の目安
const FRAME = 1 / 60;
const PARTICLE_FLOATS = 8;      // pos(2) + vel(2) + C(4)
const PARAMS_SIZE = 80;
const VIEW_SIZE = 48;
const COMP_SIZE = 48;
const FIELD_FORMAT = 'rgba16float';
const FIELD_SCALE = 0.5;        // 液体の場のテクスチャは画面の半分の解像度
const SPLAT_RADIUS = 1.5;       // にじみの半径（マス）
const THRESHOLD = 0.5;          // 静止した水の中の場を 1 として、これを超えたところを水とみなす
const SHAKE_THRESHOLD = 12;
const SHAKE_COOLDOWN = 0.2;
const SHAKE_IMPULSE = 0.02;

export default {
    description:
        'MLS-MPM（Material Point Method）で、粒子と格子の間で質量と速度をやりとりしながら水の流れを計算します。' +
        '計算はすべて WebGPU のコンピュートシェーダーで GPU 上で行うので、数万個の粒子を動かせます。' +
        '表示は粒子を「にじみ」として重ねて水面を作り、屈折・光の反射・深さによる色・泡を付けています。指でかき混ぜたり押しのけたりでき、「傾きセンサーを使う」で端末の傾きが重力になります（PC は矢印キー）。',
    context: 'webgpu',
    inputs: ['pointer', 'tilt'],
    unsupportedMessage: UNSUPPORTED_MESSAGE,
    isSupported: isWebGPUSupported,
    params: [
        { key: 'count', label: '粒子数', type: 'select', options: [10000, 20000, 30000, 50000, 100000], value: 20000, reset: true },
        { key: 'speed', label: '時間の進む速さ', type: 'range', min: 0.25, max: 2, step: 0.25, value: 1 },
        { key: 'gravity', label: '重力の強さ', type: 'range', min: 0, max: 2, step: 0.1, value: 1 },
        { key: 'stiffness', label: '硬さ（上げると縮みにくいが計算が重い）', type: 'range', min: 1, max: 3, step: 0.25, value: 1.5 },
        { key: 'viscosity', label: '粘性', type: 'range', min: 0, max: 1.5, step: 0.05, value: 0.3 },
        {
            key: 'tool', label: '指の操作', type: 'select', value: 'stir',
            options: [{ value: 'stir', label: 'かき混ぜる' }, { value: 'push', label: '押しのける' }],
        },
        { key: 'toolSize', label: '指の大きさ（箱の短辺に対する %）', type: 'range', min: 5, max: 25, step: 1, value: 10 },
        {
            key: 'view', label: '表示', type: 'select', value: 'liquid',
            options: [
                { value: 'liquid', label: '液体' },
                { value: 'speed', label: '粒子（速さで色分け）' },
                { value: 'density', label: '粒子（密度で色分け）' },
            ],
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
        this.compData = new Float32Array(COMP_SIZE / 4);
        this.vRef = Math.sqrt(K_EOS) / params.stiffness;
        this.gravityDir = [0, 1];
        this.field = null;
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
        this.gridVelBuffer = createBuffer(device, cells * 4 * 4, U.STORAGE);
        this.densityBuffer = createBuffer(device, this.n * 4, U.STORAGE | U.COPY_SRC,
            new Float32Array(this.n).fill(PER_CELL));
        this.viewBuffer = createBuffer(device, VIEW_SIZE, U.UNIFORM | U.COPY_DST);

        device.pushErrorScope('validation');

        // 計算用: 3 つのパスが同じバインディングを共有する
        const computeLayout = createBindGroupLayout(device, [
            { type: 'uniform' }, { type: 'storage' }, { type: 'storage' }, { type: 'storage' }, { type: 'storage' },
        ]);
        this.pipelines = createComputePipelines(device, computeShader, ['p2g', 'gridUpdate', 'g2p'], computeLayout);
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

        // 液体の描画: 粒子を場のテクスチャに足し込み（加算合成）、全画面で水面を合成する
        const liquidModule = device.createShaderModule({ code: liquidShader });
        const add = { srcFactor: 'one', dstFactor: 'one', operation: 'add' };
        this.splatPipeline = device.createRenderPipeline({
            layout,
            vertex: { module: liquidModule, entryPoint: 'vsSplat' },
            fragment: {
                module: liquidModule, entryPoint: 'fsSplat',
                targets: [{ format: FIELD_FORMAT, blend: { color: add, alpha: add } }],
            },
            primitive: { topology: 'triangle-list' },
        });
        this.compLayout = device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
                { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
            ],
        });
        const compModule = device.createShaderModule({ code: compositeShader });
        this.compositePipeline = device.createRenderPipeline({
            layout: device.createPipelineLayout({ bindGroupLayouts: [this.compLayout] }),
            vertex: { module: compModule, entryPoint: 'vsFull' },
            fragment: { module: compModule, entryPoint: 'fsComposite', targets: [{ format: this.format }] },
            primitive: { topology: 'triangle-list' },
        });
        this.compBuffer = createBuffer(device, COMP_SIZE, U.UNIFORM | U.COPY_DST);
        this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });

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
        const vRef = Math.sqrt(K_EOS) / this.p.stiffness;     // 箱の高さを落ちたときの速さ
        const g = vRef * vRef / (2 * gy) * this.p.gravity;
        const gl = Math.hypot(input.gravity.x, input.gravity.y);
        if (gl > 0.1) this.gravityDir = [input.gravity.x / gl, input.gravity.y / gl];
        const simPerFall = 2 * gy / vRef;                        // 箱の高さを落ちるのにかかる時間
        const stepsPerFrame = Math.max(1, Math.ceil(simPerFall / (FALL_TIME * 60 * DT) * this.p.speed));
        this.stepsPerFrame = stepsPerFrame;   // テスト用に残す
        this.vRef = vRef;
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
            const m = (input.shake - SHAKE_THRESHOLD * 0.5) * SHAKE_IMPULSE * vRef;
            ix = Math.cos(a) * m / substeps;
            iy = Math.sin(a) * m / substeps;
            this.shakeCooldown = SHAKE_COOLDOWN;
        }

        const f = new Float32Array(this.paramsData);
        f.set([
            gx, gy,
            input.gravity.x * g, input.gravity.y * g,
            px, py,
            pvx, pvy,
            ix, iy,
            DT, K_EOS, PER_CELL, this.p.viscosity,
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
            pass.setPipeline(this.pipelines.p2g);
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
        if (!this.view.width) return;   // まだ大きさが決まっていない
        if (this.p.view === 'liquid') this.renderLiquid(target);
        else this.renderParticles(target);
    }

    writeView(radiusPx, mode) {
        const { width, height, cellPx, offX, offY } = this.view;
        this.viewData.set([
            2 * cellPx / width, -2 * cellPx / height,
            2 * offX / width - 1, 1 - 2 * offY / height,
            2 * radiusPx / width, 2 * radiusPx / height,
            mode, this.vRef * 1.3, PER_CELL, 0.2,
            this.gx, this.gy,
        ]);
        this.device.queue.writeBuffer(this.viewBuffer, 0, this.viewData);
    }

    renderParticles(target) {
        this.writeView(Math.max(1, this.view.cellPx * 0.3), this.p.view === 'density' ? 1 : 0);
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

    // 場のテクスチャを画面の大きさに合わせて用意する
    ensureField() {
        const w = Math.max(1, Math.ceil(this.view.width * FIELD_SCALE));
        const h = Math.max(1, Math.ceil(this.view.height * FIELD_SCALE));
        if (this.field && this.field.width === w && this.field.height === h) return;
        if (this.field) this.field.destroy();
        this.field = this.device.createTexture({
            size: [w, h], format: FIELD_FORMAT,
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        this.fieldView = this.field.createView();
        this.compBindGroup = this.device.createBindGroup({
            layout: this.compLayout,
            entries: [
                { binding: 0, resource: { buffer: this.compBuffer } },
                { binding: 1, resource: this.fieldView },
                { binding: 2, resource: this.sampler },
            ],
        });
    }

    renderLiquid(target) {
        const { width, height, cellPx, offX, offY } = this.view;
        this.ensureField();
        this.writeView(SPLAT_RADIUS * cellPx, 0);
        this.compData.set([
            offX / width, offY / height,
            this.gx * cellPx / width, this.gy * cellPx / height,
            this.gx, this.gy,
            this.gravityDir[0], this.gravityDir[1],
            1 / this.field.width, 1 / this.field.height,
            THRESHOLD,
            PER_CELL * Math.PI * SPLAT_RADIUS * SPLAT_RADIUS / 4,   // (1 - r²)³ を面積分した値 × 粒子の密度
        ]);
        this.device.queue.writeBuffer(this.compBuffer, 0, this.compData);

        const encoder = this.device.createCommandEncoder();
        const splat = encoder.beginRenderPass({
            colorAttachments: [{
                view: this.fieldView,
                clearValue: { r: 0, g: 0, b: 0, a: 0 },
                loadOp: 'clear',
                storeOp: 'store',
            }],
        });
        splat.setBindGroup(0, this.renderBindGroup);
        splat.setPipeline(this.splatPipeline);
        splat.draw(6, this.n);
        splat.end();

        const comp = encoder.beginRenderPass({
            colorAttachments: [{
                view: target,
                clearValue: { r: 0.024, g: 0.031, b: 0.043, a: 1 },
                loadOp: 'clear',
                storeOp: 'store',
            }],
        });
        comp.setBindGroup(0, this.compBindGroup);
        comp.setPipeline(this.compositePipeline);
        comp.draw(3);
        comp.end();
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
