// コンピュートシェーダーを使うための小さな補助。
//
// 複数のエントリポイント（パス）が同じバインディングを共有する前提で、
// バインドグループのレイアウトを 1 つ作って全パスで使い回す。

export function createBuffer(device, size, usage, data = null) {
    const buffer = device.createBuffer({ size: Math.ceil(size / 4) * 4, usage, mappedAtCreation: Boolean(data) });
    if (data) {
        new data.constructor(buffer.getMappedRange()).set(data);
        buffer.unmap();
    }
    return buffer;
}

// entries: [{ type: 'uniform' | 'storage' | 'read-only-storage' }]（binding は並び順）
export function createBindGroupLayout(device, entries, visibility = GPUShaderStage.COMPUTE) {
    return device.createBindGroupLayout({
        entries: entries.map((e, i) => ({ binding: i, visibility, buffer: { type: e.type } })),
    });
}

export function createBindGroup(device, layout, buffers) {
    return device.createBindGroup({
        layout,
        entries: buffers.map((buffer, i) => ({ binding: i, resource: { buffer } })),
    });
}

// 同じシェーダーモジュールの複数のエントリポイントから、パイプラインをまとめて作る
export function createComputePipelines(device, code, entryPoints, bindGroupLayout) {
    const module = device.createShaderModule({ code });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
    const pipelines = {};
    for (const entryPoint of entryPoints) {
        pipelines[entryPoint] = device.createComputePipeline({ layout, compute: { module, entryPoint } });
    }
    return pipelines;
}

// GPU のバッファを CPU に読み戻す（デバッグ・テスト用。毎フレーム使うと遅い）
export async function readBuffer(device, buffer, size) {
    const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, size);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const copy = staging.getMappedRange().slice(0);
    staging.unmap();
    staging.destroy();
    return copy;
}
