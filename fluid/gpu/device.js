// WebGPU の共通部品: 対応判定・デバイスの取得・canvas の設定・デバイス消失の検知。
//
//   if (!(await isWebGPUSupported())) { ... }
//   const device = await createDevice((info) => host.showMessage('…'));
//   const format = configureCanvas(context, device);
//   …
//   destroyDevice(device);   // 自分で壊したときは onLost を呼ばない

export const UNSUPPORTED_MESSAGE =
    'この端末・ブラウザは WebGPU に対応していないため、このシミュレーションは動きません。' +
    'Android / PC の Chrome、iPhone の Safari（iOS 26 以降）などで開くか、「④ PBF」をお使いください。';

// アダプタは requestDevice を 1 回呼ぶと使えなくなるので、判定用と本番用で毎回取り直す
export async function isWebGPUSupported() {
    if (!navigator.gpu) return false;
    try {
        return Boolean(await navigator.gpu.requestAdapter());
    } catch {
        return false;
    }
}

const destroyedByUs = new WeakSet();

export async function createDevice(onLost) {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('GPU を取得できませんでした');
    const device = await adapter.requestDevice();
    device.lost.then((info) => {
        if (destroyedByUs.has(device)) return;
        console.error('WebGPU device lost:', info.reason, info.message);
        onLost?.(info);
    });
    device.addEventListener?.('uncapturederror', (e) => console.error('WebGPU error:', e.error.message));
    return device;
}

export function destroyDevice(device) {
    if (!device) return;
    destroyedByUs.add(device);
    device.destroy();
}

export function configureCanvas(context, device) {
    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format, alphaMode: 'opaque' });
    return format;
}
