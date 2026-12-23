// 3DモデルをGLB（3Dモデルの標準的なファイル形式）にする。
// 中身は「説明（JSON）」と「データ本体」の2つ。データは複製せず、元の配列をそのまま並べてBlobにするので、
// 大きな写真や形があっても、保存のためのメモリはほとんど増えない。

const FLOAT = 5126, UINT = 5125;                       // 数値の型を表すglTFの番号
const VERTEX = 34962, INDEX = 34963;                   // データの用途を表すglTFの番号

// geometry: THREE.BufferGeometry、canvas: 貼り付ける写真（なければ null）
export async function toGlb(geometry, canvas) {
  const parts = [], bufferViews = [], accessors = [];
  let offset = 0;
  // データを1つ追加し、その番号を返す。4バイト単位にそろえる決まりなので、足りない分は0で埋める
  const addView = (data, bytes, extra) => {
    const pad = -bytes & 3;
    parts.push(data, new Uint8Array(pad));
    bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: bytes, ...extra });
    offset += bytes + pad;
    return bufferViews.length - 1;
  };
  const addArray = (attribute, type, componentType, target, extra) => {
    const bufferView = addView(attribute.array, attribute.array.byteLength, { target });
    accessors.push({ bufferView, componentType, count: attribute.count, type, ...extra });
    return accessors.length - 1;
  };

  geometry.computeBoundingBox();
  const { min, max } = geometry.boundingBox;
  const { position, normal, uv, color } = geometry.attributes;
  const attributes = {
    POSITION: addArray(position, 'VEC3', FLOAT, VERTEX, { min: min.toArray(), max: max.toArray() }),
    NORMAL: addArray(normal, 'VEC3', FLOAT, VERTEX),
  };
  const indices = addArray(geometry.index, 'SCALAR', UINT, INDEX);

  const json = {
    asset: { version: '2.0', generator: 'mr-ball' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ name: 'room', mesh: 0 }],
    meshes: [{ name: 'room', primitives: [{ attributes, indices, material: 0 }] }],
    materials: [{ pbrMetallicRoughness: { baseColorFactor: [0.69, 0.66, 0.58, 1], metallicFactor: 0, roughnessFactor: 1 } }],
  };
  if (canvas) {
    attributes.TEXCOORD_0 = addArray(uv, 'VEC2', FLOAT, VERTEX);
    attributes.COLOR_0 = addArray(color, 'VEC3', FLOAT, VERTEX);
    const image = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.92));
    if (!image) throw new Error('写真をJPEGにできませんでした');
    json.images = [{ mimeType: 'image/jpeg', bufferView: addView(image, image.size) }];
    json.samplers = [{ magFilter: 9729, minFilter: 9729, wrapS: 33071, wrapT: 33071 }]; // なめらかに拡大縮小し、端で折り返さない
    json.textures = [{ source: 0, sampler: 0 }];
    // 写真には部屋の明るさがすでに写っているので、表示側で光を当てない材質（unlit）にする
    json.extensionsUsed = ['KHR_materials_unlit'];
    json.materials = [{
      pbrMetallicRoughness: { baseColorTexture: { index: 0 }, metallicFactor: 0, roughnessFactor: 0.9 },
      extensions: { KHR_materials_unlit: {} },
    }];
  }
  Object.assign(json, { accessors, bufferViews, buffers: [{ byteLength: offset }] });

  const text = new TextEncoder().encode(JSON.stringify(json));
  const spaces = new Uint8Array(-text.length & 3).fill(0x20);
  const textLength = text.length + spaces.length;
  const total = 12 + 8 + textLength + 8 + offset;
  // 先頭: 'glTF'・版・全体の長さ。各部分の前: 長さ・種類
  return new Blob([
    new Uint32Array([0x46546c67, 2, total, textLength, 0x4e4f534a]), text, spaces,
    new Uint32Array([offset, 0x004e4942]), ...parts,
  ], { type: 'model/gltf-binary' });
}
