// Decoder for compressed .4evs streams, written by compress_4ever.py (its docstring describes
// the layout). decodeStream rebuilds the .4ever bytes of the whole scene from the stream's
// lossless WebP images, so loadModel and every render path stay unchanged: the result is
// byte-identical to `compress_4ever.py decode`.

const MAGIC = [0x34, 0x45, 0x56, 0x53, 0, 0, 0, 0]; // "4EVS" + four zero bytes
const VERSION = 1;
const TEX_WIDTH = 2048;
const SH_LEVELS = [[1, 7, 2], [2, 8, 4], [3, 6, 4]]; // degree, bits per code, u32 words per primitive

export function isStream(buffer) {
    if (buffer.byteLength < 16) return false;
    const head = new Uint8Array(buffer, 0, 8);
    return MAGIC.every((v, i) => head[i] === v);
}

async function inflate(bytes) {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
    return new Uint8Array(await new Response(stream).arrayBuffer());
}

// The images are opaque (alpha 255), so a 2D canvas returns exactly the stored RGB bytes.
async function decodeImage(bytes, width, height) {
    const bitmap = await createImageBitmap(new Blob([bytes], { type: "image/webp" }),
        { colorSpaceConversion: "none", premultiplyAlpha: "none" });
    if (bitmap.width !== width || bitmap.height !== height) {
        bitmap.close();
        throw new Error(`.4evs image is ${bitmap.width}x${bitmap.height}, the index says ${width}x${height}`);
    }
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(bitmap, 0, 0);
    bitmap.close();
    return ctx.getImageData(0, 0, width, height).data;
}

// Z-order placement on a power-of-two grid: the pixel (y * width + x) of item i, as in z_order_grid()
function zgrid(n) {
    const bits = Math.max(2, Math.ceil(Math.log2(Math.max(n, 4))));
    const wb = (bits + 1) >> 1, hb = bits >> 1;
    const width = 1 << wb;
    const pixel = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
        let x = 0, y = 0;
        for (let k = 0; k < hb; k++) {
            x |= ((i >>> (2 * k)) & 1) << k;
            y |= ((i >>> (2 * k + 1)) & 1) << k;
        }
        for (let k = hb; k < wb; k++) x |= ((i >>> (hb + k)) & 1) << k;
        pixel[i] = y * width + x;
    }
    return { width, height: 1 << hb, pixel };
}

// order-preserving u16 code of an fp16 bit pattern -> the bit pattern
const fp16Unordered = (o) => (o & 0x8000 ? o & 0x7FFF : 0xFFFF - o);

export async function decodeStream(buffer, onProgress = () => {}) {
    const view = new DataView(buffer);
    if (!isStream(buffer)) throw new Error("Not a .4evs file");
    const version = view.getUint32(8, true);
    if (version !== VERSION) throw new Error(`.4evs version ${version} is not supported`);
    const indexLength = view.getUint32(12, true);
    const index = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 16, indexLength)));
    const dataStart = 16 + indexLength;
    const part = (r) => new Uint8Array(buffer, dataStart + r.offset, r.length);

    const header = await inflate(part(index.header));
    const headerView = new DataView(header.buffer);
    const shMask = headerView.getUint32(40, true);
    const levels = SH_LEVELS.filter(([degree]) => shMask & (1 << degree));
    const sh = index.sh;
    const palette = sh.mode === "palette" ? new Int8Array((await inflate(part(sh.palette))).buffer) : null;
    const coefficients = levels.map(([degree]) => 3 * (2 * degree + 1));

    const n = index.primitives;
    const texHeight = Math.max(1, Math.ceil(n / TEX_WIDTH));
    const texels = TEX_WIDTH * texHeight;
    headerView.setUint32(20, n, true);
    headerView.setUint32(28, texHeight, true);
    const splat = new Uint32Array(texels * 4);
    const motion = new Uint32Array(texels * 2);
    const shWords = levels.map(([, , words]) => new Uint32Array(texels * words));

    const images = index.blocks.reduce((s, b) => s + b.images.length, 0);
    let decoded = 0, base = 0;
    for (const block of index.blocks) {
        const { pixel } = zgrid(block.count);
        const ch = {};
        for (const image of block.images) {
            ch[image.name] = await decodeImage(part(image), block.width, block.height);
            onProgress(++decoded / images);
        }
        const value = (name, c, i) => ch[name][pixel[i] * 4 + c];
        for (let i = 0; i < block.count; i++) {
            const t = base + i;
            const pos = [0, 1, 2].map((c) => fp16Unordered((value("pos_hi", c, i) << 8) | value("pos_lo", c, i)));
            splat[4 * t] = (value("color", 0, i) | value("color", 1, i) << 8 | value("color", 2, i) << 16
                | value("misc", 0, i) << 24) >>> 0;
            splat[4 * t + 1] = (pos[0] | pos[1] << 16) >>> 0;
            splat[4 * t + 2] = (pos[2] | value("quat_l", 0, i) << 16 | value("quat_l", 1, i) << 24) >>> 0;
            splat[4 * t + 3] = (value("scales", 0, i) | value("scales", 1, i) << 8 | value("scales", 2, i) << 16
                | value("quat_l", 2, i) << 24) >>> 0;
            motion[2 * t] = (value("quat_r", 0, i) | value("quat_r", 1, i) << 8 | value("quat_r", 2, i) << 16
                | value("time", 2, i) << 24) >>> 0;
            motion[2 * t + 1] = (value("time", 0, i) << 8) | value("time", 1, i);
            let row = 0;
            if (palette) row = ((value("misc", 2, i) << 8) | value("misc", 1, i)) * sh.coefficients;
            let paletteOffset = 0;
            levels.forEach(([degree, bits, words], li) => {
                const out = shWords[li], mask = (1 << bits) - 1;
                for (let f = 0; f < coefficients[li]; f++) {
                    const code = palette ? palette[row + paletteOffset + f]
                        : value(`sh${li + 1}_${Math.floor(f / 3)}`, f % 3, i) - 128;
                    const u = code & mask, bit = bits * f, w = t * words + (bit >>> 5), shift = bit & 31;
                    out[w] = (out[w] | (u << shift)) >>> 0;
                    if (shift + bits > 32) out[w + 1] = (out[w + 1] | (u >>> (32 - shift))) >>> 0;
                }
                paletteOffset += coefficients[li];
            });
        }
        base += block.count;
    }
    if (base !== n) throw new Error(`.4evs blocks hold ${base} primitives, the index says ${n}`);

    const parts = [header, splat, motion, ...shWords];
    const out = new Uint8Array(parts.reduce((s, p) => s + p.byteLength, 0));
    let offset = 0;
    for (const p of parts) {
        out.set(new Uint8Array(p.buffer, p.byteOffset, p.byteLength), offset);
        offset += p.byteLength;
    }
    return out.buffer;
}
