import { openSync, fstatSync, readSync, closeSync, readFileSync, writeFileSync } from 'node:fs';

const wasmBytes = readFileSync(new URL('./diff.wasm', import.meta.url));
const wasmInst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes));
const { memory, alloc_io, get_out_ptr, get_out_len, process_cases_json, diff_single_utf8 } = wasmInst.exports;

/**
 * Zero-copy file-to-WASM-to-file fast path for /input/cases.json -> /output/answers.json.
 * Returns true if handled directly, or false to trigger JSON.parse fallback.
 */
export function runFileDirect(inPath, outPath) {
  const fd = openSync(inPath, 'r');
  let inLen;
  let inPtr;
  try {
    inLen = fstatSync(fd).size;
    const outCap = Math.max(2 * 1024 * 1024, inLen + 1024 * 1024);
    inPtr = alloc_io(inLen, outCap);
    const dst = new Uint8Array(memory.buffer, inPtr, inLen);
    let offset = 0;
    while (offset < inLen) {
      const n = readSync(fd, dst, offset, inLen - offset, null);
      if (n <= 0) break;
      offset += n;
    }
  } finally {
    closeSync(fd);
  }
  const ok = process_cases_json(inLen);
  if (!ok) return false;
  const outPtr = get_out_ptr();
  const outLen = get_out_len();
  writeFileSync(outPath, new Uint8Array(memory.buffer, outPtr, outLen));
  return true;
}

/**
 * Drop-in replacement for makefun-diff 1.0.0 diffPatch({ old, new }).
 */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const oldBuf = Buffer.from(input.old, 'utf8');
  const newBuf = Buffer.from(input.new, 'utf8');
  const inLen = oldBuf.byteLength + newBuf.byteLength;
  const outCap = Math.max(1024 * 1024, inLen * 2 + 256 * 1024);
  const inPtr = alloc_io(inLen, outCap);
  const mem = new Uint8Array(memory.buffer);
  mem.set(oldBuf, inPtr);
  mem.set(newBuf, inPtr + oldBuf.byteLength);
  diff_single_utf8(oldBuf.byteLength, newBuf.byteLength);
  const outPtr = get_out_ptr();
  const outLen = get_out_len();
  return Buffer.from(memory.buffer, outPtr, outLen).toString('utf8');
}
