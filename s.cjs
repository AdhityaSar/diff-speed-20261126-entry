'use strict';
const v8 = require('node:v8');
v8.setFlagsFromString('--no-incremental-marking --no-wasm-tier-up');

const fs = require('node:fs');
const wasmBytes = fs.readFileSync(__dirname + '/diff.wasm');
const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes));
const { memory, alloc_io, get_out_ptr, get_out_len, get_consumed, stream_next_case } = inst.exports;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const inPath = INPUT_DIR + '/cases.json';
const outPath = OUTPUT_DIR + '/answers.json';

function runStreaming() {
  const IN_CAP = 3 * 1024 * 1024;
  const OUT_CAP = 1536 * 1024;
  const inPtr = alloc_io(IN_CAP, OUT_CAP);
  const inFd = fs.openSync(inPath, 'r');
  const outFd = fs.openSync(outPath, 'w', 0o644);
  let avail = 0;
  let eof = false;
  let isFirst = 1;

  try {
    while (true) {
      if (!eof && avail < IN_CAP) {
        const mem = new Uint8Array(memory.buffer, inPtr + avail, IN_CAP - avail);
        const n = fs.readSync(inFd, mem, 0, IN_CAP - avail, null);
        if (n === 0) eof = true;
        else avail += n;
      }

      const rc = stream_next_case(avail, isFirst);
      if (rc === -2) {
        if (eof || avail >= IN_CAP) return false;
        continue;
      }
      if (rc === 0) return false;

      const outPtr = get_out_ptr();
      const outLen = get_out_len();
      const outView = new Uint8Array(memory.buffer, outPtr, outLen);
      let written = 0;
      while (written < outLen) {
        written += fs.writeSync(outFd, outView, written, outLen - written);
      }

      const consumed = get_consumed();
      const rem = avail - consumed;
      if (rem > 0) {
        new Uint8Array(memory.buffer).copyWithin(inPtr, inPtr + consumed, inPtr + avail);
      }
      avail = rem;
      isFirst = 0;
      if (rc === 2 || rc === 3) return true;
    }
  } finally {
    fs.closeSync(inFd);
    fs.closeSync(outFd);
  }
}

if (!runStreaming()) {
  import('./solve.js').then(({ run }) => {
    const cases = JSON.parse(fs.readFileSync(inPath, 'utf8'));
    const answers = new Array(cases.length);
    for (let i = 0; i < cases.length; i++) answers[i] = run(cases[i].input);
    fs.writeFileSync(outPath, JSON.stringify(answers));
  });
}
