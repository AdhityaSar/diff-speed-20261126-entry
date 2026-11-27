'use strict';
require('node:v8').setFlagsFromString('--no-incremental-marking --liftoff-only');

const fs = require('node:fs');
const inst = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(__dirname + '/fast.wasm')));
const { memory, alloc_io, get_out_ptr, get_out_len, get_consumed, stream_next_case } = inst.exports;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const inPath = INPUT_DIR + '/cases.json';
const outPath = OUTPUT_DIR + '/answers.json';

function runStreaming() {
  const IN_CAP = 4 * 1024 * 1024;
  const CHUNK = 2621440; // 2.5 MiB initial read to minimize cold pages; grows on -2 if a case is larger
  const OUT_CAP = 1024 * 1024;
  const inPtr = alloc_io(IN_CAP, OUT_CAP);
  const inFd = fs.openSync(inPath, 'r');
  const outFd = fs.openSync(outPath, 'w', 0o644);
  let avail = 0;
  let eof = false;
  let isFirst = 1;
  let want = CHUNK;

  try {
    while (true) {
      if (!eof && avail < want) {
        const toRead = Math.min(want - avail, IN_CAP - avail);
        const mem = new Uint8Array(memory.buffer, inPtr + avail, toRead);
        const n = fs.readSync(inFd, mem, 0, toRead, null);
        if (n === 0) eof = true;
        else avail += n;
      }

      const rc = stream_next_case(avail, isFirst);
      if (rc === -2) {
        if (eof || avail >= IN_CAP) return false;
        want = IN_CAP;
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
      want = CHUNK;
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
