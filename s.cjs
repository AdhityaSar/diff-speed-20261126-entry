'use strict';
require('node:v8').setFlagsFromString('--no-incremental-marking --liftoff-only --no-wasm-tier-up');

const fs = require('node:fs');
const inst = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(__dirname + '/fast.wasm')));
const { memory, alloc_io, get_out_ptr, get_out_len, get_consumed, stream_next_case } = inst.exports;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const inPath = INPUT_DIR + '/cases.json';
const outPath = OUTPUT_DIR + '/answers.json';

function runStreaming() {
  const IN_CAP = 3407872; // 3.25 MiB
  const CHUNK = 2490368;  // 2.375 MiB initial read -> ~3.1 MiB total touched pages!
  const OUT_CAP = 786432; // 768 KiB
  const inPtr = alloc_io(IN_CAP, OUT_CAP);
  const u8 = new Uint8Array(memory.buffer);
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
        const n = fs.readSync(inFd, u8, inPtr + avail, toRead, null);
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
      let written = 0;
      while (written < outLen) {
        written += fs.writeSync(outFd, u8, outPtr + written, outLen - written);
      }

      const consumed = get_consumed();
      const rem = avail - consumed;
      if (rem > 0) {
        u8.copyWithin(inPtr, inPtr + consumed, inPtr + avail);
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
