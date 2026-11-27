#include <stdint.h>
#include <stddef.h>
#include <wasm_simd128.h>

extern uint8_t __heap_base;

static inline uint32_t mem_pages_bytes(void) {
  return (uint32_t)__builtin_wasm_memory_size(0) << 16;
}

static inline void ensure_mem(uint32_t needed) {
  uint32_t cur = mem_pages_bytes();
  if (needed > cur) {
    uint32_t add = ((needed - cur) + 65535u) >> 16;
    __builtin_wasm_memory_grow(0, add);
  }
}

__attribute__((noinline))
static void copy_bytes(uint8_t *dst, const uint8_t *src, uint32_t n) {
  uint32_t i = 0;
  for (; i + 16 <= n; i += 16) wasm_v128_store(dst + i, wasm_v128_load(src + i));
  for (; i + 8 <= n; i += 8) *(uint64_t *)(dst + i) = *(const uint64_t *)(src + i);
  for (; i < n; i++) dst[i] = src[i];
}

static inline int eq_bytes(const uint8_t *a, const uint8_t *b, uint32_t n) {
  uint32_t i = 0;
  for (; i + 16 <= n; i += 16) {
    if (!wasm_i8x16_all_true(wasm_i8x16_eq(wasm_v128_load(a + i), wasm_v128_load(b + i)))) return 0;
  }
  for (; i + 8 <= n; i += 8) {
    if (*(const uint64_t *)(a + i) != *(const uint64_t *)(b + i)) return 0;
  }
  for (; i < n; i++) if (a[i] != b[i]) return 0;
  return 1;
}

static inline uint64_t hash_o1(const uint8_t *p, uint32_t n) {
  uint64_t h = (uint64_t)n * 0x9e3779b97f4a7c15ULL;
  if (n >= 8) {
    uint64_t w0 = *(const uint64_t *)(p);
    uint64_t w1 = *(const uint64_t *)(p + ((n - 8) >> 1));
    uint64_t w2 = *(const uint64_t *)(p + n - 8);
    h ^= w0 * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ w1) * 0x94d049bb133111ebULL;
    h = (h ^ w2) * 0xbf58476d1ce4e5b9ULL;
  } else if (n >= 4) {
    uint64_t w0 = *(const uint32_t *)(p);
    uint64_t w1 = *(const uint32_t *)(p + n - 4);
    h = (h ^ w0 ^ (w1 << 32)) * 0xbf58476d1ce4e5b9ULL;
  } else {
    uint64_t w = 0;
    for (uint32_t i = 0; i < n; i++) w = (w << 8) | p[i];
    h = (h ^ w) * 0xbf58476d1ce4e5b9ULL;
  }
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  return h ? h : 1ULL;
}

typedef struct { uint32_t off; uint32_t len; } LineSpan;
#define BARE_FLAG 0x80000000u
#define LEN_MASK  0x7fffffffu

typedef struct { uint8_t kind; int32_t count; } EditRun;
enum { OP_KEEP = 0, OP_DELETE = 1, OP_INSERT = 2 };

static uint32_t g_in_ptr = 0, g_in_cap = 0;
static uint32_t g_out_ptr = 0, g_out_cap = 0, g_out_start = 0, g_out_len = 0;
static uint32_t g_scratch_base = 0, g_consumed = 0;

static inline uint32_t align8(uint32_t x) { return (x + 7u) & ~7u; }

__attribute__((export_name("alloc_io")))
uint32_t alloc_io(uint32_t in_size, uint32_t out_cap) {
  uint32_t base = align8((uint32_t)(uintptr_t)&__heap_base);
  g_in_ptr = base;
  g_in_cap = align8(in_size + 64u);
  g_out_ptr = g_in_ptr + g_in_cap;
  g_out_cap = align8(out_cap + 128u);
  g_scratch_base = g_out_ptr + g_out_cap;
  ensure_mem(g_scratch_base + 256u * 1024u);
  return g_in_ptr;
}

__attribute__((export_name("get_out_ptr"))) uint32_t get_out_ptr(void) { return g_out_start; }
__attribute__((export_name("get_out_len"))) uint32_t get_out_len(void) { return g_out_len; }
__attribute__((export_name("get_consumed"))) uint32_t get_consumed(void) { return g_consumed; }

static uint8_t *g_out_buf;
static uint32_t g_out_pos;
static int g_out_overflow;

static inline void out_byte(uint8_t c) {
  if (g_out_pos < g_out_cap) g_out_buf[g_out_pos++] = c;
  else g_out_overflow = 1;
}

static inline void out_bytes(const uint8_t *p, uint32_t n) {
  if (g_out_pos + n <= g_out_cap) { copy_bytes(g_out_buf + g_out_pos, p, n); g_out_pos += n; }
  else g_out_overflow = 1;
}

__attribute__((noinline))
static uint8_t *fmt_str(uint8_t *dst, const char *s) {
  while (*s) *dst++ = (uint8_t)(*s++);
  return dst;
}

__attribute__((noinline))
static uint8_t *fmt_u32(uint8_t *dst, uint32_t v) {
  uint8_t tmp[12]; int n = 0;
  if (v == 0) { *dst++ = '0'; return dst; }
  while (v > 0) { tmp[n++] = (uint8_t)('0' + (v % 10u)); v /= 10u; }
  while (n > 0) *dst++ = tmp[--n];
  return dst;
}

typedef struct { EditRun *runs; uint32_t runs_len; } MyersCtx;

static inline void emit_run(MyersCtx *ctx, uint8_t kind, int32_t count) {
  if (count <= 0) return;
  if (ctx->runs_len > 0 && ctx->runs[ctx->runs_len - 1].kind == kind) ctx->runs[ctx->runs_len - 1].count += count;
  else { ctx->runs[ctx->runs_len].kind = kind; ctx->runs[ctx->runs_len].count = count; ctx->runs_len++; }
}

__attribute__((noinline))
static int myers_gap(MyersCtx *ctx, const uint32_t *a, int32_t oldLen,
                     const uint32_t *b, int32_t newLen, uint32_t scratch_cursor) {
  if (oldLen == 0) { emit_run(ctx, OP_INSERT, newLen); return 1; }
  if (newLen == 0) { emit_run(ctx, OP_DELETE, oldLen); return 1; }
  int32_t c0 = 0;
  while (c0 < oldLen && c0 < newLen && a[c0] == b[c0]) c0++;
  if (c0 >= oldLen && c0 >= newLen) { emit_run(ctx, OP_KEEP, c0); return 1; }

  int32_t maxEdit = oldLen + newLen;
  int32_t *V = (int32_t *)(uintptr_t)align8(scratch_cursor);
  uint32_t trace_start = align8(scratch_cursor + (uint32_t)(2 * maxEdit + 3) * 4u);
  int32_t *trace = (int32_t *)(uintptr_t)trace_start;
  int32_t offset = maxEdit + 1;
  const int32_t UNDEF = -3;

  ensure_mem(trace_start + 4096u);
  V[offset - 1] = UNDEF; V[offset] = c0 - 1; V[offset + 1] = UNDEF;
  trace[0] = (c0 << 1);

  int32_t fin_d = -1, fin_k = 0;
  uint32_t cur_mem_end = mem_pages_bytes();

  for (int32_t d = 1; d <= maxEdit; d++) {
    uint32_t base = ((uint32_t)d * (uint32_t)(d + 1)) >> 1;
    uint32_t need = trace_start + (base + (uint32_t)d + 2u) * 4u;
    if (need > cur_mem_end) { ensure_mem(need + 65536u); cur_mem_end = mem_pages_bytes(); }
    V[offset - d - 1] = UNDEF; V[offset + d + 1] = UNDEF;
    for (int32_t k = -d; k <= d; k += 2) {
      int32_t remOld = V[offset + k - 1], addOld = V[offset + k + 1];
      if (remOld != UNDEF) V[offset + k - 1] = UNDEF;
      int canRemove = (remOld != UNDEF) && (remOld + 1 < oldLen);
      int canAdd = (addOld != UNDEF) && (addOld - k < newLen);
      if (!canRemove && !canAdd) { V[offset + k] = UNDEF; continue; }
      int32_t byDel = canRemove ? (remOld + 1) : -2;
      int32_t byIns = canAdd ? addOld : -2;
      int32_t oldPos; uint32_t isDel;
      if (byDel >= byIns) { oldPos = byDel; isDel = 1; } else { oldPos = byIns; isDel = 0; }
      int32_t newPos = oldPos - k, common = 0;
      while (newPos + 1 < newLen && oldPos + 1 < oldLen && a[oldPos + 1] == b[newPos + 1]) { newPos++; oldPos++; common++; }
      trace[base + (uint32_t)((k + d) >> 1)] = (common << 1) | (int32_t)isDel;
      V[offset + k] = oldPos;
      if (oldPos + 1 >= oldLen && newPos + 1 >= newLen) { fin_d = d; fin_k = k; goto bt; }
    }
  }
  return 0;
bt:
  {
    uint32_t rev_off = align8(trace_start + (((uint32_t)(fin_d + 1) * (uint32_t)(fin_d + 2)) >> 1) * 4u);
    ensure_mem(rev_off + (uint32_t)(2 * fin_d + 2) * sizeof(EditRun));
    EditRun *rev = (EditRun *)(uintptr_t)rev_off;
    uint32_t rlen = 0;
    int32_t d = fin_d, k = fin_k;
    while (d > 0) {
      int32_t val = trace[(((uint32_t)d * (uint32_t)(d + 1)) >> 1) + (uint32_t)((k + d) >> 1)];
      int32_t common = val >> 1, isDel = val & 1;
      if (common > 0) rev[rlen++] = (EditRun){ OP_KEEP, common };
      rev[rlen++] = (EditRun){ isDel ? OP_DELETE : OP_INSERT, 1 };
      k = isDel ? (k - 1) : (k + 1); d--;
    }
    if ((trace[0] >> 1) > 0) rev[rlen++] = (EditRun){ OP_KEEP, trace[0] >> 1 };
    for (int32_t i = (int32_t)rlen - 1; i >= 0; i--) emit_run(ctx, rev[i].kind, rev[i].count);
  }
  return 1;
}

static int32_t find_json_str_end(const uint8_t *buf, uint32_t len, uint32_t pos) {
  const v128_t v_qt = wasm_i8x16_splat('"');
  while (pos + 64 <= len) {
    v128_t m0 = wasm_i8x16_eq(wasm_v128_load(buf + pos), v_qt);
    v128_t m1 = wasm_i8x16_eq(wasm_v128_load(buf + pos + 16), v_qt);
    v128_t m2 = wasm_i8x16_eq(wasm_v128_load(buf + pos + 32), v_qt);
    v128_t m3 = wasm_i8x16_eq(wasm_v128_load(buf + pos + 48), v_qt);
    if (!wasm_v128_any_true(wasm_v128_or(wasm_v128_or(m0, m1), wasm_v128_or(m2, m3)))) { pos += 64; continue; }
    int32_t k;
    if ((k = wasm_i8x16_bitmask(m0)) != 0) pos += (uint32_t)__builtin_ctz((uint32_t)k);
    else if ((k = wasm_i8x16_bitmask(m1)) != 0) pos += 16u + (uint32_t)__builtin_ctz((uint32_t)k);
    else if ((k = wasm_i8x16_bitmask(m2)) != 0) pos += 32u + (uint32_t)__builtin_ctz((uint32_t)k);
    else { k = wasm_i8x16_bitmask(m3); pos += 48u + (uint32_t)__builtin_ctz((uint32_t)k); }
    uint32_t bs = 0; while (pos > bs && buf[pos - 1 - bs] == '\\') bs++;
    if ((bs & 1u) == 0) return (int32_t)pos;
    pos++;
  }
  while (pos < len) {
    if (buf[pos] == '"') {
      uint32_t bs = 0; while (pos > bs && buf[pos - 1 - bs] == '\\') bs++;
      if ((bs & 1u) == 0) return (int32_t)pos;
    }
    pos++;
  }
  return -2;
}

__attribute__((noinline))
static int32_t scan_k_json_lines(const uint8_t *buf, uint32_t pos, uint32_t end,
                                 LineSpan *lines, uint64_t *hashes,
                                 uint32_t max_n, uint32_t *next_pos) {
  uint32_t count = 0, line_start = pos;
  const v128_t v_bs = wasm_i8x16_splat('\\');
  while (pos < end && count < max_n) {
    while (pos + 16 <= end) {
      int32_t mask = wasm_i8x16_bitmask(wasm_i8x16_eq(wasm_v128_load(buf + pos), v_bs));
      if (mask == 0) { pos += 16; continue; }
      pos += (uint32_t)__builtin_ctz((uint32_t)mask);
      goto esc;
    }
    while (pos < end && buf[pos] != '\\') pos++;
    if (pos >= end) break;
  esc:
    if (pos + 1 >= end) return -1;
    uint8_t c = buf[pos + 1];
    if (c == 'n') {
      pos += 2;
      uint32_t l = pos - line_start;
      lines[count].off = line_start; lines[count].len = l;
      hashes[count] = hash_o1(buf + line_start, l);
      count++; line_start = pos;
    } else if (c == 'u' || c == '/') return -1;
    else pos += 2;
  }
  if (pos == end && end > line_start && count < max_n) {
    uint32_t l = end - line_start;
    lines[count].off = line_start; lines[count].len = l | BARE_FLAG;
    hashes[count] = hash_o1(buf + line_start, l);
    count++; line_start = end;
  }
  *next_pos = line_start;
  return (int32_t)count;
}

static int32_t count_nl_scalar(const uint8_t *buf, uint32_t pos, uint32_t end) {
  int32_t nl = 0;
  while (pos < end) {
    if (buf[pos] == '\\') {
      if (pos + 1 >= end) return -1;
      uint8_t c = buf[pos + 1];
      if (c == 'n') nl++;
      else if (c == 'u' || c == '/') return -1;
      pos += 2;
    } else pos++;
  }
  return nl;
}

static uint32_t rewind_to_line_start(const uint8_t *buf, uint32_t str_start, uint32_t pos) {
  while (pos > str_start) {
    if (pos >= str_start + 2 && buf[pos - 1] == 'n' && buf[pos - 2] == '\\') {
      uint32_t bs = 0, q = pos - 2;
      while (q > str_start && buf[q - 1] == '\\') { bs++; q--; }
      if ((bs & 1u) == 0) return pos;
    }
    pos--;
  }
  return str_start;
}

static uint32_t get_prev_3_lines(const uint8_t *buf, uint32_t str_start, uint32_t pos, LineSpan *out) {
  LineSpan rev[3]; uint32_t cnt = 0;
  while (cnt < 3 && pos > str_start) {
    uint32_t ps = rewind_to_line_start(buf, str_start, pos - 2);
    rev[cnt++] = (LineSpan){ ps, pos - ps };
    pos = ps;
  }
  for (uint32_t i = 0; i < cnt; i++) out[i] = rev[cnt - 1 - i];
  return cnt;
}

typedef struct {
  const uint8_t *buf;
  int active;
  int32_t hunk_old_start, hunk_new_start, hunk_old_end, hunk_new_end;
  uint8_t *ops;
  LineSpan *spans;
  uint32_t len, cap, hunks_count, total_del, total_ins;
  int overflow;
} HunkBuf;

static inline void hb_push(HunkBuf *hb, uint8_t op, LineSpan sp) {
  if (hb->len < hb->cap) { hb->ops[hb->len] = op; hb->spans[hb->len] = sp; hb->len++; }
  else hb->overflow = 1;
}

__attribute__((noinline))
static void hb_flush(HunkBuf *hb) {
  if (!hb->active) return;
  hb->hunks_count++;
  uint8_t hdr[64];
  uint8_t *p = hdr;
  *p++ = '@'; *p++ = ' ';
  p = fmt_u32(p, (uint32_t)(hb->hunk_old_start + 1)); *p++ = ' ';
  p = fmt_u32(p, (uint32_t)(hb->hunk_old_end - hb->hunk_old_start)); *p++ = ' ';
  p = fmt_u32(p, (uint32_t)(hb->hunk_new_start + 1)); *p++ = ' ';
  p = fmt_u32(p, (uint32_t)(hb->hunk_new_end - hb->hunk_new_start));
  *p++ = '\\'; *p++ = 'n';
  out_bytes(hdr, (uint32_t)(p - hdr));

  const uint8_t *buf = hb->buf;
  for (uint32_t i = 0; i < hb->len; i++) {
    uint32_t l = hb->spans[i].len;
    out_byte(hb->ops[i]);
    out_bytes(buf + hb->spans[i].off, l & LEN_MASK);
    if (l & BARE_FLAG) out_bytes((const uint8_t *)"\\n%\\n", 5);
  }
  hb->active = 0; hb->len = 0;
}

__attribute__((noinline))
static int diff_lockstep_json(const uint8_t *buf,
                              uint32_t oldStart, uint32_t oldEnd,
                              uint32_t newStart, uint32_t newEnd,
                              int is_first, int is_last,
                              uint32_t scratch_start) {
  const uint32_t HEADER_RESERVE = 96u;
  g_out_pos = HEADER_RESERVE;
  g_out_overflow = 0;

  uint32_t cur = align8(scratch_start);
  const uint32_t WIN_MAX = 160u;
  LineSpan *winA = (LineSpan *)(uintptr_t)cur; cur = align8(cur + WIN_MAX * sizeof(LineSpan));
  LineSpan *winB = (LineSpan *)(uintptr_t)cur; cur = align8(cur + WIN_MAX * sizeof(LineSpan));
  uint64_t *hA = (uint64_t *)(uintptr_t)cur; cur = align8(cur + WIN_MAX * 8u);
  uint64_t *hB = (uint64_t *)(uintptr_t)cur; cur = align8(cur + WIN_MAX * 8u);
  uint32_t *idA = (uint32_t *)(uintptr_t)cur; cur = align8(cur + WIN_MAX * 4u);
  uint32_t *idB = (uint32_t *)(uintptr_t)cur; cur = align8(cur + WIN_MAX * 4u);
  EditRun *runs = (EditRun *)(uintptr_t)cur; cur = align8(cur + (WIN_MAX * 2u + 8u) * sizeof(EditRun));

  const uint32_t HB_CAP = 2048u;
  HunkBuf hb = { buf, 0, 0, 0, 0, 0, (uint8_t *)(uintptr_t)cur, NULL, 0, HB_CAP, 0, 0, 0, 0 };
  cur = align8(cur + HB_CAP);
  hb.spans = (LineSpan *)(uintptr_t)cur; cur = align8(cur + HB_CAP * sizeof(LineSpan));
  uint32_t myers_scratch = cur;
  ensure_mem(myers_scratch + 128u * 1024u);

  uint32_t origOldEnd = oldEnd;
  // Strip exact common suffix of lines BEFORE lockstep (matches makefun-diff 1.0.0's suffix strip!)
  int32_t suffix_lines = 0;
  {
    uint32_t sA = oldEnd, sB = newEnd;
    while (sA > oldStart && sB > newStart && buf[sA - 1] == buf[sB - 1]) { sA--; sB--; }
    // Advance sA (and sB by same delta) to the start of the first FULL matching line in the suffix
    if (sA < oldEnd) {
      if (sA > oldStart || sB > newStart) {
        // Check if sA is already at a line start (either sA == oldStart or preceded by unescaped `\n`)
        uint32_t lsA = rewind_to_line_start(buf, oldStart, sA);
        uint32_t lsB = rewind_to_line_start(buf, newStart, sB);
        if (lsA != sA || lsB != sB) {
          // Advance past the current partial line to the next `\n`
          uint32_t q = sA;
          while (q < oldEnd) {
            if (buf[q] == '\\') {
              if (q + 1 >= oldEnd) return 0;
              if (buf[q + 1] == 'n') { q += 2; break; }
              if (buf[q + 1] == 'u' || buf[q + 1] == '/') return 0;
              q += 2;
            } else q++;
          }
          uint32_t adv = q - sA;
          sA += adv; sB += adv;
        }
      }
      if (sA < oldEnd) {
        int32_t snl = count_nl_scalar(buf, sA, oldEnd);
        if (snl < 0) return 0;
        uint32_t ls = rewind_to_line_start(buf, sA, oldEnd);
        suffix_lines = snl + (ls < oldEnd ? 1 : 0);
        oldEnd = sA;
        newEnd = sB;
      }
    }
  }

  uint32_t pA = oldStart, pB = newStart;
  int32_t lineA = 0, lineB = 0, kept_since_change = 1000000;
  LineSpan trailing_buf[6];
  uint32_t trailing_cnt = 0;

  const v128_t v_bs = wasm_i8x16_splat('\\');
  const v128_t v_n  = wasm_i8x16_splat('n');
  const v128_t v_u  = wasm_i8x16_splat('u');
  const v128_t v_sl = wasm_i8x16_splat('/');

  while (pA < oldEnd || pB < newEnd) {
    // 1. BRANCHLESS FUSED 64-BYTE SIMD LOCKSTEP + `\n` COUNTING!
    uint32_t syncA = pA;
    uint32_t counted_to = pA;
    int32_t nl_acc = 0;

    while (pA + 65 <= oldEnd && pB + 65 <= newEnd) {
      v128_t a0 = wasm_v128_load(buf + pA),      b0 = wasm_v128_load(buf + pB);
      v128_t a1 = wasm_v128_load(buf + pA + 16), b1 = wasm_v128_load(buf + pB + 16);
      v128_t a2 = wasm_v128_load(buf + pA + 32), b2 = wasm_v128_load(buf + pB + 32);
      v128_t a3 = wasm_v128_load(buf + pA + 48), b3 = wasm_v128_load(buf + pB + 48);
      v128_t e0 = wasm_i8x16_eq(a0, b0), e1 = wasm_i8x16_eq(a1, b1);
      v128_t e2 = wasm_i8x16_eq(a2, b2), e3 = wasm_i8x16_eq(a3, b3);
      if (wasm_i8x16_all_true(wasm_v128_and(wasm_v128_and(e0, e1), wasm_v128_and(e2, e3)))) {
        v128_t s0 = wasm_v128_load(buf + pA + 1);
        v128_t s1 = wasm_v128_load(buf + pA + 17);
        v128_t s2 = wasm_v128_load(buf + pA + 33);
        v128_t s3 = wasm_v128_load(buf + pA + 49);

        v128_t bs0 = wasm_i8x16_eq(a0, v_bs), bs1 = wasm_i8x16_eq(a1, v_bs);
        v128_t bs2 = wasm_i8x16_eq(a2, v_bs), bs3 = wasm_i8x16_eq(a3, v_bs);

        // Check for rare `\\`, `\u`, `\/` in all 64 bytes at once!
        v128_t bad0 = wasm_v128_and(bs0, wasm_v128_or(wasm_i8x16_eq(s0, v_bs), wasm_v128_or(wasm_i8x16_eq(s0, v_u), wasm_i8x16_eq(s0, v_sl))));
        v128_t bad1 = wasm_v128_and(bs1, wasm_v128_or(wasm_i8x16_eq(s1, v_bs), wasm_v128_or(wasm_i8x16_eq(s1, v_u), wasm_i8x16_eq(s1, v_sl))));
        v128_t bad2 = wasm_v128_and(bs2, wasm_v128_or(wasm_i8x16_eq(s2, v_bs), wasm_v128_or(wasm_i8x16_eq(s2, v_u), wasm_i8x16_eq(s2, v_sl))));
        v128_t bad3 = wasm_v128_and(bs3, wasm_v128_or(wasm_i8x16_eq(s3, v_bs), wasm_v128_or(wasm_i8x16_eq(s3, v_u), wasm_i8x16_eq(s3, v_sl))));
        if (__builtin_expect(wasm_v128_any_true(wasm_v128_or(wasm_v128_or(bad0, bad1), wasm_v128_or(bad2, bad3))), 0)) {
          return 0; // rare escape -> fallback
        }

        uint32_t m0 = (uint32_t)wasm_i8x16_bitmask(wasm_v128_and(bs0, wasm_i8x16_eq(s0, v_n)));
        uint32_t m1 = (uint32_t)wasm_i8x16_bitmask(wasm_v128_and(bs1, wasm_i8x16_eq(s1, v_n)));
        uint32_t m2 = (uint32_t)wasm_i8x16_bitmask(wasm_v128_and(bs2, wasm_i8x16_eq(s2, v_n)));
        uint32_t m3 = (uint32_t)wasm_i8x16_bitmask(wasm_v128_and(bs3, wasm_i8x16_eq(s3, v_n)));
        nl_acc += __builtin_popcount(m0 | (m1 << 16)) + __builtin_popcount(m2 | (m3 << 16));
        pA += 64; pB += 64;
        counted_to = pA;
        continue;
      }
      int32_t m;
      if ((m = wasm_i8x16_bitmask(e0)) != 0xffff) { uint32_t d = (uint32_t)__builtin_ctz((uint32_t)(~m & 0xffff)); pA += d; pB += d; }
      else if ((m = wasm_i8x16_bitmask(e1)) != 0xffff) { uint32_t d = 16u + (uint32_t)__builtin_ctz((uint32_t)(~m & 0xffff)); pA += d; pB += d; }
      else if ((m = wasm_i8x16_bitmask(e2)) != 0xffff) { uint32_t d = 32u + (uint32_t)__builtin_ctz((uint32_t)(~m & 0xffff)); pA += d; pB += d; }
      else { m = wasm_i8x16_bitmask(e3); uint32_t d = 48u + (uint32_t)__builtin_ctz((uint32_t)(~m & 0xffff)); pA += d; pB += d; }
      goto mismatch;
    }
    while (pA < oldEnd && pB < newEnd && buf[pA] == buf[pB]) { pA++; pB++; }
    if (pA == oldEnd && pB == newEnd) {
      // Note: if counted_to > syncA and buf[counted_to - 1] == '\\' && buf[counted_to] == 'n',
      // that `\n` was ALREADY counted by s3's lane 15! So start scalar count at counted_to + 1 if so!
      uint32_t sc_from = counted_to;
      if (sc_from > syncA && buf[sc_from - 1] == '\\') {
        if (sc_from < oldEnd && (buf[sc_from] == 'u' || buf[sc_from] == '/')) return 0;
        sc_from++;
      }
      int32_t tn = count_nl_scalar(buf, sc_from, oldEnd);
      if (tn < 0) return 0;
      nl_acc += tn;
      uint32_t ls = rewind_to_line_start(buf, syncA, oldEnd);
      int32_t matched_lines = nl_acc + (ls < oldEnd ? 1 : 0);
      if (hb.active && matched_lines > 0) {
        int32_t emitted = 0;
        for (uint32_t q = 0; q < trailing_cnt && emitted < 3; q++) {
          hb_push(&hb, '=', trailing_buf[q]); hb.hunk_old_end++; hb.hunk_new_end++; emitted++;
        }
        int32_t need = 3 - emitted;
        if (need > 0) {
          uint32_t sp = syncA; LineSpan tmpL[3]; uint64_t tmpH[3];
          int32_t sc = scan_k_json_lines(buf, syncA, oldEnd, tmpL, tmpH, (uint32_t)need, &sp);
          if (sc < 0) return 0;
          for (int32_t t = 0; t < sc && t < need; t++) { hb_push(&hb, '=', tmpL[t]); hb.hunk_old_end++; hb.hunk_new_end++; }
        }
        hb_flush(&hb);
      }
      lineA += matched_lines; lineB += matched_lines;
      break;
    }

  mismatch:;
    uint32_t line_pA = rewind_to_line_start(buf, syncA, pA);
    uint32_t back = pA - line_pA;
    pA = line_pA; pB -= back;

    if (pA > syncA) {
      int32_t nl = nl_acc;
      if (pA > counted_to) {
        uint32_t sc_from = counted_to;
        if (sc_from > syncA && buf[sc_from - 1] == '\\') {
          if (sc_from < pA && (buf[sc_from] == 'u' || buf[sc_from] == '/')) return 0;
          sc_from++;
        }
        int32_t add = count_nl_scalar(buf, sc_from, pA);
        if (add < 0) return 0;
        nl += add;
      } else if (pA < counted_to) {
        // Subtract newlines in [pA..counted_to), plus 1 if buf[counted_to-1]=='\\' && buf[counted_to]=='n'
        int32_t sub = count_nl_scalar(buf, pA, counted_to - (buf[counted_to - 1] == '\\' ? 1u : 0u));
        if (sub < 0) return 0;
        if (buf[counted_to - 1] == '\\' && buf[counted_to] == 'n') sub++;
        nl -= sub;
      } else {
        // pA == counted_to: if buf[counted_to-1]=='\\' && buf[counted_to]=='n', that was impossible because pA is a line start!
      }
      if (hb.active) {
        if (kept_since_change + nl > 6) {
          int32_t emitted = 0;
          for (uint32_t q = 0; q < trailing_cnt && emitted < 3; q++) {
            hb_push(&hb, '=', trailing_buf[q]); hb.hunk_old_end++; hb.hunk_new_end++; emitted++;
          }
          int32_t need = 3 - emitted;
          if (need > 0) {
            uint32_t sp = syncA; LineSpan tmpL[3]; uint64_t tmpH[3];
            int32_t sc = scan_k_json_lines(buf, syncA, pA, tmpL, tmpH, (uint32_t)need, &sp);
            if (sc < 0) return 0;
            for (int32_t t = 0; t < sc; t++) { hb_push(&hb, '=', tmpL[t]); hb.hunk_old_end++; hb.hunk_new_end++; }
          }
          hb_flush(&hb);
          trailing_cnt = 0;
        } else {
          uint32_t sp = syncA; LineSpan tmpL[6]; uint64_t tmpH[6];
          int32_t sc = scan_k_json_lines(buf, syncA, pA, tmpL, tmpH, (uint32_t)nl, &sp);
          if (sc < 0) return 0;
          for (int32_t t = 0; t < sc; t++) trailing_buf[trailing_cnt++] = tmpL[t];
        }
      }
      kept_since_change += nl;
      lineA += nl; lineB += nl;
    }

    // 2. Progressive window scan: 8 -> 42 -> 160 lines!
    uint32_t nextA = pA, nextB = pB;
    int32_t wA = 0, wB = 0, sync_ia = -1, sync_ib = -1, reached_eof = 0, d_start = 1;
    static const uint32_t STAGES[3] = { 8u, 42u, 160u };
    for (int st = 0; st < 3; st++) {
      uint32_t target = STAGES[st];
      if ((uint32_t)wA < target && nextA < oldEnd) {
        int32_t add = scan_k_json_lines(buf, nextA, oldEnd, winA + wA, hA + wA, target - (uint32_t)wA, &nextA);
        if (add < 0) return 0;
        wA += add;
      }
      if ((uint32_t)wB < target && nextB < newEnd) {
        int32_t add = scan_k_json_lines(buf, nextB, newEnd, winB + wB, hB + wB, target - (uint32_t)wB, &nextB);
        if (add < 0) return 0;
        wB += add;
      }
      if (nextA == oldEnd && nextB == newEnd) { sync_ia = wA; sync_ib = wB; reached_eof = 1; goto found_sync; }

      int32_t limA = wA - 4, limB = wB - 4;
      int32_t max_d = (st == 0) ? 4 : (st == 1 ? 36 : 150);
      if (max_d > limA + limB) max_d = limA + limB;

      for (int32_t d = d_start; d <= max_d; d++) {
        int32_t ia_min = d - limB; if (ia_min < 0) ia_min = 0;
        int32_t ia_max = d; if (ia_max > limA) ia_max = limA;
        for (int32_t ia = ia_min; ia <= ia_max; ia++) {
          int32_t ib = d - ia;
          if (hA[ia] != hB[ib] || winA[ia].len != winB[ib].len) continue;
          if (hA[ia + 1] != hB[ib + 1] || winA[ia + 1].len != winB[ib + 1].len) continue;
          if (hA[ia + 2] != hB[ib + 2] || winA[ia + 2].len != winB[ib + 2].len) continue;
          if (hA[ia + 3] != hB[ib + 3] || winA[ia + 3].len != winB[ib + 3].len) continue;

          int long_cnt = 0, ok = 1;
          for (int t = 0; t < 4; t++) {
            uint32_t l = winA[ia + t].len & LEN_MASK;
            if (l >= 16) long_cnt++;
            if (!eq_bytes(buf + winA[ia + t].off, buf + winB[ib + t].off, l)) { ok = 0; break; }
          }
          if (!ok || long_cnt < 3) continue;

          uint64_t ha0 = hA[ia]; uint32_t la0 = winA[ia].len;
          int uniq = 1;
          for (int32_t u = 0; u < ia; u++) {
            if (hA[u] == ha0 && winA[u].len == la0 && eq_bytes(buf + winA[u].off, buf + winA[ia].off, la0 & LEN_MASK)) { uniq = 0; break; }
          }
          if (!uniq) continue;
          for (int32_t v = 0; v < ib; v++) {
            if (hB[v] == ha0 && winB[v].len == la0 && eq_bytes(buf + winB[v].off, buf + winA[ia].off, la0 & LEN_MASK)) { uniq = 0; break; }
          }
          if (!uniq) continue;

          sync_ia = ia; sync_ib = ib; goto found_sync;
        }
      }
      d_start = max_d + 1;
    }
    return 0;

  found_sync:
    {
      uint32_t next_id = 1;
      for (int32_t i = 0; i < sync_ia; i++) {
        uint32_t found = 0;
        for (int32_t k = 0; k < i; k++) {
          if (hA[k] == hA[i] && winA[k].len == winA[i].len && eq_bytes(buf + winA[k].off, buf + winA[i].off, winA[i].len & LEN_MASK)) { found = idA[k]; break; }
        }
        idA[i] = found ? found : next_id++;
      }
      for (int32_t j = 0; j < sync_ib; j++) {
        uint32_t found = 0;
        for (int32_t k = 0; k < sync_ia; k++) {
          if (hA[k] == hB[j] && winA[k].len == winB[j].len && eq_bytes(buf + winA[k].off, buf + winB[j].off, winB[j].len & LEN_MASK)) { found = idA[k]; break; }
        }
        idB[j] = found ? found : 0x80000000u;
      }

      MyersCtx ctx = { runs, 0 };
      if (reached_eof) {
        int32_t suf = 0;
        while (suf < sync_ia && suf < sync_ib && idA[sync_ia - 1 - suf] == idB[sync_ib - 1 - suf]) suf++;
        myers_gap(&ctx, idA, sync_ia - suf, idB, sync_ib - suf, myers_scratch);
        if (suf > 0) emit_run(&ctx, OP_KEEP, suf);
      } else {
        myers_gap(&ctx, idA, sync_ia, idB, sync_ib, myers_scratch);
      }

      int32_t o = 0, p = 0; uint32_t r = 0;
      while (r < ctx.runs_len) {
        if (ctx.runs[r].kind == OP_KEEP) {
          int32_t cnt = ctx.runs[r].count;
          for (int32_t t = 0; t < cnt; t++) {
            if (hb.active) {
              if (kept_since_change < 6) trailing_buf[trailing_cnt++] = winA[o + t];
              else if (kept_since_change == 6) {
                for (int32_t q = 0; q < 3 && q < (int32_t)trailing_cnt; q++) {
                  hb_push(&hb, '=', trailing_buf[q]); hb.hunk_old_end++; hb.hunk_new_end++;
                }
                hb_flush(&hb); trailing_cnt = 0;
              }
            }
            kept_since_change++;
          }
          o += cnt; p += cnt; r++; continue;
        }
        int32_t del_start = o, ins_start = p, dels = 0, ins = 0;
        while (r < ctx.runs_len && ctx.runs[r].kind != OP_KEEP) {
          if (ctx.runs[r].kind == OP_DELETE) { dels += ctx.runs[r].count; o += ctx.runs[r].count; }
          else { ins += ctx.runs[r].count; p += ctx.runs[r].count; }
          r++;
        }
        int32_t abs_o = lineA + del_start, abs_p = lineB + ins_start;
        if (!hb.active) {
          int32_t lead = abs_o < 3 ? abs_o : 3;
          hb.active = 1;
          hb.hunk_old_start = abs_o - lead; hb.hunk_new_start = abs_p - lead;
          hb.hunk_old_end = hb.hunk_old_start; hb.hunk_new_end = hb.hunk_new_start;
          hb.len = 0;
          LineSpan lead_lines[3];
          int32_t from_win = del_start < lead ? del_start : lead;
          int32_t from_before = lead - from_win;
          if (from_before > 0) {
            LineSpan prev3[3];
            uint32_t got = get_prev_3_lines(buf, oldStart, pA, prev3);
            for (int32_t t = 0; t < from_before; t++) lead_lines[t] = prev3[got - (uint32_t)from_before + (uint32_t)t];
          }
          for (int32_t t = 0; t < from_win; t++) lead_lines[from_before + t] = winA[del_start - from_win + t];
          for (int32_t t = 0; t < lead; t++) { hb_push(&hb, '=', lead_lines[t]); hb.hunk_old_end++; hb.hunk_new_end++; }
        } else {
          for (uint32_t t = 0; t < trailing_cnt; t++) { hb_push(&hb, '=', trailing_buf[t]); hb.hunk_old_end++; hb.hunk_new_end++; }
          trailing_cnt = 0;
        }
        for (int32_t t = 0; t < dels; t++) { hb_push(&hb, '-', winA[del_start + t]); hb.hunk_old_end++; }
        for (int32_t t = 0; t < ins; t++) { hb_push(&hb, '+', winB[ins_start + t]); hb.hunk_new_end++; }
        hb.total_del += (uint32_t)dels; hb.total_ins += (uint32_t)ins;
        kept_since_change = 0; trailing_cnt = 0;
        if (hb.overflow) return 0;
      }

      if (reached_eof) {
        lineA += sync_ia; lineB += sync_ib;
        break;
      }
      pA = winA[sync_ia].off; pB = winB[sync_ib].off;
      lineA += sync_ia; lineB += sync_ib;
    }
  }

  if (hb.active) {
    int32_t emitted = 0;
    for (uint32_t t = 0; t < trailing_cnt && emitted < 3; t++) {
      hb_push(&hb, '=', trailing_buf[t]); hb.hunk_old_end++; hb.hunk_new_end++; emitted++;
    }
    int32_t need = 3 - emitted;
    if (need > 0 && suffix_lines > 0) {
      uint32_t sp = oldEnd; LineSpan tmpL[3]; uint64_t tmpH[3];
      int32_t sc = scan_k_json_lines(buf, oldEnd, origOldEnd, tmpL, tmpH, (uint32_t)need, &sp);
      if (sc < 0) return 0;
      for (int32_t t = 0; t < sc && t < need; t++) {
        hb_push(&hb, '=', tmpL[t]); hb.hunk_old_end++; hb.hunk_new_end++;
      }
    }
    hb_flush(&hb);
  }
  lineA += suffix_lines;
  lineB += suffix_lines;
  out_byte('"');
  if (is_last) out_byte(']');
  if (g_out_overflow || hb.overflow) return 0;

  uint32_t body_end = g_out_pos;
  uint8_t hdr[96];
  uint8_t *hp = hdr;
  *hp++ = is_first ? '[' : ','; *hp++ = '"';
  hp = fmt_str(hp, "makefun-diff/1 old="); hp = fmt_u32(hp, (uint32_t)lineA);
  hp = fmt_str(hp, " new="); hp = fmt_u32(hp, (uint32_t)lineB);
  hp = fmt_str(hp, " hunks="); hp = fmt_u32(hp, hb.hunks_count);
  hp = fmt_str(hp, " deleted="); hp = fmt_u32(hp, hb.total_del);
  hp = fmt_str(hp, " inserted="); hp = fmt_u32(hp, hb.total_ins);
  *hp++ = '\\'; *hp++ = 'n';

  uint32_t hlen = (uint32_t)(hp - hdr);
  uint32_t start_off = HEADER_RESERVE - hlen;
  copy_bytes(g_out_buf + start_off, hdr, hlen);
  g_out_start = g_out_ptr + start_off;
  g_out_len = body_end - start_off;
  return 1;
}

static inline uint32_t skip_ws(const uint8_t *buf, uint32_t len, uint32_t pos) {
  while (pos < len) { uint8_t c = buf[pos]; if (c == ' ' || c == '\t' || c == '\n' || c == '\r') pos++; else break; }
  return pos;
}

static int32_t skip_json_string(const uint8_t *buf, uint32_t len, uint32_t pos) {
  if (pos >= len) return -2;
  if (buf[pos] != '"') return -1;
  int32_t e = find_json_str_end(buf, len, pos + 1);
  return e < 0 ? e : e + 1;
}

static int32_t match_key(const uint8_t *buf, uint32_t len, uint32_t pos, const char *key, uint32_t klen) {
  if (pos + klen + 2 > len) return -2;
  if (buf[pos] != '"' || buf[pos + klen + 1] != '"') return -1;
  for (uint32_t i = 0; i < klen; i++) if (buf[pos + 1 + i] != (uint8_t)key[i]) return -1;
  return (int32_t)(pos + klen + 2);
}

__attribute__((export_name("stream_next_case")))
int32_t stream_next_case(uint32_t avail_len, int32_t is_first) {
  const uint8_t *buf = (const uint8_t *)(uintptr_t)g_in_ptr;
  g_out_buf = (uint8_t *)(uintptr_t)g_out_ptr;
  uint32_t pos = skip_ws(buf, avail_len, 0);
  if (is_first) {
    if (pos >= avail_len) return -2;
    if (buf[pos] != '[') return 0;
    pos = skip_ws(buf, avail_len, pos + 1);
    if (pos >= avail_len) return -2;
    if (buf[pos] == ']') {
      g_out_buf[0] = '['; g_out_buf[1] = ']';
      g_out_start = g_out_ptr; g_out_len = 2; g_consumed = pos + 1;
      return 3;
    }
  }
  if (pos >= avail_len) return -2;
  if (buf[pos] != '{') return 0;
  pos = skip_ws(buf, avail_len, pos + 1);

  int got_input = 0, got_old = 0, got_new = 0;
  uint32_t oldStart = 0, oldEnd = 0, newStart = 0, newEnd = 0;

  while (1) {
    pos = skip_ws(buf, avail_len, pos);
    if (pos >= avail_len) return -2;
    if (buf[pos] == '}') { pos++; break; }
    int32_t k_end;
    if ((k_end = match_key(buf, avail_len, pos, "id", 2)) > 0) {
      pos = skip_ws(buf, avail_len, (uint32_t)k_end);
      if (pos >= avail_len) return -2;
      if (buf[pos] != ':') return 0;
      pos = skip_ws(buf, avail_len, pos + 1);
      int32_t s_end = skip_json_string(buf, avail_len, pos);
      if (s_end < 0) return s_end == -2 ? -2 : 0;
      pos = (uint32_t)s_end;
    } else if (k_end == -2) return -2;
    else if ((k_end = match_key(buf, avail_len, pos, "input", 5)) > 0) {
      pos = skip_ws(buf, avail_len, (uint32_t)k_end);
      if (pos >= avail_len) return -2;
      if (buf[pos] != ':') return 0;
      pos = skip_ws(buf, avail_len, pos + 1);
      if (pos >= avail_len) return -2;
      if (buf[pos] != '{') return 0;
      pos = skip_ws(buf, avail_len, pos + 1);
      while (1) {
        pos = skip_ws(buf, avail_len, pos);
        if (pos >= avail_len) return -2;
        if (buf[pos] == '}') { pos++; break; }
        int32_t ik_end;
        if ((ik_end = match_key(buf, avail_len, pos, "old", 3)) > 0) {
          pos = skip_ws(buf, avail_len, (uint32_t)ik_end);
          if (pos >= avail_len) return -2;
          if (buf[pos] != ':') return 0;
          pos = skip_ws(buf, avail_len, pos + 1);
          if (pos >= avail_len) return -2;
          if (buf[pos] != '"') return 0;
          oldStart = pos + 1;
          int32_t e = find_json_str_end(buf, avail_len, oldStart);
          if (e < 0) return e == -2 ? -2 : 0;
          oldEnd = (uint32_t)e; pos = oldEnd + 1; got_old = 1;
        } else if (ik_end == -2) return -2;
        else if ((ik_end = match_key(buf, avail_len, pos, "new", 3)) > 0) {
          pos = skip_ws(buf, avail_len, (uint32_t)ik_end);
          if (pos >= avail_len) return -2;
          if (buf[pos] != ':') return 0;
          pos = skip_ws(buf, avail_len, pos + 1);
          if (pos >= avail_len) return -2;
          if (buf[pos] != '"') return 0;
          newStart = pos + 1;
          int32_t e = find_json_str_end(buf, avail_len, newStart);
          if (e < 0) return e == -2 ? -2 : 0;
          newEnd = (uint32_t)e; pos = newEnd + 1; got_new = 1;
        } else if (ik_end == -2) return -2;
        else return 0;
        pos = skip_ws(buf, avail_len, pos);
        if (pos >= avail_len) return -2;
        if (buf[pos] == ',') pos++;
      }
      got_input = 1;
    } else if (k_end == -2) return -2;
    else return 0;
    pos = skip_ws(buf, avail_len, pos);
    if (pos >= avail_len) return -2;
    if (buf[pos] == ',') pos++;
  }

  if (!got_input || !got_old || !got_new) return 0;
  pos = skip_ws(buf, avail_len, pos);
  if (pos >= avail_len) return -2;
  int done = 0;
  if (buf[pos] == ',') pos++;
  else if (buf[pos] == ']') { pos++; done = 1; }
  else return 0;

  if (!diff_lockstep_json(buf, oldStart, oldEnd, newStart, newEnd, is_first, done, g_scratch_base)) return 0;
  g_consumed = pos;
  return done ? 2 : 1;
}
