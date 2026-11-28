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

static inline void copy_bytes_fast(uint8_t *dst, const uint8_t *src, uint32_t n) {
  uint32_t i = 0;
  for (; i + 16 <= n; i += 16) wasm_v128_store(dst + i, wasm_v128_load(src + i));
  if (i < n) {
    if (i + 8 <= n) { *(uint64_t *)(dst + i) = *(const uint64_t *)(src + i); i += 8; }
    if (i + 4 <= n) { *(uint32_t *)(dst + i) = *(const uint32_t *)(src + i); i += 4; }
    while (i < n) { dst[i] = src[i]; i++; }
  }
}

// Wild-copy: safe when dst has at least 16 bytes of slack past n!
static inline uint8_t *wild_copy(uint8_t *dst, const uint8_t *src, uint32_t n) {
  wasm_v128_store(dst, wasm_v128_load(src));
  if (n > 16) {
    uint32_t i = 16;
    do {
      wasm_v128_store(dst + i, wasm_v128_load(src + i));
      i += 16;
    } while (i < n);
  }
  return dst + n;
}

static inline int eq_bytes(const uint8_t *a, const uint8_t *b, uint32_t n) {
  uint32_t i = 0;
  for (; i + 16 <= n; i += 16) {
    if (!wasm_i8x16_all_true(wasm_i8x16_eq(wasm_v128_load(a + i), wasm_v128_load(b + i)))) return 0;
  }
  if (i + 8 <= n) {
    if (*(const uint64_t *)(a + i) != *(const uint64_t *)(b + i)) return 0;
    i += 8;
  }
  if (i + 4 <= n) {
    if (*(const uint32_t *)(a + i) != *(const uint32_t *)(b + i)) return 0;
    i += 4;
  }
  while (i < n) { if (a[i] != b[i]) return 0; i++; }
  return 1;
}

static inline uint32_t hash32(const uint8_t *p, uint32_t n) {
  uint32_t h = n * 0x9e3779b1u;
  if (n >= 8) {
    uint32_t w0 = *(const uint32_t *)(p);
    uint32_t w1 = *(const uint32_t *)(p + (n >> 1) - 2);
    uint32_t w2 = *(const uint32_t *)(p + n - 4);
    h = (h ^ w0) * 0x85ebca6bu;
    h = (h ^ w1) * 0xc2b2ae35u;
    h ^= w2;
  } else if (n >= 4) {
    h = (h ^ *(const uint32_t *)(p)) * 0x85ebca6bu ^ *(const uint32_t *)(p + n - 4);
  } else {
    uint32_t w = 0;
    for (uint32_t i = 0; i < n; i++) w = (w << 8) | p[i];
    h = (h ^ w) * 0x85ebca6bu;
  }
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  return h ? h : 1u;
}

typedef struct { uint32_t off; uint32_t len; } LineSpan;
#define BARE_FLAG 0x80000000u
#define LEN_MASK  0x7fffffffu

typedef struct { uint8_t kind; int32_t count; } EditRun;
enum { OP_KEEP = 0, OP_DELETE = 1, OP_INSERT = 2 };

static uint32_t g_out_ptr = 0, g_out_cap = 0, g_out_start = 0, g_out_len = 0;
static uint32_t g_scratch_base = 0;
static uint32_t g_in_ptr = 0, g_in_cap = 0, g_consumed = 0;

static inline uint32_t align16(uint32_t x) { return (x + 15u) & ~15u; }

// Memory layout: [OUT_BUF (768KB)] [SCRATCH (96KB)] [IN_BUF (3.25MB)]
// Putting IN_BUF last means pages past the actual read chunk are NEVER touched!
__attribute__((export_name("alloc_io")))
uint32_t alloc_io(uint32_t in_size, uint32_t out_cap) {
  uint32_t base = align16((uint32_t)(uintptr_t)&__heap_base);
  g_out_ptr = base;
  g_out_cap = align16(out_cap + 128u);
  g_scratch_base = g_out_ptr + g_out_cap;
  g_in_ptr = g_scratch_base + 96u * 1024u;
  g_in_cap = align16(in_size + 64u);
  ensure_mem(g_in_ptr + g_in_cap);
  return g_in_ptr;
}

__attribute__((export_name("get_out_ptr"))) uint32_t get_out_ptr(void) { return g_out_start; }
__attribute__((export_name("get_out_len"))) uint32_t get_out_len(void) { return g_out_len; }
__attribute__((export_name("get_consumed"))) uint32_t get_consumed(void) { return g_consumed; }

static uint8_t *g_out_buf;
static uint32_t g_out_pos;
static int g_out_overflow;

static inline uint8_t *fmt_str(uint8_t *dst, const char *s) {
  while (*s) *dst++ = (uint8_t)(*s++);
  return dst;
}

static inline uint8_t *fmt_u32(uint8_t *dst, uint32_t v) {
  if (v < 10u) { *dst++ = (uint8_t)('0' + v); return dst; }
  uint8_t tmp[12]; int n = 0;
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
  int32_t *V = (int32_t *)(uintptr_t)align16(scratch_cursor);
  uint32_t trace_start = align16(scratch_cursor + (uint32_t)(2 * maxEdit + 3) * 4u);
  int32_t *trace = (int32_t *)(uintptr_t)trace_start;
  int32_t offset = maxEdit + 1;
  const int32_t UNDEF = -3;

  V[offset - 1] = UNDEF; V[offset] = c0 - 1; V[offset + 1] = UNDEF;
  trace[0] = (c0 << 1);

  int32_t fin_d = -1, fin_k = 0;
  // Scratch budget check: myers_gap is only called for gaps <= 160 lines, maxEdit <= 320,
  // trace <= 321*322/2 * 4 = 206KB -> if fin_d > 140, we'd exceed 96KB scratch!
  // Guard: if maxEdit > 120, check scratch limit (or cap d at 120 and return 0 to fallback).
  const uint32_t scratch_end = g_in_ptr;

  for (int32_t d = 1; d <= maxEdit; d++) {
    uint32_t base = ((uint32_t)d * (uint32_t)(d + 1)) >> 1;
    uint32_t need = trace_start + (base + (uint32_t)d + 2u) * 4u;
    if (need + (uint32_t)(2 * d + 4) * sizeof(EditRun) > scratch_end) return 0;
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
    uint32_t rev_off = align16(trace_start + (((uint32_t)(fin_d + 1) * (uint32_t)(fin_d + 2)) >> 1) * 4u);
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

// Fast single-line end finder: returns position right after `\n`, or `end` (setting *bare=1), or -1 on bad escape.
static inline int32_t find_one_line_end(const uint8_t *buf, uint32_t pos, uint32_t end, uint32_t *bare) {
  const v128_t v_bs = wasm_i8x16_splat('\\');
  *bare = 0;
  while (pos + 16 <= end) {
    int32_t mask = wasm_i8x16_bitmask(wasm_i8x16_eq(wasm_v128_load(buf + pos), v_bs));
    if (mask == 0) { pos += 16; continue; }
    pos += (uint32_t)__builtin_ctz((uint32_t)mask);
    if (pos + 1 >= end) return -1;
    uint8_t c = buf[pos + 1];
    if (c == 'n') return (int32_t)(pos + 2);
    if (c == 'u' || c == '/') return -1;
    pos += 2;
  }
  while (pos < end) {
    if (buf[pos] == '\\') {
      if (pos + 1 >= end) return -1;
      uint8_t c = buf[pos + 1];
      if (c == 'n') return (int32_t)(pos + 2);
      if (c == 'u' || c == '/') return -1;
      pos += 2;
    } else pos++;
  }
  *bare = BARE_FLAG;
  return (int32_t)end;
}

static int32_t scan_k_json_lines(const uint8_t *buf, uint32_t pos, uint32_t end,
                                 LineSpan *lines, uint32_t *hashes,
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
      if (hashes) hashes[count] = hash32(buf + line_start, l);
      count++; line_start = pos;
    } else if (c == 'u' || c == '/') return -1;
    else pos += 2;
  }
  if (pos == end && end > line_start && count < max_n) {
    uint32_t l = end - line_start;
    lines[count].off = line_start; lines[count].len = l | BARE_FLAG;
    if (hashes) hashes[count] = hash32(buf + line_start, l);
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

// Check 64-byte block for bad escapes (\\, \u, \/) — cold path only!
static int check_escapes_64(const uint8_t *p) {
  for (uint32_t i = 0; i < 64; i++) {
    if (p[i] == '\\') {
      uint8_t c = p[i + 1];
      if (c == '\\' || c == 'u' || c == '/') return 0;
    }
  }
  return 1;
}

// SIMD backwards rewind to start of current line (right after `\n`)
static inline uint32_t rewind_to_line_start(const uint8_t *buf, uint32_t str_start, uint32_t pos) {
  const v128_t v_bs = wasm_i8x16_splat('\\');
  const v128_t v_n  = wasm_i8x16_splat('n');
  while (pos >= str_start + 17u) {
    uint32_t base = pos - 17u;
    v128_t a = wasm_v128_load(buf + base);
    v128_t s = wasm_v128_load(buf + base + 1);
    uint32_t m = (uint32_t)wasm_i8x16_bitmask(wasm_v128_and(wasm_i8x16_eq(a, v_bs), wasm_i8x16_eq(s, v_n)));
    if (m == 0) { pos -= 16u; continue; }
    // Highest set bit in m (16-bit)
    while (m) {
      uint32_t bit = 31u - (uint32_t)__builtin_clz(m);
      uint32_t q = base + bit;
      uint32_t bs = 0, r = q;
      while (r > str_start && buf[r - 1] == '\\') { bs++; r--; }
      if ((bs & 1u) == 0) return q + 2u;
      m &= ~(1u << bit);
    }
    pos -= 16u;
  }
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
  uint32_t len, cap, total_bytes, hunks_count, total_del, total_ins;
  int overflow;
} HunkBuf;

static inline void hb_push(HunkBuf *hb, uint8_t op, LineSpan sp) {
  if (__builtin_expect(hb->len < hb->cap, 1)) {
    hb->ops[hb->len] = op;
    hb->spans[hb->len] = sp;
    hb->len++;
    hb->total_bytes += (sp.len & LEN_MASK) + 6u;
  } else hb->overflow = 1;
}

__attribute__((noinline))
static void hb_flush(HunkBuf *hb) {
  if (!hb->active) return;
  hb->hunks_count++;
  if (__builtin_expect(g_out_pos + hb->total_bytes + 64u > g_out_cap, 0)) {
    g_out_overflow = 1;
    hb->active = 0; hb->len = 0; hb->total_bytes = 0;
    return;
  }
  uint8_t *dst = g_out_buf + g_out_pos;
  *dst++ = '@'; *dst++ = ' ';
  dst = fmt_u32(dst, (uint32_t)(hb->hunk_old_start + 1)); *dst++ = ' ';
  dst = fmt_u32(dst, (uint32_t)(hb->hunk_old_end - hb->hunk_old_start)); *dst++ = ' ';
  dst = fmt_u32(dst, (uint32_t)(hb->hunk_new_start + 1)); *dst++ = ' ';
  dst = fmt_u32(dst, (uint32_t)(hb->hunk_new_end - hb->hunk_new_start));
  *dst++ = '\\'; *dst++ = 'n';

  const uint8_t *buf = hb->buf;
  const uint8_t *ops = hb->ops;
  const LineSpan *spans = hb->spans;
  uint32_t n = hb->len;
  for (uint32_t i = 0; i < n; i++) {
    uint32_t l = spans[i].len;
    uint32_t bl = l & LEN_MASK;
    *dst++ = ops[i];
    dst = wild_copy(dst, buf + spans[i].off, bl);
    if (__builtin_expect((l & BARE_FLAG) != 0, 0)) {
      dst[0] = '\\'; dst[1] = 'n'; dst[2] = '%'; dst[3] = '\\'; dst[4] = 'n';
      dst += 5;
    }
  }
  g_out_pos = (uint32_t)(dst - g_out_buf);
  hb->active = 0; hb->len = 0; hb->total_bytes = 0;
}

// Fast-path anchor check for 1-line edits: checks if 4 consecutive lines at (qA, qB) match
// identically, at least 3 have len >= 16, and the first line differs from forbidden lines.
static inline int check_fast_anchor(const uint8_t *buf,
                                    uint32_t qA, uint32_t oldEnd,
                                    uint32_t qB, uint32_t newEnd,
                                    uint32_t forbidA_off, uint32_t forbidA_len,
                                    uint32_t forbidB_off, uint32_t forbidB_len) {
  // Quick 16B mismatch rejection (rejects 99%+ of non-matches in 1 SIMD op!)
  if (qA + 16 <= oldEnd && qB + 16 <= newEnd) {
    if (!wasm_i8x16_all_true(wasm_i8x16_eq(wasm_v128_load(buf + qA), wasm_v128_load(buf + qB)))) return 0;
  }
  uint32_t pA = qA, pB = qB;
  int long_cnt = 0;
  for (int t = 0; t < 4; t++) {
    if (pA >= oldEnd || pB >= newEnd) return 0;
    uint32_t bA = 0, bB = 0;
    int32_t eA = find_one_line_end(buf, pA, oldEnd, &bA);
    if (eA < 0) return 0;
    uint32_t lA = (uint32_t)eA - pA;
    if (pB + lA > newEnd) return 0;
    if (bA) {
      if (pB + lA != newEnd) return 0;
      if (!eq_bytes(buf + pA, buf + pB, lA)) return 0;
      bB = BARE_FLAG;
    } else {
      if (!eq_bytes(buf + pA, buf + pB, lA)) return 0;
    }
    if (t == 0) {
      uint32_t l0 = lA | bA;
      if (forbidA_len && l0 == forbidA_len && eq_bytes(buf + pA, buf + forbidA_off, lA)) return 0;
      if (forbidB_len && l0 == forbidB_len && eq_bytes(buf + pA, buf + forbidB_off, lA)) return 0;
    }
    if (lA >= 16) long_cnt++;
    pA = (uint32_t)eA;
    pB += lA;
  }
  return long_cnt >= 3;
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

  uint32_t cur = align16(scratch_start);
  const uint32_t WIN_MAX = 160u;
  LineSpan *winA = (LineSpan *)(uintptr_t)cur; cur = align16(cur + WIN_MAX * sizeof(LineSpan));
  LineSpan *winB = (LineSpan *)(uintptr_t)cur; cur = align16(cur + WIN_MAX * sizeof(LineSpan));
  uint32_t *hA = (uint32_t *)(uintptr_t)cur; cur = align16(cur + WIN_MAX * 4u);
  uint32_t *hB = (uint32_t *)(uintptr_t)cur; cur = align16(cur + WIN_MAX * 4u);
  uint32_t *idA = (uint32_t *)(uintptr_t)cur; cur = align16(cur + WIN_MAX * 4u);
  uint32_t *idB = (uint32_t *)(uintptr_t)cur; cur = align16(cur + WIN_MAX * 4u);
  EditRun *runs = (EditRun *)(uintptr_t)cur; cur = align16(cur + (WIN_MAX * 2u + 8u) * sizeof(EditRun));

  // Small hash table for O(W) sync search and ID assignment
  int16_t *ht_head = (int16_t *)(uintptr_t)cur; cur = align16(cur + 256u * 2u);
  int16_t *ht_next = (int16_t *)(uintptr_t)cur; cur = align16(cur + WIN_MAX * 2u);

  const uint32_t HB_CAP = 2048u;
  HunkBuf hb = { buf, 0, 0, 0, 0, 0, (uint8_t *)(uintptr_t)cur, NULL, 0, HB_CAP, 0, 0, 0, 0, 0 };
  cur = align16(cur + HB_CAP);
  hb.spans = (LineSpan *)(uintptr_t)cur; cur = align16(cur + HB_CAP * sizeof(LineSpan));
  uint32_t myers_scratch = cur;

  uint32_t origOldEnd = oldEnd;
  // SIMD common suffix strip!
  int32_t suffix_lines = 0;
  {
    uint32_t sA = oldEnd, sB = newEnd;
    while (sA >= oldStart + 16u && sB >= newStart + 16u) {
      if (wasm_i8x16_all_true(wasm_i8x16_eq(wasm_v128_load(buf + sA - 16), wasm_v128_load(buf + sB - 16)))) {
        sA -= 16u; sB -= 16u;
      } else break;
    }
    while (sA > oldStart && sB > newStart && buf[sA - 1] == buf[sB - 1]) { sA--; sB--; }
    if (sA < oldEnd) {
      if (sA > oldStart || sB > newStart) {
        uint32_t lsA = rewind_to_line_start(buf, oldStart, sA);
        uint32_t lsB = rewind_to_line_start(buf, newStart, sB);
        if (lsA != sA || lsB != sB) {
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
  const v128_t v_r  = wasm_i8x16_splat('r');

  while (pA < oldEnd || pB < newEnd) {
    // 1. ULTRA-FAST 64-BYTE SIMD LOCKSTEP + `\n` COUNTING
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
        v128_t bs0 = wasm_i8x16_eq(a0, v_bs), bs1 = wasm_i8x16_eq(a1, v_bs);
        v128_t bs2 = wasm_i8x16_eq(a2, v_bs), bs3 = wasm_i8x16_eq(a3, v_bs);
        if (wasm_v128_any_true(wasm_v128_or(wasm_v128_or(bs0, bs1), wasm_v128_or(bs2, bs3)))) {
          v128_t s0 = wasm_v128_load(buf + pA + 1);
          v128_t s1 = wasm_v128_load(buf + pA + 17);
          v128_t s2 = wasm_v128_load(buf + pA + 33);
          v128_t s3 = wasm_v128_load(buf + pA + 49);
          v128_t n0 = wasm_i8x16_eq(s0, v_n), n1 = wasm_i8x16_eq(s1, v_n);
          v128_t n2 = wasm_i8x16_eq(s2, v_n), n3 = wasm_i8x16_eq(s3, v_n);
          v128_t bad = wasm_v128_or(
            wasm_v128_or(wasm_v128_andnot(bs0, wasm_v128_or(n0, wasm_i8x16_eq(s0, v_r))),
                         wasm_v128_andnot(bs1, wasm_v128_or(n1, wasm_i8x16_eq(s1, v_r)))),
            wasm_v128_or(wasm_v128_andnot(bs2, wasm_v128_or(n2, wasm_i8x16_eq(s2, v_r))),
                         wasm_v128_andnot(bs3, wasm_v128_or(n3, wasm_i8x16_eq(s3, v_r))))
          );
          if (__builtin_expect(wasm_v128_any_true(bad), 0)) {
            if (!check_escapes_64(buf + pA)) return 0;
          }
          uint32_t m0 = (uint32_t)wasm_i8x16_bitmask(wasm_v128_and(bs0, n0));
          uint32_t m1 = (uint32_t)wasm_i8x16_bitmask(wasm_v128_and(bs1, n1));
          uint32_t m2 = (uint32_t)wasm_i8x16_bitmask(wasm_v128_and(bs2, n2));
          uint32_t m3 = (uint32_t)wasm_i8x16_bitmask(wasm_v128_and(bs3, n3));
          nl_acc += __builtin_popcount(m0 | (m1 << 16)) + __builtin_popcount(m2 | (m3 << 16));
        }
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
          uint32_t sp = syncA; LineSpan tmpL[3];
          int32_t sc = scan_k_json_lines(buf, syncA, oldEnd, tmpL, NULL, (uint32_t)need, &sp);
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
        int32_t sub = count_nl_scalar(buf, pA, counted_to - (buf[counted_to - 1] == '\\' ? 1u : 0u));
        if (sub < 0) return 0;
        if (buf[counted_to - 1] == '\\' && buf[counted_to] == 'n') sub++;
        nl -= sub;
      }
      if (hb.active) {
        if (kept_since_change + nl > 6) {
          int32_t emitted = 0;
          for (uint32_t q = 0; q < trailing_cnt && emitted < 3; q++) {
            hb_push(&hb, '=', trailing_buf[q]); hb.hunk_old_end++; hb.hunk_new_end++; emitted++;
          }
          int32_t need = 3 - emitted;
          if (need > 0) {
            uint32_t sp = syncA; LineSpan tmpL[3];
            int32_t sc = scan_k_json_lines(buf, syncA, pA, tmpL, NULL, (uint32_t)need, &sp);
            if (sc < 0) return 0;
            for (int32_t t = 0; t < sc; t++) { hb_push(&hb, '=', tmpL[t]); hb.hunk_old_end++; hb.hunk_new_end++; }
          }
          hb_flush(&hb);
          trailing_cnt = 0;
        } else {
          uint32_t sp = syncA; LineSpan tmpL[6];
          int32_t sc = scan_k_json_lines(buf, syncA, pA, tmpL, NULL, (uint32_t)nl, &sp);
          if (sc < 0) return 0;
          for (int32_t t = 0; t < sc; t++) trailing_buf[trailing_cnt++] = tmpL[t];
        }
      }
      kept_since_change += nl;
      lineA += nl; lineB += nl;
    }

    // 2. ULTRA-FAST DIRECT 1-LINE EDIT PATH (DELETE / INSERT / REPLACE) — ZERO HASH, ZERO MYERS!
    int32_t wA = 0, wB = 0;
    uint32_t nextA = pA, nextB = pB;
    if (pA < oldEnd && pB < newEnd) {
      uint32_t bA0 = 0, bB0 = 0;
      int32_t eA0 = find_one_line_end(buf, pA, oldEnd, &bA0);
      int32_t eB0 = find_one_line_end(buf, pB, newEnd, &bB0);
      if (eA0 < 0 || eB0 < 0) return 0;
      LineSpan spA0 = { pA, ((uint32_t)eA0 - pA) | bA0 };
      LineSpan spB0 = { pB, ((uint32_t)eB0 - pB) | bB0 };

      int fast_kind = 0; // 1 = del 1, 2 = ins 1, 3 = rep 1-for-1
      if (check_fast_anchor(buf, (uint32_t)eA0, oldEnd, pB, newEnd, spA0.off, spA0.len, 0, 0)) {
        fast_kind = 1;
      } else if (check_fast_anchor(buf, pA, oldEnd, (uint32_t)eB0, newEnd, 0, 0, spB0.off, spB0.len)) {
        fast_kind = 2;
      } else if (check_fast_anchor(buf, (uint32_t)eA0, oldEnd, (uint32_t)eB0, newEnd, spA0.off, spA0.len, spB0.off, spB0.len)) {
        fast_kind = 3;
      }

      if (fast_kind != 0) {
        if (!hb.active) {
          int32_t lead = lineA < 3 ? lineA : 3;
          hb.active = 1;
          hb.hunk_old_start = lineA - lead; hb.hunk_new_start = lineB - lead;
          hb.hunk_old_end = hb.hunk_old_start; hb.hunk_new_end = hb.hunk_new_start;
          hb.len = 0; hb.total_bytes = 0;
          if (lead > 0) {
            LineSpan prev3[3];
            uint32_t got = get_prev_3_lines(buf, oldStart, pA, prev3);
            for (int32_t t = 0; t < lead; t++) {
              hb_push(&hb, '=', prev3[got - (uint32_t)lead + (uint32_t)t]);
              hb.hunk_old_end++; hb.hunk_new_end++;
            }
          }
        } else {
          for (uint32_t t = 0; t < trailing_cnt; t++) {
            hb_push(&hb, '=', trailing_buf[t]); hb.hunk_old_end++; hb.hunk_new_end++;
          }
          trailing_cnt = 0;
        }
        if (fast_kind == 1) {
          hb_push(&hb, '-', spA0); hb.hunk_old_end++; hb.total_del++;
          pA = (uint32_t)eA0; lineA++;
        } else if (fast_kind == 2) {
          hb_push(&hb, '+', spB0); hb.hunk_new_end++; hb.total_ins++;
          pB = (uint32_t)eB0; lineB++;
        } else {
          hb_push(&hb, '-', spA0); hb.hunk_old_end++; hb.total_del++;
          hb_push(&hb, '+', spB0); hb.hunk_new_end++; hb.total_ins++;
          pA = (uint32_t)eA0; pB = (uint32_t)eB0; lineA++; lineB++;
        }
        kept_since_change = 0; trailing_cnt = 0;
        if (hb.overflow) return 0;
        continue;
      }

      // Reuse already-scanned line 0!
      winA[0] = spA0; hA[0] = hash32(buf + spA0.off, spA0.len & LEN_MASK); wA = 1; nextA = (uint32_t)eA0;
      winB[0] = spB0; hB[0] = hash32(buf + spB0.off, spB0.len & LEN_MASK); wB = 1; nextB = (uint32_t)eB0;
    }

    // 3. Progressive window scan: 10 -> 44 -> 160 lines with O(W) hash table sync!
    int32_t sync_ia = -1, sync_ib = -1, reached_eof = 0;
    static const uint32_t STAGES[3] = { 10u, 44u, 160u };
    static const int32_t MAX_DS[3]  = { 6,   36,  150  };
    int32_t prev_wB = 0;
    for (int i = 0; i < 256; i++) ht_head[i] = -1;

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

      // Insert newly scanned winB lines into ht_head/ht_next
      int32_t limB = wB - 4;
      for (int32_t ib = prev_wB; ib <= limB; ib++) {
        uint32_t slot = hB[ib] & 255u;
        ht_next[ib] = ht_head[slot];
        ht_head[slot] = (int16_t)ib;
      }
      if (limB + 1 > prev_wB) prev_wB = limB + 1;

      int32_t limA = wA - 4;
      int32_t max_d = MAX_DS[st];
      if (max_d > limA + limB) max_d = limA + limB;

      int32_t best_d = max_d + 1;
      int32_t best_ia = -1, best_ib = -1;

      for (int32_t ia = 0; ia <= limA && ia < best_d; ia++) {
        uint32_t ha0 = hA[ia], la0 = winA[ia].len;
        for (int16_t ib = ht_head[ha0 & 255u]; ib >= 0; ib = ht_next[ib]) {
          int32_t d = ia + ib;
          if (d >= best_d || d == 0) continue;
          if (hB[ib] != ha0 || winB[ib].len != la0) continue;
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

          int uniq = 1;
          for (int32_t u = 0; u < ia; u++) {
            if (hA[u] == ha0 && winA[u].len == la0 && eq_bytes(buf + winA[u].off, buf + winA[ia].off, la0 & LEN_MASK)) { uniq = 0; break; }
          }
          if (!uniq) continue;
          for (int32_t v = 0; v < ib; v++) {
            if (hB[v] == ha0 && winB[v].len == la0 && eq_bytes(buf + winB[v].off, buf + winA[ia].off, la0 & LEN_MASK)) { uniq = 0; break; }
          }
          if (!uniq) continue;

          if (d < best_d || (d == best_d && ia < best_ia)) {
            best_d = d; best_ia = ia; best_ib = ib;
          }
        }
      }
      if (best_ia >= 0) { sync_ia = best_ia; sync_ib = best_ib; goto found_sync; }
    }
    return 0;

  found_sync:
    {
      // O(W) ID assignment using ht_head/ht_next on winA!
      for (int i = 0; i < 256; i++) ht_head[i] = -1;
      uint32_t next_id = 1;
      for (int32_t i = 0; i < sync_ia; i++) {
        uint32_t hi = hA[i], li = winA[i].len;
        uint32_t slot = hi & 255u;
        uint32_t found = 0;
        for (int16_t k = ht_head[slot]; k >= 0; k = ht_next[k]) {
          if (hA[k] == hi && winA[k].len == li && eq_bytes(buf + winA[k].off, buf + winA[i].off, li & LEN_MASK)) {
            found = idA[k]; break;
          }
        }
        if (found) {
          idA[i] = found;
        } else {
          idA[i] = next_id++;
          ht_next[i] = ht_head[slot];
          ht_head[slot] = (int16_t)i;
        }
      }
      for (int32_t j = 0; j < sync_ib; j++) {
        uint32_t hj = hB[j], lj = winB[j].len;
        uint32_t found = 0;
        for (int16_t k = ht_head[hj & 255u]; k >= 0; k = ht_next[k]) {
          if (hA[k] == hj && winA[k].len == lj && eq_bytes(buf + winA[k].off, buf + winB[j].off, lj & LEN_MASK)) {
            found = idA[k]; break;
          }
        }
        idB[j] = found ? found : 0x80000000u;
      }

      MyersCtx ctx = { runs, 0 };
      if (reached_eof) {
        int32_t suf = 0;
        while (suf < sync_ia && suf < sync_ib && idA[sync_ia - 1 - suf] == idB[sync_ib - 1 - suf]) suf++;
        if (!myers_gap(&ctx, idA, sync_ia - suf, idB, sync_ib - suf, myers_scratch)) return 0;
        if (suf > 0) emit_run(&ctx, OP_KEEP, suf);
      } else {
        if (!myers_gap(&ctx, idA, sync_ia, idB, sync_ib, myers_scratch)) return 0;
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
          hb.len = 0; hb.total_bytes = 0;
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
      uint32_t sp = oldEnd; LineSpan tmpL[3];
      int32_t sc = scan_k_json_lines(buf, oldEnd, origOldEnd, tmpL, NULL, (uint32_t)need, &sp);
      if (sc < 0) return 0;
      for (int32_t t = 0; t < sc && t < need; t++) {
        hb_push(&hb, '=', tmpL[t]); hb.hunk_old_end++; hb.hunk_new_end++;
      }
    }
    hb_flush(&hb);
  }
  lineA += suffix_lines;
  lineB += suffix_lines;
  if (g_out_pos + 4u > g_out_cap || g_out_overflow || hb.overflow) return 0;
  g_out_buf[g_out_pos++] = '"';
  if (is_last) g_out_buf[g_out_pos++] = ']';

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
  copy_bytes_fast(g_out_buf + start_off, hdr, hlen);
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
