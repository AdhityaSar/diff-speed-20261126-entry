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

static inline void copy_bytes(uint8_t *dst, const uint8_t *src, uint32_t n) {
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

typedef struct {
  uint32_t off;
  uint32_t len; // bit 31 = bare
} LineSpan;

#define BARE_FLAG 0x80000000u
#define LEN_MASK  0x7fffffffu

typedef struct {
  int32_t o;
  int32_t p;
  int32_t dels;
  int32_t ins;
} ChangeRun;

typedef struct {
  uint8_t kind;
  int32_t count;
} EditRun;

enum { OP_KEEP = 0, OP_DELETE = 1, OP_INSERT = 2 };

static uint32_t g_in_ptr = 0;
static uint32_t g_in_cap = 0;
static uint32_t g_out_ptr = 0;
static uint32_t g_out_cap = 0;
static uint32_t g_out_start = 0;
static uint32_t g_out_len = 0;
static uint32_t g_scratch_base = 0;
static uint32_t g_consumed = 0;

static inline uint32_t align8(uint32_t x) { return (x + 7u) & ~7u; }

__attribute__((export_name("alloc_io")))
uint32_t alloc_io(uint32_t in_size, uint32_t out_cap) {
  uint32_t base = align8((uint32_t)(uintptr_t)&__heap_base);
  g_in_ptr = base;
  g_in_cap = align8(in_size + 64u);
  g_out_ptr = g_in_ptr + g_in_cap;
  g_out_cap = align8(out_cap + 128u);
  g_scratch_base = g_out_ptr + g_out_cap;
  ensure_mem(g_scratch_base + 512u * 1024u);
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
  if (g_out_pos + n <= g_out_cap) {
    copy_bytes(g_out_buf + g_out_pos, p, n);
    g_out_pos += n;
  } else {
    g_out_overflow = 1;
  }
}

static inline void out_str(const char *s) {
  while (*s) out_byte((uint8_t)(*s++));
}

static inline void out_u32(uint32_t v) {
  uint8_t tmp[12];
  int n = 0;
  if (v == 0) { out_byte('0'); return; }
  while (v > 0) { tmp[n++] = (uint8_t)('0' + (v % 10u)); v /= 10u; }
  while (n > 0) out_byte(tmp[--n]);
}

// ---------------- Myers on small/medium gap ----------------

typedef struct {
  EditRun *runs;
  uint32_t runs_len;
} MyersCtx;

static inline void emit_run(MyersCtx *ctx, uint8_t kind, int32_t count) {
  if (count <= 0) return;
  if (ctx->runs_len > 0 && ctx->runs[ctx->runs_len - 1].kind == kind) {
    ctx->runs[ctx->runs_len - 1].count += count;
  } else {
    ctx->runs[ctx->runs_len].kind = kind;
    ctx->runs[ctx->runs_len].count = count;
    ctx->runs_len++;
  }
}

__attribute__((noinline))
static int myers_gap(MyersCtx *ctx, const uint32_t *a, int32_t oldLen,
                     const uint32_t *b, int32_t newLen,
                     uint32_t scratch_cursor) {
  if (oldLen == 0) { emit_run(ctx, OP_INSERT, newLen); return 1; }
  if (newLen == 0) { emit_run(ctx, OP_DELETE, oldLen); return 1; }

  int32_t c0 = 0;
  while (c0 < oldLen && c0 < newLen && a[c0] == b[c0]) c0++;
  if (c0 >= oldLen && c0 >= newLen) { emit_run(ctx, OP_KEEP, c0); return 1; }

  int32_t maxEdit = oldLen + newLen;
  uint32_t v_need = (uint32_t)(2 * maxEdit + 3);
  int32_t *V = (int32_t *)(uintptr_t)align8(scratch_cursor);
  uint32_t trace_start = align8(scratch_cursor + v_need * sizeof(int32_t));
  int32_t *trace = (int32_t *)(uintptr_t)trace_start;

  int32_t offset = maxEdit + 1;
  const int32_t UNDEF = -3;

  ensure_mem(trace_start + 4096u);
  V[offset - 1] = UNDEF;
  V[offset] = c0 - 1;
  V[offset + 1] = UNDEF;
  trace[0] = (c0 << 1);

  int32_t fin_d = -1, fin_k = 0;
  uint32_t cur_mem_end = mem_pages_bytes();

  for (int32_t d = 1; d <= maxEdit; d++) {
    uint32_t base = ((uint32_t)d * (uint32_t)(d + 1)) >> 1;
    uint32_t need_bytes = trace_start + (base + (uint32_t)d + 2u) * sizeof(int32_t);
    if (need_bytes > cur_mem_end) {
      ensure_mem(need_bytes + 65536u);
      cur_mem_end = mem_pages_bytes();
    }
    V[offset - d - 1] = UNDEF;
    V[offset + d + 1] = UNDEF;

    for (int32_t k = -d; k <= d; k += 2) {
      int32_t remOld = V[offset + k - 1];
      int32_t addOld = V[offset + k + 1];
      if (remOld != UNDEF) V[offset + k - 1] = UNDEF;

      int canRemove = (remOld != UNDEF) && (remOld + 1 < oldLen);
      int canAdd = (addOld != UNDEF) && (addOld - k < newLen);
      if (!canRemove && !canAdd) { V[offset + k] = UNDEF; continue; }

      int32_t byDel = canRemove ? (remOld + 1) : -2;
      int32_t byIns = canAdd ? addOld : -2;

      int32_t oldPos;
      uint32_t isDel;
      if (byDel >= byIns) { oldPos = byDel; isDel = 1; }
      else { oldPos = byIns; isDel = 0; }
      int32_t newPos = oldPos - k;
      int32_t common = 0;
      while (newPos + 1 < newLen && oldPos + 1 < oldLen && a[oldPos + 1] == b[newPos + 1]) {
        newPos++; oldPos++; common++;
      }

      uint32_t slot = base + (uint32_t)((k + d) >> 1);
      trace[slot] = (common << 1) | (int32_t)isDel;
      V[offset + k] = oldPos;

      if (oldPos + 1 >= oldLen && newPos + 1 >= newLen) {
        fin_d = d; fin_k = k;
        goto backtrack;
      }
    }
  }
  return 0;

backtrack:
  {
    uint32_t rev_off = align8(trace_start + (((uint32_t)(fin_d + 1) * (uint32_t)(fin_d + 2)) >> 1) * sizeof(int32_t));
    uint32_t max_rev = (uint32_t)(2 * fin_d + 2);
    ensure_mem(rev_off + max_rev * sizeof(EditRun));
    EditRun *rev = (EditRun *)(uintptr_t)rev_off;
    uint32_t rlen = 0;

    int32_t d = fin_d, k = fin_k;
    while (d > 0) {
      uint32_t base = ((uint32_t)d * (uint32_t)(d + 1)) >> 1;
      uint32_t slot = base + (uint32_t)((k + d) >> 1);
      int32_t val = trace[slot];
      int32_t common = val >> 1;
      int32_t isDel = val & 1;
      if (common > 0) { rev[rlen].kind = OP_KEEP; rev[rlen].count = common; rlen++; }
      rev[rlen].kind = isDel ? OP_DELETE : OP_INSERT;
      rev[rlen].count = 1;
      rlen++;
      k = isDel ? (k - 1) : (k + 1);
      d--;
    }
    int32_t c_zero = trace[0] >> 1;
    if (c_zero > 0) { rev[rlen].kind = OP_KEEP; rev[rlen].count = c_zero; rlen++; }
    for (int32_t i = (int32_t)rlen - 1; i >= 0; i--) emit_run(ctx, rev[i].kind, rev[i].count);
  }
  return 1;
}

// ---------------- FAST 64-BYTE SIMD LOCKSTEP + LOCAL RESYNC (JSON MODE) ----------------

// Fast SIMD scan to find closing '"' of a JSON string starting right after opening '"'.
// Returns offset of closing '"', or -2 if need more bytes, or -1 if malformed.
static int32_t find_json_str_end(const uint8_t *buf, uint32_t len, uint32_t pos) {
  const v128_t v_qt = wasm_i8x16_splat('"');
  while (pos + 64 <= len) {
    v128_t m0 = wasm_i8x16_eq(wasm_v128_load(buf + pos), v_qt);
    v128_t m1 = wasm_i8x16_eq(wasm_v128_load(buf + pos + 16), v_qt);
    v128_t m2 = wasm_i8x16_eq(wasm_v128_load(buf + pos + 32), v_qt);
    v128_t m3 = wasm_i8x16_eq(wasm_v128_load(buf + pos + 48), v_qt);
    v128_t any = wasm_v128_or(wasm_v128_or(m0, m1), wasm_v128_or(m2, m3));
    if (!wasm_v128_any_true(any)) {
      pos += 64;
      continue;
    }
    int32_t k;
    if ((k = wasm_i8x16_bitmask(m0)) != 0) pos += (uint32_t)__builtin_ctz((uint32_t)k);
    else if ((k = wasm_i8x16_bitmask(m1)) != 0) pos += 16u + (uint32_t)__builtin_ctz((uint32_t)k);
    else if ((k = wasm_i8x16_bitmask(m2)) != 0) pos += 32u + (uint32_t)__builtin_ctz((uint32_t)k);
    else { k = wasm_i8x16_bitmask(m3); pos += 48u + (uint32_t)__builtin_ctz((uint32_t)k); }

    // Check if escaped by odd number of backslashes
    uint32_t bs = 0;
    while (pos > bs && buf[pos - 1 - bs] == '\\') bs++;
    if ((bs & 1u) == 0) return (int32_t)pos;
    pos++;
  }
  while (pos < len) {
    if (buf[pos] == '"') {
      uint32_t bs = 0;
      while (pos > bs && buf[pos - 1 - bs] == '\\') bs++;
      if ((bs & 1u) == 0) return (int32_t)pos;
    }
    pos++;
  }
  return -2;
}

// Scan at most `max_n` JSON-escaped lines from [pos, end).
// Returns number of lines scanned, or -1 if `\u` or `\/` encountered.
// Updates `*next_pos`.
static int32_t scan_k_json_lines(const uint8_t *buf, uint32_t pos, uint32_t end,
                                 LineSpan *lines, uint64_t *hashes,
                                 uint32_t max_n, uint32_t *next_pos) {
  uint32_t count = 0;
  uint32_t line_start = pos;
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
      lines[count].off = line_start;
      lines[count].len = l;
      hashes[count] = hash_o1(buf + line_start, l);
      count++;
      line_start = pos;
    } else if (c == 'u' || c == '/') {
      return -1;
    } else {
      pos += 2;
    }
  }
  if (pos == end && end > line_start && count < max_n) {
    uint32_t l = end - line_start;
    lines[count].off = line_start;
    lines[count].len = l | BARE_FLAG;
    hashes[count] = hash_o1(buf + line_start, l);
    count++;
    line_start = end;
  }
  *next_pos = line_start;
  return (int32_t)count;
}

// Count JSON `\n` (0x5c 0x6e) in buf[start..end) and check for `\u` or `\/`.
// Also fast: assumes `buf[start-1]` is NOT an unconsumed `\` (always true because start is a line start!).
// Returns -1 if `\u` or `\/` found, else number of `\n` sequences.
static int32_t count_json_newlines(const uint8_t *buf, uint32_t start, uint32_t end) {
  uint32_t pos = start;
  int32_t nl = 0;
  const v128_t v_bs = wasm_i8x16_splat('\\');
  while (pos + 16 <= end) {
    int32_t mask = wasm_i8x16_bitmask(wasm_i8x16_eq(wasm_v128_load(buf + pos), v_bs));
    if (mask == 0) { pos += 16; continue; }
    while (mask != 0) {
      uint32_t tz = (uint32_t)__builtin_ctz((uint32_t)mask);
      uint32_t p = pos + tz;
      if (p + 1 >= end) { pos = p; goto tail; }
      uint8_t c = buf[p + 1];
      if (c == 'n') nl++;
      else if (c == 'u' || c == '/') return -1;
      else if (c == '\\') {
        // Skip the escaped second backslash if it's in the same 16-byte mask
        if (tz + 1 < 16) mask &= ~(1 << (tz + 1));
        else { pos = p + 2; goto next16; }
      }
      mask &= mask - 1;
    }
    pos += 16;
  next16:;
  }
tail:
  while (pos < end) {
    if (buf[pos] == '\\') {
      if (pos + 1 >= end) return -1;
      uint8_t c = buf[pos + 1];
      if (c == 'n') nl++;
      else if (c == 'u' || c == '/') return -1;
      pos += 2;
    } else {
      pos++;
    }
  }
  return nl;
}

// Find the start of the line containing `pos` (scanning backward to after previous `\n` or `str_start`).
static uint32_t rewind_to_line_start(const uint8_t *buf, uint32_t str_start, uint32_t pos) {
  while (pos > str_start) {
    if (pos >= str_start + 2 && buf[pos - 1] == 'n' && buf[pos - 2] == '\\') {
      // Count preceding backslashes to make sure it's not `\\n`
      uint32_t bs = 0;
      uint32_t q = pos - 2;
      while (q > str_start && buf[q - 1] == '\\') { bs++; q--; }
      if ((bs & 1u) == 0) return pos;
    }
    pos--;
  }
  return str_start;
}

// Collect up to 3 lines immediately BEFORE `line_end_pos` (which is a line start > str_start).
// Stored in chronological order in `out[0..count-1]`.
static uint32_t get_prev_3_lines(const uint8_t *buf, uint32_t str_start, uint32_t pos, LineSpan *out) {
  LineSpan rev[3];
  uint32_t cnt = 0;
  while (cnt < 3 && pos > str_start) {
    // pos is right after `\n` (since pos < end and pos is a line start)
    uint32_t prev_start = rewind_to_line_start(buf, str_start, pos - 2);
    rev[cnt].off = prev_start;
    rev[cnt].len = pos - prev_start;
    cnt++;
    pos = prev_start;
  }
  for (uint32_t i = 0; i < cnt; i++) out[i] = rev[cnt - 1 - i];
  return cnt;
}

// Streaming hunk emitter for lockstep mode!
typedef struct {
  const uint8_t *buf;
  uint32_t oldStartStr;
  uint32_t oldEndStr;
  int active;
  int32_t hunk_old_start;
  int32_t hunk_new_start;
  int32_t hunk_old_end;
  int32_t hunk_new_end;
  // Buffered lines of the current open hunk (up to e.g. 2048 lines; if larger, fallback)
  uint8_t *ops;
  LineSpan *spans;
  uint32_t len;
  uint32_t cap;
  uint32_t hunks_count;
  uint32_t total_del;
  uint32_t total_ins;
  int overflow;
} HunkBuf;

static inline void hb_push(HunkBuf *hb, uint8_t op, LineSpan sp) {
  if (hb->len < hb->cap) {
    hb->ops[hb->len] = op;
    hb->spans[hb->len] = sp;
    hb->len++;
  } else {
    hb->overflow = 1;
  }
}

static void hb_flush(HunkBuf *hb) {
  if (!hb->active) return;
  hb->hunks_count++;
  out_str("@ ");
  out_u32((uint32_t)(hb->hunk_old_start + 1));
  out_byte(' ');
  out_u32((uint32_t)(hb->hunk_old_end - hb->hunk_old_start));
  out_byte(' ');
  out_u32((uint32_t)(hb->hunk_new_start + 1));
  out_byte(' ');
  out_u32((uint32_t)(hb->hunk_new_end - hb->hunk_new_start));
  out_byte('\\'); out_byte('n');

  const uint8_t *buf = hb->buf;
  for (uint32_t i = 0; i < hb->len; i++) {
    uint32_t l = hb->spans[i].len;
    out_byte(hb->ops[i]);
    out_bytes(buf + hb->spans[i].off, l & LEN_MASK);
    if (l & BARE_FLAG) out_str("\\n%\\n");
  }
  hb->active = 0;
  hb->len = 0;
}

// Fast 64-byte SIMD lockstep + local resync diff for one JSON case.
// Returns 1 on success (header + hunks written to g_out_buf, g_out_start/g_out_len set),
// or 0 to fall back to full hash+LIS+Myers.
__attribute__((noinline))
static int diff_lockstep_json(const uint8_t *buf,
                              uint32_t oldStart, uint32_t oldEnd,
                              uint32_t newStart, uint32_t newEnd,
                              int is_first, int is_last,
                              uint32_t scratch_start) {
  // Leave 96 bytes at start of g_out_buf for prefix + header!
  const uint32_t HEADER_RESERVE = 96u;
  g_out_pos = HEADER_RESERVE;
  g_out_overflow = 0;

  uint32_t cur = align8(scratch_start);
  const uint32_t WIN_MAX = 160u;
  LineSpan *winA = (LineSpan *)(uintptr_t)cur; cur = align8(cur + WIN_MAX * sizeof(LineSpan));
  LineSpan *winB = (LineSpan *)(uintptr_t)cur; cur = align8(cur + WIN_MAX * sizeof(LineSpan));
  uint64_t *hA = (uint64_t *)(uintptr_t)cur; cur = align8(cur + WIN_MAX * sizeof(uint64_t));
  uint64_t *hB = (uint64_t *)(uintptr_t)cur; cur = align8(cur + WIN_MAX * sizeof(uint64_t));
  uint32_t *idA = (uint32_t *)(uintptr_t)cur; cur = align8(cur + WIN_MAX * sizeof(uint32_t));
  uint32_t *idB = (uint32_t *)(uintptr_t)cur; cur = align8(cur + WIN_MAX * sizeof(uint32_t));
  EditRun *runs = (EditRun *)(uintptr_t)cur; cur = align8(cur + (WIN_MAX * 2u + 8u) * sizeof(EditRun));

  const uint32_t HB_CAP = 2048u;
  HunkBuf hb;
  hb.buf = buf;
  hb.oldStartStr = oldStart;
  hb.oldEndStr = oldEnd;
  hb.active = 0;
  hb.len = 0;
  hb.cap = HB_CAP;
  hb.ops = (uint8_t *)(uintptr_t)cur; cur = align8(cur + HB_CAP);
  hb.spans = (LineSpan *)(uintptr_t)cur; cur = align8(cur + HB_CAP * sizeof(LineSpan));
  hb.hunks_count = 0;
  hb.total_del = 0;
  hb.total_ins = 0;
  hb.overflow = 0;

  uint32_t myers_scratch = cur;
  ensure_mem(myers_scratch + 256u * 1024u);

  uint32_t pA = oldStart, pB = newStart;
  int32_t lineA = 0, lineB = 0;
  // Number of consecutive kept lines since last change (for hunk merging <= 6 and trailing 3 context)
  int32_t kept_since_change = 1000000;
  LineSpan trailing_buf[6];
  uint32_t trailing_cnt = 0;

  while (pA < oldEnd || pB < newEnd) {
    // 1. 64-byte SIMD lockstep while bytes match
    uint32_t syncA = pA, syncB = pB;
    while (pA + 64 <= oldEnd && pB + 64 <= newEnd) {
      v128_t e0 = wasm_i8x16_eq(wasm_v128_load(buf + pA), wasm_v128_load(buf + pB));
      v128_t e1 = wasm_i8x16_eq(wasm_v128_load(buf + pA + 16), wasm_v128_load(buf + pB + 16));
      v128_t e2 = wasm_i8x16_eq(wasm_v128_load(buf + pA + 32), wasm_v128_load(buf + pB + 32));
      v128_t e3 = wasm_i8x16_eq(wasm_v128_load(buf + pA + 48), wasm_v128_load(buf + pB + 48));
      v128_t all = wasm_v128_and(wasm_v128_and(e0, e1), wasm_v128_and(e2, e3));
      if (wasm_i8x16_all_true(all)) {
        pA += 64; pB += 64;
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

  mismatch:
    if (pA == oldEnd && pB == newEnd) {
      // Matched all the way to the very end!
      int32_t nl = count_json_newlines(buf, syncA, oldEnd);
      if (nl < 0) return 0;
      int32_t has_bare = (oldEnd > syncA && !(oldEnd >= syncA + 2 && buf[oldEnd - 1] == 'n' && buf[oldEnd - 2] == '\\')) ? 1 : 0;
      // Wait: double-check bare line carefully if end of file matched!
      if (has_bare) {
        // Check if oldEnd-2..oldEnd is `\n` with even backslashes before it -> handled above;
        // If `\\n` at end, that's bare too. Let's just check rewind_to_line_start!
        uint32_t ls = rewind_to_line_start(buf, syncA, oldEnd);
        has_bare = (ls < oldEnd) ? 1 : 0;
      }
      int32_t matched_lines = nl + has_bare;
      if (hb.active && matched_lines > 0) {
        // Emit up to 3 trailing context lines (first from trailing_buf, then from syncA)
        int32_t emitted = 0;
        for (uint32_t q = 0; q < trailing_cnt && emitted < 3; q++) {
          hb_push(&hb, '=', trailing_buf[q]);
          hb.hunk_old_end++;
          hb.hunk_new_end++;
          emitted++;
        }
        int32_t need = 3 - emitted;
        if (need > 0) {
          uint32_t scan_pos = syncA;
          LineSpan tmpL[3];
          uint64_t tmpH[3];
          int32_t sc = scan_k_json_lines(buf, syncA, oldEnd, tmpL, tmpH, (uint32_t)need, &scan_pos);
          if (sc < 0) return 0;
          for (int32_t t = 0; t < sc && t < need; t++) {
            hb_push(&hb, '=', tmpL[t]);
            hb.hunk_old_end++;
            hb.hunk_new_end++;
          }
        }
        hb_flush(&hb);
      }
      lineA += matched_lines;
      lineB += matched_lines;
      break;
    }

    // Rewind pA, pB to the start of the differing line
    uint32_t line_pA = rewind_to_line_start(buf, syncA, pA);
    uint32_t back = pA - line_pA;
    pA = line_pA;
    pB -= back;

    if (pA > syncA) {
      int32_t nl = count_json_newlines(buf, syncA, pA);
      if (nl < 0) return 0;
      if (hb.active) {
        if (kept_since_change + nl > 6) {
          // Close the open hunk with up to 3 trailing context lines!
          int32_t emitted = 0;
          for (uint32_t q = 0; q < trailing_cnt && emitted < 3; q++) {
            hb_push(&hb, '=', trailing_buf[q]);
            hb.hunk_old_end++;
            hb.hunk_new_end++;
            emitted++;
          }
          int32_t need = 3 - emitted;
          if (need > 0) {
            uint32_t scan_pos = syncA;
            LineSpan tmpL[3];
            uint64_t tmpH[3];
            int32_t sc = scan_k_json_lines(buf, syncA, pA, tmpL, tmpH, (uint32_t)need, &scan_pos);
            if (sc < 0) return 0;
            for (int32_t t = 0; t < sc; t++) {
              hb_push(&hb, '=', tmpL[t]);
              hb.hunk_old_end++;
              hb.hunk_new_end++;
            }
          }
          hb_flush(&hb);
          trailing_cnt = 0;
        } else {
          // Still within <= 6 kept lines! Save these lines in trailing_buf in case next edit merges!
          uint32_t scan_pos = syncA;
          LineSpan tmpL[6];
          uint64_t tmpH[6];
          int32_t sc = scan_k_json_lines(buf, syncA, pA, tmpL, tmpH, (uint32_t)nl, &scan_pos);
          if (sc < 0) return 0;
          for (int32_t t = 0; t < sc; t++) {
            trailing_buf[trailing_cnt++] = tmpL[t];
          }
        }
      }
      kept_since_change += nl;
      lineA += nl;
      lineB += nl;
    }

    // 2. Progressive window scan: 10 lines -> 44 lines -> 160 lines!
    // 85%+ of edits resync within 10 lines (avoids scanning 160 lines on every 1-line edit!).
    uint32_t nextA = pA, nextB = pB;
    int32_t wA = 0, wB = 0;
    int32_t sync_ia = -1, sync_ib = -1;
    int reached_eof = 0;
    int32_t d_start = 1;

    static const uint32_t STAGES[3] = { 10u, 44u, 160u };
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

      if (nextA == oldEnd && nextB == newEnd) {
        sync_ia = wA;
        sync_ib = wB;
        reached_eof = 1;
        goto found_sync;
      }

      int32_t limA = wA - 4;
      int32_t limB = wB - 4;
      int32_t max_d = (st == 0) ? 6 : (st == 1 ? 38 : 150);
      if (max_d > limA + limB) max_d = limA + limB;

      for (int32_t d = d_start; d <= max_d; d++) {
        int32_t ia_min = d - limB;
        if (ia_min < 0) ia_min = 0;
        int32_t ia_max = d;
        if (ia_max > limA) ia_max = limA;
        for (int32_t ia = ia_min; ia <= ia_max; ia++) {
          int32_t ib = d - ia;
          if (hA[ia] != hB[ib] || winA[ia].len != winB[ib].len) continue;
          if (hA[ia + 1] != hB[ib + 1] || winA[ia + 1].len != winB[ib + 1].len) continue;
          if (hA[ia + 2] != hB[ib + 2] || winA[ia + 2].len != winB[ib + 2].len) continue;
          if (hA[ia + 3] != hB[ib + 3] || winA[ia + 3].len != winB[ib + 3].len) continue;

          int long_cnt = 0;
          int ok = 1;
          for (int t = 0; t < 4; t++) {
            uint32_t l = winA[ia + t].len & LEN_MASK;
            if (l >= 16) long_cnt++;
            if (!eq_bytes(buf + winA[ia + t].off, buf + winB[ib + t].off, l)) { ok = 0; break; }
          }
          if (!ok || long_cnt < 3) continue;

          uint64_t ha0 = hA[ia];
          uint32_t la0 = winA[ia].len;
          int unique_in_win = 1;
          for (int32_t u = 0; u < ia; u++) {
            if (hA[u] == ha0 && winA[u].len == la0 && eq_bytes(buf + winA[u].off, buf + winA[ia].off, la0 & LEN_MASK)) {
              unique_in_win = 0; break;
            }
          }
          if (!unique_in_win) continue;
          for (int32_t v = 0; v < ib; v++) {
            if (hB[v] == ha0 && winB[v].len == la0 && eq_bytes(buf + winB[v].off, buf + winA[ia].off, la0 & LEN_MASK)) {
              unique_in_win = 0; break;
            }
          }
          if (!unique_in_win) continue;

          sync_ia = ia;
          sync_ib = ib;
          goto found_sync;
        }
      }
      d_start = max_d + 1;
    }
    return 0;

  found_sync:
    // Assign tiny IDs to winA[0..sync_ia-1] and winB[0..sync_ib-1]
    {
      uint32_t next_id = 1;
      for (int32_t i = 0; i < sync_ia; i++) {
        uint32_t found = 0;
        for (int32_t k = 0; k < i; k++) {
          if (hA[k] == hA[i] && winA[k].len == winA[i].len &&
              eq_bytes(buf + winA[k].off, buf + winA[i].off, winA[i].len & LEN_MASK)) {
            found = idA[k]; break;
          }
        }
        idA[i] = found ? found : next_id++;
      }
      for (int32_t j = 0; j < sync_ib; j++) {
        uint32_t found = 0;
        for (int32_t k = 0; k < sync_ia; k++) {
          if (hA[k] == hB[j] && winA[k].len == winB[j].len &&
              eq_bytes(buf + winA[k].off, buf + winB[j].off, winB[j].len & LEN_MASK)) {
            found = idA[k]; break;
          }
        }
        idB[j] = found ? found : 0x80000000u;
      }

      MyersCtx ctx;
      ctx.runs = runs;
      ctx.runs_len = 0;
      myers_gap(&ctx, idA, sync_ia, idB, sync_ib, myers_scratch);

      // Process runs into hunks!
      int32_t o = 0, p = 0;
      uint32_t r = 0;
      while (r < ctx.runs_len) {
        if (ctx.runs[r].kind == OP_KEEP) {
          int32_t cnt = ctx.runs[r].count;
          for (int32_t t = 0; t < cnt; t++) {
            if (hb.active) {
              if (kept_since_change < 6) {
                trailing_buf[trailing_cnt++] = winA[o + t];
              } else if (kept_since_change == 6) {
                // Flush with first 3 of trailing_buf
                for (int32_t q = 0; q < 3 && q < (int32_t)trailing_cnt; q++) {
                  hb_push(&hb, '=', trailing_buf[q]);
                  hb.hunk_old_end++; hb.hunk_new_end++;
                }
                hb_flush(&hb);
                trailing_cnt = 0;
              }
            }
            kept_since_change++;
          }
          o += cnt; p += cnt;
          r++;
          continue;
        }

        // Accumulate contiguous DELETE/INSERT change run (deletions before insertions!)
        int32_t del_start = o, ins_start = p;
        int32_t dels = 0, ins = 0;
        while (r < ctx.runs_len && ctx.runs[r].kind != OP_KEEP) {
          if (ctx.runs[r].kind == OP_DELETE) { dels += ctx.runs[r].count; o += ctx.runs[r].count; }
          else { ins += ctx.runs[r].count; p += ctx.runs[r].count; }
          r++;
        }

        int32_t abs_o = lineA + del_start;
        int32_t abs_p = lineB + ins_start;

        if (!hb.active) {
          // Open new hunk with up to 3 leading context lines!
          int32_t lead = abs_o < 3 ? abs_o : 3;
          hb.active = 1;
          hb.hunk_old_start = abs_o - lead;
          hb.hunk_new_start = abs_p - lead;
          hb.hunk_old_end = hb.hunk_old_start;
          hb.hunk_new_end = hb.hunk_new_start;
          hb.len = 0;

          // Collect `lead` lines before abs_o (some may be in winA[0..del_start-1], earlier ones before pA)
          LineSpan lead_lines[3];
          int32_t from_win = del_start < lead ? del_start : lead;
          int32_t from_before = lead - from_win;
          if (from_before > 0) {
            LineSpan prev3[3];
            uint32_t got = get_prev_3_lines(buf, oldStart, pA, prev3);
            for (int32_t t = 0; t < from_before; t++) {
              lead_lines[t] = prev3[got - (uint32_t)from_before + (uint32_t)t];
            }
          }
          for (int32_t t = 0; t < from_win; t++) {
            lead_lines[from_before + t] = winA[del_start - from_win + t];
          }
          for (int32_t t = 0; t < lead; t++) {
            hb_push(&hb, '=', lead_lines[t]);
            hb.hunk_old_end++; hb.hunk_new_end++;
          }
        } else {
          // Merge into open hunk: emit all buffered kept lines between previous change and this one!
          for (uint32_t t = 0; t < trailing_cnt; t++) {
            hb_push(&hb, '=', trailing_buf[t]);
            hb.hunk_old_end++; hb.hunk_new_end++;
          }
          trailing_cnt = 0;
        }

        for (int32_t t = 0; t < dels; t++) { hb_push(&hb, '-', winA[del_start + t]); hb.hunk_old_end++; }
        for (int32_t t = 0; t < ins; t++) { hb_push(&hb, '+', winB[ins_start + t]); hb.hunk_new_end++; }
        hb.total_del += (uint32_t)dels;
        hb.total_ins += (uint32_t)ins;
        kept_since_change = 0;
        trailing_cnt = 0;
        if (hb.overflow) return 0;
      }

      if (reached_eof) {
        if (hb.active) {
          // Emit up to 3 buffered trailing lines
          for (uint32_t t = 0; t < 3 && t < trailing_cnt; t++) {
            hb_push(&hb, '=', trailing_buf[t]);
            hb.hunk_old_end++; hb.hunk_new_end++;
          }
          hb_flush(&hb);
        }
        lineA += sync_ia;
        lineB += sync_ib;
        pA = oldEnd;
        pB = newEnd;
        break;
      }

      // Advance past the mismatch [0..sync_ia) and start lockstep at winA[sync_ia] (which matches winB[sync_ib] for >=4 lines!)
      pA = winA[sync_ia].off;
      pB = winB[sync_ib].off;
      lineA += sync_ia;
      lineB += sync_ib;
    }
  }

  if (hb.active) {
    for (uint32_t t = 0; t < 3 && t < trailing_cnt; t++) {
      hb_push(&hb, '=', trailing_buf[t]);
      hb.hunk_old_end++; hb.hunk_new_end++;
    }
    hb_flush(&hb);
  }

  // Close JSON string and optionally ']'
  out_byte('"');
  if (is_last) out_byte(']');
  if (g_out_overflow || hb.overflow) return 0;

  // Format prefix + header into a temp buffer, then copy right before HEADER_RESERVE!
  uint32_t body_end = g_out_pos;
  uint8_t hdr[96];
  uint32_t hp = 0;
  hdr[hp++] = is_first ? '[' : ',';
  hdr[hp++] = '"';
  const char *s1 = "makefun-diff/1 old="; while (*s1) hdr[hp++] = (uint8_t)*s1++;
  { uint8_t t[12]; int n=0; uint32_t v=(uint32_t)lineA; if(!v) t[n++]='0'; else while(v){t[n++]=(uint8_t)('0'+v%10);v/=10;} while(n) hdr[hp++]=t[--n]; }
  const char *s2 = " new="; while (*s2) hdr[hp++] = (uint8_t)*s2++;
  { uint8_t t[12]; int n=0; uint32_t v=(uint32_t)lineB; if(!v) t[n++]='0'; else while(v){t[n++]=(uint8_t)('0'+v%10);v/=10;} while(n) hdr[hp++]=t[--n]; }
  const char *s3 = " hunks="; while (*s3) hdr[hp++] = (uint8_t)*s3++;
  { uint8_t t[12]; int n=0; uint32_t v=hb.hunks_count; if(!v) t[n++]='0'; else while(v){t[n++]=(uint8_t)('0'+v%10);v/=10;} while(n) hdr[hp++]=t[--n]; }
  const char *s4 = " deleted="; while (*s4) hdr[hp++] = (uint8_t)*s4++;
  { uint8_t t[12]; int n=0; uint32_t v=hb.total_del; if(!v) t[n++]='0'; else while(v){t[n++]=(uint8_t)('0'+v%10);v/=10;} while(n) hdr[hp++]=t[--n]; }
  const char *s5 = " inserted="; while (*s5) hdr[hp++] = (uint8_t)*s5++;
  { uint8_t t[12]; int n=0; uint32_t v=hb.total_ins; if(!v) t[n++]='0'; else while(v){t[n++]=(uint8_t)('0'+v%10);v/=10;} while(n) hdr[hp++]=t[--n]; }
  hdr[hp++] = '\\'; hdr[hp++] = 'n';

  uint32_t start_off = HEADER_RESERVE - hp;
  copy_bytes(g_out_buf + start_off, hdr, hp);
  g_out_start = g_out_ptr + start_off;
  g_out_len = body_end - start_off;
  return 1;
}

// ---------------- FULL EXACT FALLBACK (HASH + LIS + MYERS) ----------------

static int32_t scan_json_lines(const uint8_t *buf, uint32_t pos, uint32_t end,
                               LineSpan *lines, uint64_t *hashes,
                               uint32_t max_lines, uint32_t *out_count) {
  uint32_t next_pos = pos;
  int32_t n = scan_k_json_lines(buf, pos, end, lines, hashes, max_lines, &next_pos);
  if (n < 0 || next_pos != end) return -1;
  *out_count = (uint32_t)n;
  return 1;
}

static uint32_t scan_raw_lines(const uint8_t *buf, uint32_t start, uint32_t len,
                               LineSpan *lines, uint64_t *hashes) {
  uint32_t count = 0, pos = start, end = start + len, line_start = start;
  const v128_t v_nl = wasm_i8x16_splat('\n');
  while (pos + 16 <= end) {
    int32_t mask = wasm_i8x16_bitmask(wasm_i8x16_eq(wasm_v128_load(buf + pos), v_nl));
    if (mask == 0) { pos += 16; continue; }
    while (mask != 0) {
      uint32_t nl_end = pos + (uint32_t)__builtin_ctz((uint32_t)mask) + 1u;
      uint32_t l = nl_end - line_start;
      lines[count].off = line_start; lines[count].len = l;
      hashes[count] = hash_o1(buf + line_start, l);
      count++; line_start = nl_end; mask &= mask - 1;
    }
    pos += 16;
  }
  while (pos < end) {
    if (buf[pos] == '\n') {
      pos++; uint32_t l = pos - line_start;
      lines[count].off = line_start; lines[count].len = l;
      hashes[count] = hash_o1(buf + line_start, l);
      count++; line_start = pos;
    } else pos++;
  }
  if (end > line_start) {
    uint32_t l = end - line_start;
    lines[count].off = line_start; lines[count].len = l | BARE_FLAG;
    hashes[count] = hash_o1(buf + line_start, l);
    count++;
  }
  return count;
}

__attribute__((noinline))
static void diff_full_exact(const uint8_t *buf,
                            const LineSpan *a, const uint64_t *hashA, uint32_t n,
                            const LineSpan *b, const uint64_t *hashB, uint32_t m,
                            int json_mode, uint32_t scratch_start) {
  uint32_t prefix = 0;
  while (prefix < n && prefix < m) {
    if (hashA[prefix] != hashB[prefix] || a[prefix].len != b[prefix].len) break;
    if (!eq_bytes(buf + a[prefix].off, buf + b[prefix].off, a[prefix].len & LEN_MASK)) break;
    prefix++;
  }
  uint32_t suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix) {
    uint32_t ia = n - 1 - suffix, ib = m - 1 - suffix;
    if (hashA[ia] != hashB[ib] || a[ia].len != b[ib].len) break;
    if (!eq_bytes(buf + a[ia].off, buf + b[ib].off, a[ia].len & LEN_MASK)) break;
    suffix++;
  }
  uint32_t n_mid = n - prefix - suffix, m_mid = m - prefix - suffix;
  if (n_mid == 0 && m_mid == 0) {
    out_str("makefun-diff/1 old="); out_u32(n);
    out_str(" new="); out_u32(m);
    out_str(" hunks=0 deleted=0 inserted=0");
    if (json_mode) { out_byte('\\'); out_byte('n'); } else { out_byte('\n'); }
    return;
  }

  uint32_t cur = align8(scratch_start);
  uint32_t ht_size = 1024u;
  while (ht_size < n_mid * 2u) ht_size <<= 1;
  uint32_t ht_mask = ht_size - 1u;

  uint32_t *ht = (uint32_t *)(uintptr_t)cur; cur = align8(cur + ht_size * 4u);
  uint32_t *idA = (uint32_t *)(uintptr_t)cur; cur = align8(cur + (n_mid + 1u) * 4u);
  uint32_t *idB = (uint32_t *)(uintptr_t)cur; cur = align8(cur + (m_mid + 1u) * 4u);
  uint32_t max_ids = n_mid + 2u;
  uint64_t *rep_hash = (uint64_t *)(uintptr_t)cur; cur = align8(cur + max_ids * 8u);
  uint32_t *rep_idx = (uint32_t *)(uintptr_t)cur; cur = align8(cur + max_ids * 4u);
  uint32_t *cntA = (uint32_t *)(uintptr_t)cur; cur = align8(cur + max_ids * 4u);
  uint32_t *cntB = (uint32_t *)(uintptr_t)cur; cur = align8(cur + max_ids * 4u);
  uint32_t *posB = (uint32_t *)(uintptr_t)cur; cur = align8(cur + max_ids * 4u);
  EditRun *runs = (EditRun *)(uintptr_t)cur; cur = align8(cur + (n_mid + m_mid + 16u) * sizeof(EditRun));

  ensure_mem(cur + 512u * 1024u);
  __builtin_memset(ht, 0, ht_size * 4u);

  uint32_t next_id = 1;
  for (uint32_t i = 0; i < n_mid; i++) {
    uint32_t ai = prefix + i;
    uint64_t h = hashA[ai];
    uint32_t len = a[ai].len & LEN_MASK, off = a[ai].off;
    uint32_t slot = (uint32_t)h & ht_mask;
    while (1) {
      uint32_t id = ht[slot];
      if (id == 0) {
        id = next_id++; ht[slot] = id; rep_hash[id] = h; rep_idx[id] = ai; cntA[id] = 1; cntB[id] = 0; idA[i] = id; break;
      }
      if (rep_hash[id] == h && (a[rep_idx[id]].len & LEN_MASK) == len && eq_bytes(buf + a[rep_idx[id]].off, buf + off, len)) {
        idA[i] = id; cntA[id]++; break;
      }
      slot = (slot + 1u) & ht_mask;
    }
  }
  for (uint32_t j = 0; j < m_mid; j++) {
    uint32_t bj = prefix + j;
    uint64_t h = hashB[bj];
    uint32_t len = b[bj].len & LEN_MASK, off = b[bj].off;
    uint32_t slot = (uint32_t)h & ht_mask;
    while (1) {
      uint32_t id = ht[slot];
      if (id == 0) { idB[j] = 0x80000000u; break; }
      if (rep_hash[id] == h && (a[rep_idx[id]].len & LEN_MASK) == len && eq_bytes(buf + a[rep_idx[id]].off, buf + off, len)) {
        idB[j] = id; cntB[id]++; if (cntB[id] == 1) posB[id] = j; break;
      }
      slot = (slot + 1u) & ht_mask;
    }
  }

  MyersCtx ctx = { runs, 0 };
  if (prefix > 0) emit_run(&ctx, OP_KEEP, (int32_t)prefix);

  uint32_t max_u = (n_mid < m_mid ? n_mid : m_mid) + 1u;
  uint32_t *u_i = (uint32_t *)(uintptr_t)cur; cur = align8(cur + max_u * 4u);
  uint32_t *u_j = (uint32_t *)(uintptr_t)cur; cur = align8(cur + max_u * 4u);
  uint32_t *tails = (uint32_t *)(uintptr_t)cur; cur = align8(cur + max_u * 4u);
  uint32_t *tail_idx = (uint32_t *)(uintptr_t)cur; cur = align8(cur + max_u * 4u);
  int32_t *prev = (int32_t *)(uintptr_t)cur; cur = align8(cur + max_u * 4u);
  uint32_t *lis_i = (uint32_t *)(uintptr_t)cur; cur = align8(cur + max_u * 4u);
  uint32_t *lis_j = (uint32_t *)(uintptr_t)cur; cur = align8(cur + max_u * 4u);
  ensure_mem(cur + 512u * 1024u);

  uint32_t u_cnt = 0;
  for (uint32_t i = 0; i < n_mid; i++) {
    uint32_t id = idA[i];
    if (cntA[id] == 1 && cntB[id] == 1) { u_i[u_cnt] = i; u_j[u_cnt] = posB[id]; u_cnt++; }
  }
  uint32_t t_len = 0;
  for (uint32_t idx = 0; idx < u_cnt; idx++) {
    uint32_t jv = u_j[idx], lo = 0, hi = t_len;
    if (t_len > 0 && jv > tails[t_len - 1]) lo = t_len;
    else while (lo < hi) { uint32_t mid = (lo + hi) >> 1; if (tails[mid] < jv) lo = mid + 1; else hi = mid; }
    prev[idx] = (lo > 0) ? (int32_t)tail_idx[lo - 1] : -1;
    tails[lo] = jv; tail_idx[lo] = idx;
    if (lo == t_len) t_len++;
  }
  uint32_t lis_len = t_len;
  if (lis_len > 0) {
    int32_t c = (int32_t)tail_idx[t_len - 1];
    uint32_t w = lis_len;
    while (c >= 0) { w--; lis_i[w] = u_i[c]; lis_j[w] = u_j[c]; c = prev[c]; }
  }

  uint32_t prev_x = 0, prev_y = 0, idx = 0;
  while (idx < lis_len) {
    uint32_t s = idx, i0 = lis_i[idx], j0 = lis_j[idx], li = i0, lj = j0;
    int32_t diag = (int32_t)i0 - (int32_t)j0;
    idx++;
    while (idx < lis_len) {
      uint32_t ni = lis_i[idx], nj = lis_j[idx];
      if ((int32_t)ni - (int32_t)nj != diag) break;
      int ok = 1;
      for (uint32_t k = li + 1; k < ni; k++) if (idA[k] != idB[(uint32_t)((int32_t)k - diag)]) { ok = 0; break; }
      if (!ok) break;
      li = ni; lj = nj; idx++;
    }
    if (idx - s >= 3u) {
      myers_gap(&ctx, idA + prev_x, (int32_t)(i0 - prev_x), idB + prev_y, (int32_t)(j0 - prev_y), cur);
      emit_run(&ctx, OP_KEEP, (int32_t)(li - i0 + 1u));
      prev_x = li + 1u; prev_y = lj + 1u;
    }
  }
  myers_gap(&ctx, idA + prev_x, (int32_t)(n_mid - prev_x), idB + prev_y, (int32_t)(m_mid - prev_y), cur);
  if (suffix > 0) emit_run(&ctx, OP_KEEP, (int32_t)suffix);

  uint32_t ch_base = (uint32_t)(uintptr_t)u_i;
  ChangeRun *changes = (ChangeRun *)(uintptr_t)ch_base;
  uint32_t changes_len = 0;
  int32_t o = 0, p = 0, deleted = 0, inserted = 0;
  for (uint32_t r = 0; r < ctx.runs_len; r++) {
    uint8_t kind = ctx.runs[r].kind; int32_t cnt = ctx.runs[r].count;
    if (kind == OP_KEEP) { o += cnt; p += cnt; continue; }
    if (changes_len == 0 || changes[changes_len - 1].o + changes[changes_len - 1].dels != o || changes[changes_len - 1].p + changes[changes_len - 1].ins != p) {
      changes[changes_len] = (ChangeRun){ o, p, 0, 0 }; changes_len++;
    }
    ChangeRun *c = &changes[changes_len - 1];
    if (kind == OP_DELETE) { c->dels += cnt; o += cnt; deleted += cnt; }
    else { c->ins += cnt; p += cnt; inserted += cnt; }
  }
  uint32_t h_cur = align8(ch_base + (changes_len + 1u) * sizeof(ChangeRun));
  uint32_t *h_start = (uint32_t *)(uintptr_t)h_cur;
  uint32_t *h_end = (uint32_t *)(uintptr_t)align8(h_cur + (changes_len + 1u) * 4u);
  ensure_mem(align8(h_cur + 2u * (changes_len + 1u) * 4u) + 4096u);
  uint32_t hunks_len = 0;
  for (uint32_t i = 0; i < changes_len; i++) {
    if (hunks_len > 0) {
      const ChangeRun *pc = &changes[h_end[hunks_len - 1] - 1];
      if (changes[i].o - (pc->o + pc->dels) <= 6) { h_end[hunks_len - 1] = i + 1; continue; }
    }
    h_start[hunks_len] = i; h_end[hunks_len] = i + 1; hunks_len++;
  }
  out_str("makefun-diff/1 old="); out_u32(n); out_str(" new="); out_u32(m);
  out_str(" hunks="); out_u32(hunks_len); out_str(" deleted="); out_u32((uint32_t)deleted);
  out_str(" inserted="); out_u32((uint32_t)inserted);
  if (json_mode) { out_byte('\\'); out_byte('n'); } else { out_byte('\n'); }
  for (uint32_t hi = 0; hi < hunks_len; hi++) {
    const ChangeRun *first = &changes[h_start[hi]], *last = &changes[h_end[hi] - 1];
    int32_t oldStart = first->o > 3 ? first->o - 3 : 0;
    int32_t newStart = first->p - (first->o - oldStart);
    int32_t remAfter = (int32_t)n - (last->o + last->dels);
    int32_t after = remAfter < 3 ? remAfter : 3;
    int32_t oldEnd = last->o + last->dels + after;
    int32_t newEnd = last->p + last->ins + after;
    out_str("@ "); out_u32((uint32_t)(oldStart + 1)); out_byte(' '); out_u32((uint32_t)(oldEnd - oldStart));
    out_byte(' '); out_u32((uint32_t)(newStart + 1)); out_byte(' '); out_u32((uint32_t)(newEnd - newStart));
    if (json_mode) { out_byte('\\'); out_byte('n'); } else { out_byte('\n'); }
    int32_t at = oldStart;
    for (uint32_t ci = h_start[hi]; ci < h_end[hi]; ci++) {
      const ChangeRun *c = &changes[ci];
      for (; at < c->o; at++) { uint32_t l = a[at].len; out_byte('='); out_bytes(buf + a[at].off, l & LEN_MASK); if (l & BARE_FLAG) { if (json_mode) out_str("\\n%\\n"); else out_str("\n%\n"); } }
      for (int32_t di = 0; di < c->dels; di++) { uint32_t l = a[c->o + di].len; out_byte('-'); out_bytes(buf + a[c->o + di].off, l & LEN_MASK); if (l & BARE_FLAG) { if (json_mode) out_str("\\n%\\n"); else out_str("\n%\n"); } }
      for (int32_t ii = 0; ii < c->ins; ii++) { uint32_t l = b[c->p + ii].len; out_byte('+'); out_bytes(buf + b[c->p + ii].off, l & LEN_MASK); if (l & BARE_FLAG) { if (json_mode) out_str("\\n%\\n"); else out_str("\n%\n"); } }
      at = c->o + c->dels;
    }
    for (; at < oldEnd; at++) { uint32_t l = a[at].len; out_byte('='); out_bytes(buf + a[at].off, l & LEN_MASK); if (l & BARE_FLAG) { if (json_mode) out_str("\\n%\\n"); else out_str("\n%\n"); } }
  }
}

// ---------------- Streaming JSON case parser ----------------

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
  g_out_pos = 0;
  g_out_overflow = 0;

  uint32_t pos = skip_ws(buf, avail_len, 0);
  if (is_first) {
    if (pos >= avail_len) return -2;
    if (buf[pos] != '[') return 0;
    pos = skip_ws(buf, avail_len, pos + 1);
    if (pos >= avail_len) return -2;
    if (buf[pos] == ']') {
      out_byte('['); out_byte(']');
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
          oldEnd = (uint32_t)e;
          pos = oldEnd + 1;
          got_old = 1;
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
          newEnd = (uint32_t)e;
          pos = newEnd + 1;
          got_new = 1;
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

  // Try blazing-fast 64B SIMD lockstep + local resync first!
  if (diff_lockstep_json(buf, oldStart, oldEnd, newStart, newEnd, is_first, done, g_scratch_base)) {
    g_consumed = pos;
    return done ? 2 : 1;
  }

  // Seamless fallback to full hash + LIS + Myers
  g_out_pos = 0;
  g_out_overflow = 0;
  uint32_t max_lines = 49152u;
  uint32_t cur = align8(g_scratch_base);
  LineSpan *linesA = (LineSpan *)(uintptr_t)cur; cur = align8(cur + max_lines * sizeof(LineSpan));
  LineSpan *linesB = (LineSpan *)(uintptr_t)cur; cur = align8(cur + max_lines * sizeof(LineSpan));
  uint64_t *hashA = (uint64_t *)(uintptr_t)cur; cur = align8(cur + max_lines * sizeof(uint64_t));
  uint64_t *hashB = (uint64_t *)(uintptr_t)cur; cur = align8(cur + max_lines * sizeof(uint64_t));
  ensure_mem(cur + 1024u * 1024u);

  uint32_t nA = 0, nB = 0;
  if (scan_json_lines(buf, oldStart, oldEnd, linesA, hashA, max_lines, &nA) < 0) return 0;
  if (scan_json_lines(buf, newStart, newEnd, linesB, hashB, max_lines, &nB) < 0) return 0;

  out_byte(is_first ? '[' : ',');
  out_byte('"');
  diff_full_exact(buf, linesA, hashA, nA, linesB, hashB, nB, 1, cur);
  out_byte('"');
  if (done) out_byte(']');
  if (g_out_overflow) return 0;

  g_out_start = g_out_ptr;
  g_out_len = g_out_pos;
  g_consumed = pos;
  return done ? 2 : 1;
}

__attribute__((export_name("diff_single_utf8")))
int32_t diff_single_utf8(uint32_t old_len, uint32_t new_len) {
  const uint8_t *buf = (const uint8_t *)(uintptr_t)g_in_ptr;
  g_out_buf = (uint8_t *)(uintptr_t)g_out_ptr;
  g_out_pos = 0;
  g_out_overflow = 0;

  uint32_t max_lines = 262144u;
  uint32_t cur = align8(g_scratch_base);
  LineSpan *linesA = (LineSpan *)(uintptr_t)cur; cur = align8(cur + max_lines * sizeof(LineSpan));
  LineSpan *linesB = (LineSpan *)(uintptr_t)cur; cur = align8(cur + max_lines * sizeof(LineSpan));
  uint64_t *hashA = (uint64_t *)(uintptr_t)cur; cur = align8(cur + max_lines * sizeof(uint64_t));
  uint64_t *hashB = (uint64_t *)(uintptr_t)cur; cur = align8(cur + max_lines * sizeof(uint64_t));
  ensure_mem(cur + 1024u * 1024u);

  uint32_t nA = scan_raw_lines(buf, 0, old_len, linesA, hashA);
  uint32_t nB = scan_raw_lines(buf, old_len, new_len, linesB, hashB);
  diff_full_exact(buf, linesA, hashA, nA, linesB, hashB, nB, 0, cur);
  if (g_out_overflow) return 0;
  g_out_start = g_out_ptr;
  g_out_len = g_out_pos;
  return 1;
}
