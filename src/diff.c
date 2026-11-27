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
  for (; i + 16 <= n; i += 16) {
    wasm_v128_store(dst + i, wasm_v128_load(src + i));
  }
  for (; i + 8 <= n; i += 8) {
    *(uint64_t *)(dst + i) = *(const uint64_t *)(src + i);
  }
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
  for (; i < n; i++) {
    if (a[i] != b[i]) return 0;
  }
  return 1;
}

// O(1) fast 64-bit hash: samples head, middle, and tail words + length.
// Exact equality is always verified by eq_bytes on hash match.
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
  uint32_t len; // bit 31 = bare (no trailing newline)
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
  g_out_cap = align8(out_cap + 64u);
  g_scratch_base = g_out_ptr + g_out_cap;
  ensure_mem(g_scratch_base + 2u * 1024u * 1024u);
  return g_in_ptr;
}

__attribute__((export_name("get_out_ptr"))) uint32_t get_out_ptr(void) { return g_out_ptr; }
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
  while (v > 0) {
    tmp[n++] = (uint8_t)('0' + (v % 10u));
    v /= 10u;
  }
  while (n > 0) out_byte(tmp[--n]);
}

// Fused SIMD128 JSON string scanner + O(1) line hashing
// Returns offset of closing '"' on success, -1 on fallback (\u, \/, overflow), -2 on need more bytes
static int32_t scan_json_lines(const uint8_t *buf, uint32_t buf_len, uint32_t pos,
                               LineSpan *lines, uint64_t *hashes,
                               uint32_t max_lines, uint32_t *out_count) {
  uint32_t count = 0;
  uint32_t line_start = pos;
  const v128_t v_bs = wasm_i8x16_splat('\\');
  const v128_t v_qt = wasm_i8x16_splat('"');

  while (pos < buf_len) {
    while (pos + 16 <= buf_len) {
      v128_t v = wasm_v128_load(buf + pos);
      v128_t m = wasm_v128_or(wasm_i8x16_eq(v, v_bs), wasm_i8x16_eq(v, v_qt));
      int32_t mask = wasm_i8x16_bitmask(m);
      if (mask == 0) {
        pos += 16;
        continue;
      }
      pos += (uint32_t)__builtin_ctz((uint32_t)mask);
      goto special;
    }
    while (pos < buf_len) {
      uint8_t c = buf[pos];
      if (c == '\\' || c == '"') goto special;
      pos++;
    }
    return -2; // need more bytes

  special:
    if (buf[pos] == '"') {
      if (pos > line_start) {
        if (count >= max_lines) return -1;
        uint32_t l = pos - line_start;
        lines[count].off = line_start;
        lines[count].len = l | BARE_FLAG;
        hashes[count] = hash_o1(buf + line_start, l);
        count++;
      }
      *out_count = count;
      return (int32_t)pos;
    }
    if (pos + 1 >= buf_len) return -2;
    uint8_t esc = buf[pos + 1];
    if (esc == 'n') {
      pos += 2;
      if (count >= max_lines) return -1;
      uint32_t l = pos - line_start;
      lines[count].off = line_start;
      lines[count].len = l;
      hashes[count] = hash_o1(buf + line_start, l);
      count++;
      line_start = pos;
    } else if (esc == 'u' || esc == '/') {
      return -1;
    } else {
      pos += 2;
    }
  }
  return -2;
}

static uint32_t scan_raw_lines(const uint8_t *buf, uint32_t start, uint32_t len,
                               LineSpan *lines, uint64_t *hashes) {
  uint32_t count = 0;
  uint32_t pos = start;
  uint32_t end = start + len;
  uint32_t line_start = start;
  const v128_t v_nl = wasm_i8x16_splat('\n');

  while (pos + 16 <= end) {
    v128_t v = wasm_v128_load(buf + pos);
    int32_t mask = wasm_i8x16_bitmask(wasm_i8x16_eq(v, v_nl));
    if (mask == 0) {
      pos += 16;
      continue;
    }
    while (mask != 0) {
      uint32_t tz = (uint32_t)__builtin_ctz((uint32_t)mask);
      uint32_t nl_end = pos + tz + 1;
      uint32_t l = nl_end - line_start;
      lines[count].off = line_start;
      lines[count].len = l;
      hashes[count] = hash_o1(buf + line_start, l);
      count++;
      line_start = nl_end;
      mask &= mask - 1;
    }
    pos += 16;
  }
  while (pos < end) {
    if (buf[pos] == '\n') {
      pos++;
      uint32_t l = pos - line_start;
      lines[count].off = line_start;
      lines[count].len = l;
      hashes[count] = hash_o1(buf + line_start, l);
      count++;
      line_start = pos;
    } else {
      pos++;
    }
  }
  if (end > line_start) {
    uint32_t l = end - line_start;
    lines[count].off = line_start;
    lines[count].len = l | BARE_FLAG;
    hashes[count] = hash_o1(buf + line_start, l);
    count++;
  }
  return count;
}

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
      if (!canRemove && !canAdd) {
        V[offset + k] = UNDEF;
        continue;
      }

      int32_t byDel = canRemove ? (remOld + 1) : -2;
      int32_t byIns = canAdd ? addOld : -2;

      int32_t oldPos;
      uint32_t isDel;
      if (byDel >= byIns) { oldPos = byDel; isDel = 1; }
      else { oldPos = byIns; isDel = 0; }
      int32_t newPos = oldPos - k;
      int32_t common = 0;
      while (newPos + 1 < newLen && oldPos + 1 < oldLen && a[oldPos + 1] == b[newPos + 1]) {
        newPos++;
        oldPos++;
        common++;
      }

      uint32_t slot = base + (uint32_t)((k + d) >> 1);
      trace[slot] = (common << 1) | (int32_t)isDel;
      V[offset + k] = oldPos;

      if (oldPos + 1 >= oldLen && newPos + 1 >= newLen) {
        fin_d = d;
        fin_k = k;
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

    int32_t d = fin_d;
    int32_t k = fin_k;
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

static void diff_one_case(const uint8_t *buf,
                          const LineSpan *a, const uint64_t *hashA, uint32_t n,
                          const LineSpan *b, const uint64_t *hashB, uint32_t m,
                          int json_mode,
                          uint32_t scratch_start) {
  uint32_t prefix = 0;
  while (prefix < n && prefix < m) {
    if (hashA[prefix] != hashB[prefix] || a[prefix].len != b[prefix].len) break;
    if (!eq_bytes(buf + a[prefix].off, buf + b[prefix].off, a[prefix].len & LEN_MASK)) break;
    prefix++;
  }
  uint32_t suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix) {
    uint32_t ia = n - 1 - suffix;
    uint32_t ib = m - 1 - suffix;
    if (hashA[ia] != hashB[ib] || a[ia].len != b[ib].len) break;
    if (!eq_bytes(buf + a[ia].off, buf + b[ib].off, a[ia].len & LEN_MASK)) break;
    suffix++;
  }

  uint32_t n_mid = n - prefix - suffix;
  uint32_t m_mid = m - prefix - suffix;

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

  uint32_t *ht = (uint32_t *)(uintptr_t)cur;
  cur = align8(cur + ht_size * sizeof(uint32_t));

  uint32_t *idA = (uint32_t *)(uintptr_t)cur;
  cur = align8(cur + (n_mid + 1u) * sizeof(uint32_t));
  uint32_t *idB = (uint32_t *)(uintptr_t)cur;
  cur = align8(cur + (m_mid + 1u) * sizeof(uint32_t));

  uint32_t max_ids = n_mid + 2u;
  uint64_t *rep_hash = (uint64_t *)(uintptr_t)cur;
  cur = align8(cur + max_ids * sizeof(uint64_t));
  uint32_t *rep_idx = (uint32_t *)(uintptr_t)cur;
  cur = align8(cur + max_ids * sizeof(uint32_t));
  uint32_t *cntA = (uint32_t *)(uintptr_t)cur;
  cur = align8(cur + max_ids * sizeof(uint32_t));
  uint32_t *cntB = (uint32_t *)(uintptr_t)cur;
  cur = align8(cur + max_ids * sizeof(uint32_t));
  uint32_t *posB = (uint32_t *)(uintptr_t)cur;
  cur = align8(cur + max_ids * sizeof(uint32_t));

  uint32_t runs_cap = n_mid + m_mid + 16u;
  EditRun *runs = (EditRun *)(uintptr_t)cur;
  cur = align8(cur + runs_cap * sizeof(EditRun));

  ensure_mem(cur + 512u * 1024u);
  __builtin_memset(ht, 0, ht_size * sizeof(uint32_t));

  uint32_t next_id = 1;
  for (uint32_t i = 0; i < n_mid; i++) {
    uint32_t ai = prefix + i;
    uint64_t h = hashA[ai];
    uint32_t len = a[ai].len & LEN_MASK;
    uint32_t off = a[ai].off;
    uint32_t slot = (uint32_t)h & ht_mask;
    while (1) {
      uint32_t id = ht[slot];
      if (id == 0) {
        id = next_id++;
        ht[slot] = id;
        rep_hash[id] = h;
        rep_idx[id] = ai;
        cntA[id] = 1;
        cntB[id] = 0;
        idA[i] = id;
        break;
      }
      if (rep_hash[id] == h) {
        uint32_t ri = rep_idx[id];
        if ((a[ri].len & LEN_MASK) == len && eq_bytes(buf + a[ri].off, buf + off, len)) {
          idA[i] = id;
          cntA[id]++;
          break;
        }
      }
      slot = (slot + 1u) & ht_mask;
    }
  }

  for (uint32_t j = 0; j < m_mid; j++) {
    uint32_t bj = prefix + j;
    uint64_t h = hashB[bj];
    uint32_t len = b[bj].len & LEN_MASK;
    uint32_t off = b[bj].off;
    uint32_t slot = (uint32_t)h & ht_mask;
    while (1) {
      uint32_t id = ht[slot];
      if (id == 0) {
        idB[j] = 0x80000000u;
        break;
      }
      if (rep_hash[id] == h) {
        uint32_t ri = rep_idx[id];
        if ((a[ri].len & LEN_MASK) == len && eq_bytes(buf + a[ri].off, buf + off, len)) {
          idB[j] = id;
          cntB[id]++;
          if (cntB[id] == 1) posB[id] = j;
          break;
        }
      }
      slot = (slot + 1u) & ht_mask;
    }
  }

  MyersCtx ctx;
  ctx.runs = runs;
  ctx.runs_len = 0;
  if (prefix > 0) emit_run(&ctx, OP_KEEP, (int32_t)prefix);

  uint32_t max_u = (n_mid < m_mid ? n_mid : m_mid) + 1u;
  uint32_t *u_i = (uint32_t *)(uintptr_t)cur;
  cur = align8(cur + max_u * sizeof(uint32_t));
  uint32_t *u_j = (uint32_t *)(uintptr_t)cur;
  cur = align8(cur + max_u * sizeof(uint32_t));
  uint32_t *tails = (uint32_t *)(uintptr_t)cur;
  cur = align8(cur + max_u * sizeof(uint32_t));
  uint32_t *tail_idx = (uint32_t *)(uintptr_t)cur;
  cur = align8(cur + max_u * sizeof(uint32_t));
  int32_t *prev = (int32_t *)(uintptr_t)cur;
  cur = align8(cur + max_u * sizeof(int32_t));
  uint32_t *lis_i = (uint32_t *)(uintptr_t)cur;
  cur = align8(cur + max_u * sizeof(uint32_t));
  uint32_t *lis_j = (uint32_t *)(uintptr_t)cur;
  cur = align8(cur + max_u * sizeof(uint32_t));

  ensure_mem(cur + 512u * 1024u);

  uint32_t u_cnt = 0;
  for (uint32_t i = 0; i < n_mid; i++) {
    uint32_t id = idA[i];
    if (cntA[id] == 1 && cntB[id] == 1) {
      u_i[u_cnt] = i;
      u_j[u_cnt] = posB[id];
      u_cnt++;
    }
  }

  uint32_t t_len = 0;
  for (uint32_t idx = 0; idx < u_cnt; idx++) {
    uint32_t jv = u_j[idx];
    uint32_t lo = 0, hi = t_len;
    if (t_len > 0 && jv > tails[t_len - 1]) {
      lo = t_len;
    } else {
      while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (tails[mid] < jv) lo = mid + 1;
        else hi = mid;
      }
    }
    prev[idx] = (lo > 0) ? (int32_t)tail_idx[lo - 1] : -1;
    tails[lo] = jv;
    tail_idx[lo] = idx;
    if (lo == t_len) t_len++;
  }

  uint32_t lis_len = t_len;
  if (lis_len > 0) {
    int32_t c = (int32_t)tail_idx[t_len - 1];
    uint32_t w = lis_len;
    while (c >= 0) {
      w--;
      lis_i[w] = u_i[c];
      lis_j[w] = u_j[c];
      c = prev[c];
    }
  }

  const uint32_t MIN_UNIQUE_ANCHOR = 3;
  uint32_t prev_x = 0, prev_y = 0;
  uint32_t idx = 0;

  while (idx < lis_len) {
    uint32_t start_idx = idx;
    uint32_t i0 = lis_i[idx];
    uint32_t j0 = lis_j[idx];
    int32_t diag = (int32_t)i0 - (int32_t)j0;
    uint32_t last_i = i0;
    uint32_t last_j = j0;
    idx++;

    while (idx < lis_len) {
      uint32_t ni = lis_i[idx];
      uint32_t nj = lis_j[idx];
      if ((int32_t)ni - (int32_t)nj != diag) break;
      int all_eq = 1;
      for (uint32_t k = last_i + 1; k < ni; k++) {
        if (idA[k] != idB[(uint32_t)((int32_t)k - diag)]) { all_eq = 0; break; }
      }
      if (!all_eq) break;
      last_i = ni;
      last_j = nj;
      idx++;
    }

    if (idx - start_idx >= MIN_UNIQUE_ANCHOR) {
      myers_gap(&ctx, idA + prev_x, (int32_t)(i0 - prev_x),
                idB + prev_y, (int32_t)(j0 - prev_y), cur);
      emit_run(&ctx, OP_KEEP, (int32_t)(last_i - i0 + 1u));
      prev_x = last_i + 1u;
      prev_y = last_j + 1u;
    }
  }

  myers_gap(&ctx, idA + prev_x, (int32_t)(n_mid - prev_x),
            idB + prev_y, (int32_t)(m_mid - prev_y), cur);
  if (suffix > 0) emit_run(&ctx, OP_KEEP, (int32_t)suffix);

  uint32_t ch_base = (uint32_t)(uintptr_t)u_i;
  ChangeRun *changes = (ChangeRun *)(uintptr_t)ch_base;
  uint32_t changes_len = 0;
  int32_t o = 0, p = 0, deleted = 0, inserted = 0;

  for (uint32_t r = 0; r < ctx.runs_len; r++) {
    uint8_t kind = ctx.runs[r].kind;
    int32_t cnt = ctx.runs[r].count;
    if (kind == OP_KEEP) { o += cnt; p += cnt; continue; }
    if (changes_len == 0 ||
        changes[changes_len - 1].o + changes[changes_len - 1].dels != o ||
        changes[changes_len - 1].p + changes[changes_len - 1].ins != p) {
      changes[changes_len].o = o;
      changes[changes_len].p = p;
      changes[changes_len].dels = 0;
      changes[changes_len].ins = 0;
      changes_len++;
    }
    ChangeRun *c = &changes[changes_len - 1];
    if (kind == OP_DELETE) { c->dels += cnt; o += cnt; deleted += cnt; }
    else { c->ins += cnt; p += cnt; inserted += cnt; }
  }

  uint32_t h_cur = align8(ch_base + (changes_len + 1u) * sizeof(ChangeRun));
  uint32_t *h_start = (uint32_t *)(uintptr_t)h_cur;
  uint32_t *h_end = (uint32_t *)(uintptr_t)align8(h_cur + (changes_len + 1u) * sizeof(uint32_t));
  ensure_mem(align8(h_cur + 2u * (changes_len + 1u) * sizeof(uint32_t)) + 4096u);

  uint32_t hunks_len = 0;
  for (uint32_t i = 0; i < changes_len; i++) {
    if (hunks_len > 0) {
      const ChangeRun *prev_c = &changes[h_end[hunks_len - 1] - 1];
      if (changes[i].o - (prev_c->o + prev_c->dels) <= 6) {
        h_end[hunks_len - 1] = i + 1;
        continue;
      }
    }
    h_start[hunks_len] = i;
    h_end[hunks_len] = i + 1;
    hunks_len++;
  }

  out_str("makefun-diff/1 old="); out_u32(n);
  out_str(" new="); out_u32(m);
  out_str(" hunks="); out_u32(hunks_len);
  out_str(" deleted="); out_u32((uint32_t)deleted);
  out_str(" inserted="); out_u32((uint32_t)inserted);
  if (json_mode) { out_byte('\\'); out_byte('n'); } else { out_byte('\n'); }

  for (uint32_t hi = 0; hi < hunks_len; hi++) {
    const ChangeRun *first = &changes[h_start[hi]];
    const ChangeRun *last = &changes[h_end[hi] - 1];
    int32_t oldStart = first->o > 3 ? first->o - 3 : 0;
    int32_t newStart = first->p - (first->o - oldStart);
    int32_t remAfter = (int32_t)n - (last->o + last->dels);
    int32_t after = remAfter < 3 ? remAfter : 3;
    int32_t oldEnd = last->o + last->dels + after;
    int32_t newEnd = last->p + last->ins + after;

    out_str("@ "); out_u32((uint32_t)(oldStart + 1));
    out_byte(' '); out_u32((uint32_t)(oldEnd - oldStart));
    out_byte(' '); out_u32((uint32_t)(newStart + 1));
    out_byte(' '); out_u32((uint32_t)(newEnd - newStart));
    if (json_mode) { out_byte('\\'); out_byte('n'); } else { out_byte('\n'); }

    int32_t at = oldStart;
    for (uint32_t ci = h_start[hi]; ci < h_end[hi]; ci++) {
      const ChangeRun *c = &changes[ci];
      for (; at < c->o; at++) {
        uint32_t l = a[at].len;
        out_byte('=');
        out_bytes(buf + a[at].off, l & LEN_MASK);
        if (l & BARE_FLAG) { if (json_mode) out_str("\\n%\\n"); else out_str("\n%\n"); }
      }
      for (int32_t di = 0; di < c->dels; di++) {
        uint32_t l = a[c->o + di].len;
        out_byte('-');
        out_bytes(buf + a[c->o + di].off, l & LEN_MASK);
        if (l & BARE_FLAG) { if (json_mode) out_str("\\n%\\n"); else out_str("\n%\n"); }
      }
      for (int32_t ii = 0; ii < c->ins; ii++) {
        uint32_t l = b[c->p + ii].len;
        out_byte('+');
        out_bytes(buf + b[c->p + ii].off, l & LEN_MASK);
        if (l & BARE_FLAG) { if (json_mode) out_str("\\n%\\n"); else out_str("\n%\n"); }
      }
      at = c->o + c->dels;
    }
    for (; at < oldEnd; at++) {
      uint32_t l = a[at].len;
      out_byte('=');
      out_bytes(buf + a[at].off, l & LEN_MASK);
      if (l & BARE_FLAG) { if (json_mode) out_str("\\n%\\n"); else out_str("\n%\n"); }
    }
  }
}

static inline uint32_t skip_ws(const uint8_t *buf, uint32_t len, uint32_t pos) {
  while (pos < len) {
    uint8_t c = buf[pos];
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') pos++;
    else break;
  }
  return pos;
}

static int32_t skip_json_string(const uint8_t *buf, uint32_t len, uint32_t pos) {
  if (pos >= len) return -2;
  if (buf[pos] != '"') return -1;
  pos++;
  while (pos < len) {
    uint8_t c = buf[pos];
    if (c == '"') return (int32_t)(pos + 1);
    if (c == '\\') {
      if (pos + 1 >= len) return -2;
      pos += 2;
    } else pos++;
  }
  return -2;
}

static int32_t match_key(const uint8_t *buf, uint32_t len, uint32_t pos, const char *key, uint32_t klen) {
  if (pos + klen + 2 > len) return -2;
  if (buf[pos] != '"' || buf[pos + klen + 1] != '"') return -1;
  for (uint32_t i = 0; i < klen; i++) {
    if (buf[pos + 1 + i] != (uint8_t)key[i]) return -1;
  }
  return (int32_t)(pos + klen + 2);
}

// Streaming one-case-at-a-time processor!
// `is_first`: 1 for first call (expects '['), 0 for subsequent calls.
// Returns:
//   1 = processed 1 case (more cases follow; output in [g_out_ptr, g_out_ptr+g_out_len), consumed g_consumed bytes)
//   2 = processed final case and reached ']' (output includes closing ']')
//   3 = empty array '[]'
//  -2 = need more input bytes (buffer didn't hold full case yet)
//   0 = fallback to JS JSON.parse
__attribute__((export_name("stream_next_case")))
int32_t stream_next_case(uint32_t avail_len, int32_t is_first) {
  const uint8_t *buf = (const uint8_t *)(uintptr_t)g_in_ptr;
  g_out_buf = (uint8_t *)(uintptr_t)g_out_ptr;
  g_out_pos = 0;
  g_out_overflow = 0;

  uint32_t max_lines = 49152u;
  uint32_t cur = align8(g_scratch_base);
  LineSpan *linesA = (LineSpan *)(uintptr_t)cur;
  cur = align8(cur + max_lines * sizeof(LineSpan));
  LineSpan *linesB = (LineSpan *)(uintptr_t)cur;
  cur = align8(cur + max_lines * sizeof(LineSpan));
  uint64_t *hashA = (uint64_t *)(uintptr_t)cur;
  cur = align8(cur + max_lines * sizeof(uint64_t));
  uint64_t *hashB = (uint64_t *)(uintptr_t)cur;
  cur = align8(cur + max_lines * sizeof(uint64_t));
  uint32_t diff_scratch = cur;
  ensure_mem(diff_scratch + 1024u * 1024u);

  uint32_t pos = skip_ws(buf, avail_len, 0);
  if (is_first) {
    if (pos >= avail_len) return -2;
    if (buf[pos] != '[') return 0;
    pos = skip_ws(buf, avail_len, pos + 1);
    if (pos >= avail_len) return -2;
    if (buf[pos] == ']') {
      out_byte('['); out_byte(']');
      g_out_len = g_out_pos;
      g_consumed = pos + 1;
      return 3;
    }
    out_byte('[');
  } else {
    out_byte(',');
  }

  if (pos >= avail_len) return -2;
  if (buf[pos] != '{') return 0;
  pos = skip_ws(buf, avail_len, pos + 1);

  int got_input = 0, got_old = 0, got_new = 0;
  uint32_t nA = 0, nB = 0;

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
    } else if (k_end == -2) {
      return -2;
    } else if ((k_end = match_key(buf, avail_len, pos, "input", 5)) > 0) {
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
          int32_t str_end = scan_json_lines(buf, avail_len, pos + 1, linesA, hashA, max_lines, &nA);
          if (str_end < 0) return str_end == -2 ? -2 : 0;
          pos = (uint32_t)(str_end + 1);
          got_old = 1;
        } else if (ik_end == -2) {
          return -2;
        } else if ((ik_end = match_key(buf, avail_len, pos, "new", 3)) > 0) {
          pos = skip_ws(buf, avail_len, (uint32_t)ik_end);
          if (pos >= avail_len) return -2;
          if (buf[pos] != ':') return 0;
          pos = skip_ws(buf, avail_len, pos + 1);
          if (pos >= avail_len) return -2;
          if (buf[pos] != '"') return 0;
          int32_t str_end = scan_json_lines(buf, avail_len, pos + 1, linesB, hashB, max_lines, &nB);
          if (str_end < 0) return str_end == -2 ? -2 : 0;
          pos = (uint32_t)(str_end + 1);
          got_new = 1;
        } else if (ik_end == -2) {
          return -2;
        } else {
          return 0;
        }
        pos = skip_ws(buf, avail_len, pos);
        if (pos >= avail_len) return -2;
        if (buf[pos] == ',') pos++;
      }
      got_input = 1;
    } else if (k_end == -2) {
      return -2;
    } else {
      return 0;
    }
    pos = skip_ws(buf, avail_len, pos);
    if (pos >= avail_len) return -2;
    if (buf[pos] == ',') pos++;
  }

  if (!got_input || !got_old || !got_new) return 0;

  pos = skip_ws(buf, avail_len, pos);
  if (pos >= avail_len) return -2;
  int done = 0;
  if (buf[pos] == ',') {
    pos++;
  } else if (buf[pos] == ']') {
    pos++;
    done = 1;
  } else {
    return 0;
  }

  out_byte('"');
  diff_one_case(buf, linesA, hashA, nA, linesB, hashB, nB, 1, diff_scratch);
  out_byte('"');
  if (done) out_byte(']');

  if (g_out_overflow) return 0;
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
  LineSpan *linesA = (LineSpan *)(uintptr_t)cur;
  cur = align8(cur + max_lines * sizeof(LineSpan));
  LineSpan *linesB = (LineSpan *)(uintptr_t)cur;
  cur = align8(cur + max_lines * sizeof(LineSpan));
  uint64_t *hashA = (uint64_t *)(uintptr_t)cur;
  cur = align8(cur + max_lines * sizeof(uint64_t));
  uint64_t *hashB = (uint64_t *)(uintptr_t)cur;
  cur = align8(cur + max_lines * sizeof(uint64_t));
  uint32_t diff_scratch = cur;
  ensure_mem(diff_scratch + 2u * 1024u * 1024u);

  uint32_t nA = scan_raw_lines(buf, 0, old_len, linesA, hashA);
  uint32_t nB = scan_raw_lines(buf, old_len, new_len, linesB, hashB);
  diff_one_case(buf, linesA, hashA, nA, linesB, hashB, nB, 0, diff_scratch);
  if (g_out_overflow) return 0;
  g_out_len = g_out_pos;
  return 1;
}
