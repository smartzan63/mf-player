#include <arm_neon.h>

#include <stdint.h>
#include <stdlib.h>

#include <string.h>
#define W 60
#define H 34
#define S 80
#define N (S * 52)
typedef uint16_t Plane[N];

static int clamp(int x, int n) { return x < 0 ? 0 : x >= n ? n - 1 : x; }
static void prep(Plane a, uint8_t *p) {
  for (int y = 0; y < 52; y++)
    for (int x = 0; x < S; x++) {
      int v = 0;
      for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
          v += p[clamp(y - 8 + i, H) * W + clamp(x - 8 + j, W)];
      a[y * S + x] = v;
    }
}
typedef uint32_t Map[H][64];
// [winner or runner-up][direction][row][padded column]
typedef uint32_t Best[2][2][34][72];
_Static_assert(sizeof(Best) == 9792 * 4 && sizeof(Plane) == 4160 * 2,
               "Rust buffer layout");
void mf_prepare_plane(const uint8_t *ptr, Plane p) {
  uint8_t raw[2040];
  for (int j = 0; j < 2040; j++)
    raw[j] = ptr[4 * j];
  prep(p, raw);
}
// Cost is the upper 24 bits. Zero wins ties, then row-major displacement.
static inline uint32x4_t candidate(uint32x4_t cost, int dx, int dy) {
  return vorrq_u32(vshlq_n_u32(cost, 8),
                   vdupq_n_u32((dx || dy) ? (dy + 4) * 16 + dx + 5 : 0));
}
static inline void update(uint32_t *p, uint32_t *runner, uint32x4_t value) {
  uint32x4_t old = vld1q_u32(p);
  vst1q_u32(p, vminq_u32(old, value));
  vst1q_u32(runner, vminq_u32(vld1q_u32(runner), vmaxq_u32(old, value)));
}
// Evaluate a disjoint range of the 9x9 search. A 4x4 SAD fits in 16 bits
// (16 * 4 * 255). The reversed displacement has the same SAD at the
// displaced pixel. Four padding columns on each side absorb out-of-bounds
// reverse stores and are never read when packing.
void mf_range_costs(const uint16_t *a, const uint16_t *b, Best best, int first,
                    int end) {

  for (int offset = first; offset < end; offset++) {
    int dy = offset / 9 - 4, dx = offset % 9 - 4;
    uint16x8_t ring[4][8] = {0}, col[8] = {0};
    // Scores in hundredths. Raw samples are quarter units.
    int pen = 900 * (abs(dx) + abs(dy)) + dx * dx + dy * dy;
    for (int y = 0; y < 37; y++)
      for (int x = 0; x < 64; x += 8) {
        int k = (y + 6) * S + x + 6, t = k + dy * S + dx, i = x / 8;
        uint16x8_t d = vabdq_u16(vld1q_u16(a + k), vld1q_u16(b + t));
        uint16x8_t e = vabdq_u16(vld1q_u16(a + k + 3), vld1q_u16(b + t + 3));
        uint16x8_t f = vabdq_u16(vld1q_u16(a + k + 1), vld1q_u16(b + t + 1));
        uint16x8_t g = vabdq_u16(vld1q_u16(a + k + 2), vld1q_u16(b + t + 2));
        uint16x8_t r = vaddq_u16(vaddq_u16(d, e), vaddq_u16(f, g));
        col[i] = vaddq_u16(vsubq_u16(col[i], ring[y % 4][i]), r);
        ring[y % 4][i] = r;
        if (y < 3 || y - 3 + dy < 0 || y - 3 + dy >= 34)
          continue;
        for (int h = 0; h < 2; h++) {
          int xx = x + h * 4;
          if (xx >= 60)
            continue;
          uint16x4_t s = h ? vget_high_u16(col[i]) : vget_low_u16(col[i]);
          uint32x4_t cost = vmlal_n_u16(vdupq_n_u32(pen), s, 25);
          uint32x4_t cols = {0, 1, 2, 3};
          uint32x4_t invalid =
              vcgeq_u32(vaddq_u32(cols, vdupq_n_u32(xx + dx)), vdupq_n_u32(60));
          uint32_t *p = &best[0][0][y - 3][4 + xx],
                   *q = &best[0][1][y - 3 + dy][4 + xx + dx];
          uint32_t *p2 = &best[1][0][y - 3][4 + xx],
                   *q2 = &best[1][1][y - 3 + dy][4 + xx + dx];
          update(p, p2, vorrq_u32(invalid, candidate(cost, dx, dy)));
          update(q, q2, candidate(cost, -dx, -dy));
        }
      }
  }
}
void mf_reduce_costs(uint32_t *dst, const uint32_t *src) {
  // Merge the two winners first. Either runner-up may still be second.
  for (int i = 0; i < 4896; i += 4) {
    update(dst + i, dst + 4896 + i, vld1q_u32(src + i));
    vst1q_u32(dst + 4896 + i,
              vminq_u32(vld1q_u32(dst + 4896 + i), vld1q_u32(src + 4896 + i)));
  }
}
void mf_pack_costs(const Best best, uint8_t *out) {
  Map result[2];
  for (int d = 0; d < 2; d++)
    for (int y = 0; y < 34; y++)
      for (int x = 0; x < 60; x++) {
        unsigned v = best[0][d][y][x + 4], rank = v & 255;
        unsigned pos = rank ? rank - 1 : 68;
        unsigned margin = (best[1][d][y][x + 4] >> 8) - (v >> 8);
        if (margin > 65535)
          margin = 65535;
        result[d][y][x] = (pos & 15) | ((pos >> 4) << 8) | (margin << 16);
      }

  for (int d = 0; d < 2; d++)
    for (int y = 0; y < 34; y++)
      memcpy(out + 8160 * d + 240 * y, result[d][y], 240);
}
