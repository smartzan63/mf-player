// Motion-interpolation shader bodies shared by the GLES backend (`motion.rs`)
// and the Vulkan backend (`vulkan.rs`). `build.rs` turns these GLSL ES 1.00
// fragment shaders into GLSL 450 compute shaders by text substitution only,
// so both backends run the same math.
// Plain `//` comments only (no inner doc comments or `crate::` paths):
// `build.rs` includes this file verbatim with `include!`.

/// Shared by every fragment shader: precision and the RGBA8 packings.
pub const HEADER: &str = r#"
precision highp float;
precision highp int;
precision highp sampler2D;

const float MAX_FLOW = 60.0;

// Two offset-binary 16-bit components, 1/64 texel units.
vec2 decodeFlow(vec4 c) {
    vec4 b = floor(c * 255.0 + 0.5);
    return (vec2(b.r * 256.0 + b.g, b.b * 256.0 + b.a) - 32768.0) * 0.015625;
}

vec4 encodeFlow(vec2 v) {
    vec2 u = clamp(floor(clamp(v, -MAX_FLOW, MAX_FLOW) * 64.0 + 0.5) + 32768.0, 0.0, 65535.0);
    vec2 hi = floor(u * 0.00390625);
    vec2 lo = u - hi * 256.0;
    return vec4(hi.x, lo.x, hi.y, lo.y) * (1.0 / 255.0);
}

// Mid-time field: two offset-binary 12-bit components (1/32 texel) and an
// 8-bit weight of source B.
vec4 encodeMid(vec2 v, float w) {
    vec2 u = clamp(floor(clamp(v, -MAX_FLOW, MAX_FLOW) * 32.0 + 0.5) + 2048.0, 0.0, 4095.0);
    vec2 hi = floor(u * 0.0625);
    vec2 lo = u - hi * 16.0;
    return vec4(hi.x, hi.y, lo.x * 16.0 + lo.y, floor(clamp(w, 0.0, 1.0) * 255.0 + 0.5)) * (1.0 / 255.0);
}

vec3 decodeMid(vec4 c) {
    vec4 b = floor(c * 255.0 + 0.5);
    float lx = floor(b.b * 0.0625);
    float ly = b.b - lx * 16.0;
    return vec3((vec2(b.r * 16.0 + lx, b.g * 16.0 + ly) - 2048.0) * 0.03125, b.a / 255.0);
}
"#;

/// Full-resolution RGBA to level-0 luma: exact 4x4 box from four bilinear taps.
pub const LUMA_SHADER: &str = r#"
uniform sampler2D u_src;
uniform vec2 u_inv;

void main() {
    vec2 c = floor(gl_FragCoord.xy) * 4.0 + 2.0;
    vec3 s = texture2D(u_src, (c + vec2(-1.0, -1.0)) * u_inv).rgb
           + texture2D(u_src, (c + vec2(1.0, -1.0)) * u_inv).rgb
           + texture2D(u_src, (c + vec2(-1.0, 1.0)) * u_inv).rgb
           + texture2D(u_src, (c + vec2(1.0, 1.0)) * u_inv).rgb;
    float l = dot(s, vec3(0.299, 0.587, 0.114)) * 0.25;
    gl_FragColor = vec4(l, l, l, 1.0);
}
"#;

/// Luma level to the next coarser level: exact 2x2 box from one bilinear tap.
pub const DOWN_SHADER: &str = r#"
uniform sampler2D u_src;
uniform vec2 u_inv;

void main() {
    float l = texture2D(u_src, (floor(gl_FragCoord.xy) * 2.0 + 1.0) * u_inv).r;
    gl_FragColor = vec4(l, l, l, 1.0);
}
"#;

/// Coarsest-level search radius of the Standard quality (default).
pub const COARSE_RADIUS_STANDARD: u32 = 4;
/// Coarsest-level search radius of the Wide motion search quality.
pub const COARSE_RADIUS_WIDE: u32 = 12;
/// Finer-level search radius (both qualities).
pub const FINE_RADIUS: u32 = 2;
/// Defines selecting the Standard coarsest-level variant of [`FLOW_SHADER`].
pub const COARSE_DEFINES: &str = "#define RADIUS 4\n#define PRED 0\n";
/// Defines selecting the Wide coarsest-level variant of [`FLOW_SHADER`].
pub const COARSE_WIDE_DEFINES: &str = "#define RADIUS 12\n#define PRED 0\n";
/// Defines selecting the finer-level variant of [`FLOW_SHADER`].
pub const FINE_DEFINES: &str = "#define RADIUS 2\n#define PRED 1\n";
/// Vulkan finer-level variant: the coarser level is read through
/// a 3x3 component-wise vector median, for the predictor and the four
/// neighbour candidates. The median is a prepass
/// ([`FLOW_MEDIAN_SHADER`]) and `u_prev` is its padded field. The GLES backend
/// keeps [`FINE_DEFINES`].
#[allow(dead_code)]
pub const FINE_MEDIAN_DEFINES: &str = "#define RADIUS 2\n#define PRED 1\n#define PRED_MEDIAN 1\n";
/// Vulkan [`WARP_SHADER`] variant: where the best colour
/// mismatch of the selected vector stays above `FALLBACK_COST` (mean RGB,
/// 0..1), fade toward the nearer source at zero motion (full at twice it).
#[allow(dead_code)]
pub const WARP_FALLBACK_DEFINES: &str = "#define FALLBACK 1\n#define FALLBACK_COST 0.12\n";
/// Added to a [`FLOW_SHADER`] variant's defines: the hybrid NPU candidate
/// (Vulkan only; see `NPU_SEED_SHADER`).
#[allow(dead_code)]
pub const NPU_DEFINE: &str = "#define NPU 1\n";
/// Defines of the confidence-blend variant of [`NPU_WARP_SHADER`] and of its
/// pair passes (Vulkan only): a level-0 block is unsure when it and its 3x3
/// neighbours all have a forward/backward inconsistency above `BLEND_FB_E`
/// level-0 texels ([`NPU_FB_CONF_SHADER`]); a pair uses the blend only when at
/// least `BLEND_FLAG_MIN` blocks are unsure.
#[allow(dead_code)]
pub const NPU_BLEND_DEFINES: &str =
    "#define BLEND 1\n#define BLEND_FB_E 12.0\n#define BLEND_FLAG_MIN 200.0\n#define BLEND_REGION_LO 0.1\n#define BLEND_REGION_HI 0.25\n";
/// Added to [`NPU_BLEND_DEFINES`]: diagnostic variant storing the blend
/// weight `w` in the output alpha.
#[allow(dead_code)]
pub const NPU_BLEND_DEBUG_DEFINE: &str = "#define BLEND_DEBUG 1\n";
/// Added to [`NPU_BLEND_DEFINES`]: the variant that also reads the mask at
/// the learned B source (the default blend variant).
#[allow(dead_code)]
pub const NPU_BLEND_B_DEFINE: &str = "#define BLEND_B 1\n";
/// Added to [`NPU_BLEND_DEFINES`] for [`NPU_FB_CONF_SHADER`] only (seed
/// check): a level-0 block is also unsure where the forward flow F leaves the
/// seed S of the level-0 forward pass, `|F - S| > max(SEED_ABS, SEED_REL
/// |S|)` level-0 texels (vector lengths), on a textured block (luma range of
/// its `FLOW_SHADER` reference patch above `SEED_TEX`).
#[allow(dead_code)]
pub const NPU_SEEDCHK_DEFINES: &str =
    "#define SEEDCHK 1\n#define SEED_ABS 2.0\n#define SEED_REL 0.5\n#define SEED_TEX 16.0\n";

/// Block matching at one level. Needs `RADIUS` and `PRED` defines. With
/// `NPU` (Vulkan only) the hybrid seed adds candidates: a +-2 window around
/// the rounded seed vector at the coarsest level, the seed vector itself
/// (neighbour weight) at finer levels.
pub const FLOW_SHADER: &str = r#"
#define SPAN (2 * RADIUS + 1)
#define CELLS (2 * RADIUS + 4)

uniform sampler2D u_ref;
uniform sampler2D u_tgt;
uniform sampler2D u_prev;
uniform vec2 u_size;
uniform vec2 u_inv;
uniform vec2 u_prev_inv;
#ifdef NPU
// Seed field in level-0 texels (encodeFlow); u_npu_scale converts it to
// this level and direction (+-1 / 2^level).
uniform sampler2D u_npu;
uniform float u_npu_scale;
#endif

const float LAMBDA_PRED = 6.0;
const float LAMBDA_ZERO = 3.0;
const float OUTSIDE = 4096.0;

vec4 R0;
vec4 R1;
vec4 R2;
vec4 R3;
vec2 gBest;
float gCost;
float gRaw;

float lumRef(vec2 p) { return texture2D(u_ref, p * u_inv).r * 255.0; }
float lumTgt(vec2 p) { return texture2D(u_tgt, p * u_inv).r * 255.0; }

vec4 rowTgt(vec2 p) {
    return vec4(lumTgt(p + vec2(-1.5, 0.0)), lumTgt(p + vec2(-0.5, 0.0)),
                lumTgt(p + vec2(0.5, 0.0)), lumTgt(p + vec2(1.5, 0.0)));
}

// SAD of the reference patch against the target patch centred at p.
float sadAt(vec2 p) {
    vec4 d = abs(rowTgt(p + vec2(0.0, -1.5)) - R0) + abs(rowTgt(p + vec2(0.0, -0.5)) - R1)
           + abs(rowTgt(p + vec2(0.0, 0.5)) - R2) + abs(rowTgt(p + vec2(0.0, 1.5)) - R3);
    return dot(d, vec4(1.0));
}

float penalty(vec2 pc, vec2 v, vec2 pred, float predWeight) {
    vec2 dp = abs(v - pred);
    vec2 dz = abs(v);
    float c = predWeight * LAMBDA_PRED * (dp.x + dp.y) + LAMBDA_ZERO * (dz.x + dz.y) + 0.01 * dot(dp, dp);
    vec2 p = pc + v;
    if (p.x < 0.0 || p.y < 0.0 || p.x > u_size.x || p.y > u_size.y) {
        c += OUTSIDE;
    }
    return c;
}

#if defined(NPU) && !PRED
// Two-minima ambiguity flag (hybrid coarsest level): the lowest
// raw SAD and a second one more than a texel away from it, tracked in one
// pass (approximate: the second may end up next to the final lowest, or miss
// a candidate that ends up far from it). Only where the second is within
// AMBIG_REL of the lowest can the SAD not tell the true vector from an alias
// a period away. Relative only: on dark, low-contrast content every SAD is
// small and a fixed margin would pass everywhere.
const float AMBIG_REL = 0.5;
vec2 aBest;
float aRaw;
float aSec;
#endif

void consider(vec2 v, float s, float c) {
    if (c < gCost) {
        gCost = c;
        gRaw = s;
        gBest = v;
    }
#if defined(NPU) && !PRED
    vec2 ad = abs(v - aBest);
    bool far = max(ad.x, ad.y) > 1.5;
    if (s < aRaw) {
        if (far) {
            aSec = aRaw;
        }
        aRaw = s;
        aBest = v;
    } else if (far && s < aSec) {
        aSec = s;
    }
#endif
}

#if defined(NPU) && !PRED
// Hybrid seed hysteresis (coarsest level): the best candidate
// within one texel of the seed. Where the SAD is ambiguous (above), it is
// kept against a candidate further away unless that one is better by more
// than SEED_MARGIN + SEED_MARGIN_REL x its SAD.
const float SEED_MARGIN = 256.0;
const float SEED_MARGIN_REL = 2.0;
vec2 sBest;
float sCost;
float sRaw;

void considerSeed(vec2 v, float s, float c) {
    consider(v, s, c);
    if (c < sCost) {
        sCost = c;
        sRaw = s;
        sBest = v;
    }
}
#endif

#if PRED
#ifdef PRED_MEDIAN
// u_prev is the coarser level's padded median field (FLOW_MEDIAN_SHADER):
// the median around coarse position cp is texel cp + 1.
vec2 coarseAt(vec2 cp) {
    return 2.0 * decodeFlow(texture2D(u_prev, (cp + 1.0) * u_prev_inv));
}
#else
vec2 coarseAt(vec2 cp) {
    return 2.0 * decodeFlow(texture2D(u_prev, cp * u_prev_inv));
}
#endif
#endif

#ifdef NPU
// Nearest seed texel at the same relative frame position.
vec2 npuAt(vec2 pc) {
    return u_npu_scale * decodeFlow(texture2D(u_npu, pc * u_inv));
}

// Content entering across the frame edge: where the seed's target lies
// outside the frame, every in-frame candidate is an alias and OUTSIDE rules
// out the truth, so the seed is taken as is (no sub-texel fit).
void seedOutside(vec2 pc) {
    vec2 v = npuAt(pc);
    vec2 p = pc + v;
    if (p.x < 0.0 || p.y < 0.0 || p.x > u_size.x || p.y > u_size.y) {
        gBest = v;
        gRaw = 0.0;
        gCost = 0.0;
    }
}
#endif

void main() {
    vec2 pc = floor(gl_FragCoord.xy) + 0.5;
    float refv[16];
    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 4; x++) {
            refv[y * 4 + x] = lumRef(pc + vec2(float(x) - 1.5, float(y) - 1.5));
        }
    }
    R0 = vec4(refv[0], refv[1], refv[2], refv[3]);
    R1 = vec4(refv[4], refv[5], refv[6], refv[7]);
    R2 = vec4(refv[8], refv[9], refv[10], refv[11]);
    R3 = vec4(refv[12], refv[13], refv[14], refv[15]);

    vec2 pred = vec2(0.0);
#if PRED
    vec2 cp = floor(pc * 0.5) + 0.5;
    pred = coarseAt(cp);
#endif

    // Zero first: strict < keeps it on ties.
    float s0 = sadAt(pc);
    gBest = vec2(0.0);
    gRaw = s0;
    gCost = s0 + penalty(pc, vec2(0.0), pred, 1.0);
#if !defined(NPU) && !defined(GL_ES)
    // Costs are nonnegative and ties keep zero. An exact zero-cost
    // match also skips subpixel refinement. Hybrid seeds can override it.
    if (gCost == 0.0) {
        gl_FragColor = encodeFlow(gBest);
        return;
    }
#endif
#if defined(NPU) && !PRED
    sCost = OUTSIDE * 2.0;
    sRaw = 0.0;
    sBest = vec2(0.0);
    aBest = vec2(0.0);
    aRaw = s0;
    aSec = OUTSIDE * 2.0;
#endif

    // Integer window around the rounded predictor. All candidate patches
    // share one lattice of texel corners, fetched once.
    vec2 base = floor(pred + 0.5);
    // BEGIN fine lattice
    float cells[CELLS * CELLS];
    for (int jj = 0; jj < CELLS; jj++) {
        for (int ii = 0; ii < CELLS; ii++) {
            cells[jj * CELLS + ii] = lumTgt(pc + base + vec2(float(ii - RADIUS) - 1.5, float(jj - RADIUS) - 1.5));
        }
    }
    // END fine lattice
    // BEGIN fine scores
    for (int j = 0; j < SPAN; j++) {
        for (int i = 0; i < SPAN; i++) {
            float s = 0.0;
            for (int y = 0; y < 4; y++) {
                for (int x = 0; x < 4; x++) {
                    s += abs(cells[(j + y) * CELLS + i + x] - refv[y * 4 + x]);
                }
            }
            vec2 v = base + vec2(float(i - RADIUS), float(j - RADIUS));
            consider(v, s, s + penalty(pc, v, pred, 1.0));
        }
    }
    // END fine scores

#if defined(NPU) && !PRED
    // Hybrid: second integer window around the rounded seed, scored like
    // the first (pred is zero here).
    vec2 nbase = floor(npuAt(pc) + 0.5);
#ifdef SEED_LATTICE
    // Vulkan only (SEED_LATTICE_DEFINE): the 25 candidate patches share one
    // 8x8 lattice of texel corners, fetched once at the coordinates sadAt
    // would use (all sums are exact half-integers). The raw texel is kept and
    // each SAD is sadAt's expression on it, so every score is unchanged.
    float nraw[64];
    for (int jj = 0; jj < 8; jj++) {
        for (int ii = 0; ii < 8; ii++) {
            nraw[jj * 8 + ii] = texture2D(u_tgt, (pc + nbase + vec2(float(ii) - 3.5, float(jj) - 3.5)) * u_inv).r;
        }
    }
    for (int j = -2; j <= 2; j++) {
        for (int i = -2; i <= 2; i++) {
            vec2 v = nbase + vec2(float(i), float(j));
            int o = (j + 2) * 8 + i + 2;
            vec4 d = abs(vec4(nraw[o] * 255.0, nraw[o + 1] * 255.0, nraw[o + 2] * 255.0, nraw[o + 3] * 255.0) - R0)
                   + abs(vec4(nraw[o + 8] * 255.0, nraw[o + 9] * 255.0, nraw[o + 10] * 255.0, nraw[o + 11] * 255.0) - R1)
                   + abs(vec4(nraw[o + 16] * 255.0, nraw[o + 17] * 255.0, nraw[o + 18] * 255.0, nraw[o + 19] * 255.0) - R2)
                   + abs(vec4(nraw[o + 24] * 255.0, nraw[o + 25] * 255.0, nraw[o + 26] * 255.0, nraw[o + 27] * 255.0) - R3);
            float s = dot(d, vec4(1.0));
            if (abs(i) <= 1 && abs(j) <= 1) {
                considerSeed(v, s, s + penalty(pc, v, pred, 1.0));
            } else {
                consider(v, s, s + penalty(pc, v, pred, 1.0));
            }
        }
    }
#else
    for (int j = -2; j <= 2; j++) {
        for (int i = -2; i <= 2; i++) {
            vec2 v = nbase + vec2(float(i), float(j));
            float s = sadAt(pc + v);
            if (abs(i) <= 1 && abs(j) <= 1) {
                considerSeed(v, s, s + penalty(pc, v, pred, 1.0));
            } else {
                consider(v, s, s + penalty(pc, v, pred, 1.0));
            }
        }
    }
#endif
    seedOutside(pc);
#endif

#if PRED
    // Neighbouring coarse vectors help at motion boundaries.
    // BEGIN fine neighbours
    vec2 n = coarseAt(cp + vec2(-1.0, 0.0));
    float sn = sadAt(pc + n);
    consider(n, sn, sn + penalty(pc, n, pred, 0.25));
    n = coarseAt(cp + vec2(1.0, 0.0));
    sn = sadAt(pc + n);
    consider(n, sn, sn + penalty(pc, n, pred, 0.25));
    n = coarseAt(cp + vec2(0.0, -1.0));
    sn = sadAt(pc + n);
    consider(n, sn, sn + penalty(pc, n, pred, 0.25));
    n = coarseAt(cp + vec2(0.0, 1.0));
    sn = sadAt(pc + n);
    consider(n, sn, sn + penalty(pc, n, pred, 0.25));
    // END fine neighbours
#ifdef NPU
    // Hybrid: the seed vector, scored like a neighbouring coarse vector.
    n = npuAt(pc);
    sn = sadAt(pc + n);
    consider(n, sn, sn + penalty(pc, n, pred, 0.25));
    seedOutside(pc);
#endif
#endif

#if defined(NPU) && !PRED
    // Coarsest level only: the period choice is made here; finer levels
    // refine around it.
    vec2 seedGap = abs(gBest - sBest);
    bool ambiguous = aSec <= aRaw * (1.0 + AMBIG_REL);
    if (gCost < OUTSIDE && ambiguous && max(seedGap.x, seedGap.y) > 1.5
            && sCost <= gCost + SEED_MARGIN + SEED_MARGIN_REL * gRaw) {
        gBest = sBest;
        gCost = sCost;
        gRaw = sRaw;
    }
#endif

    // Parabolic sub-texel fit. Skipped for exact matches and flat minima, so
    // static content stays exactly zero.
    vec2 best = gBest;
    if (gRaw > 0.0 && gCost < OUTSIDE) {
        // BEGIN fine fit
        float sl = sadAt(pc + best + vec2(-1.0, 0.0));
        float sr = sadAt(pc + best + vec2(1.0, 0.0));
        float sd = sadAt(pc + best + vec2(0.0, -1.0));
        float su = sadAt(pc + best + vec2(0.0, 1.0));
        // END fine fit
        float cx = sl + sr - 2.0 * gRaw;
        float cy = sd + su - 2.0 * gRaw;
        vec2 f = vec2(0.0);
        if (cx > 2.0 && min(sl, sr) >= gRaw) {
            f.x = clamp(0.5 * (sl - sr) / cx, -0.5, 0.5);
        }
        if (cy > 2.0 && min(sd, su) >= gRaw) {
            f.y = clamp(0.5 * (sd - su) / cy, -0.5, 0.5);
        }
        best += f * step(0.0625, abs(f));
    }
    gl_FragColor = encodeFlow(best);
}
"#;

/// Vulkan only: component-wise median of the 3x3 coarser flow
/// vectors (the sampler clamps at the edges, 19-exchange median-of-9 network),
/// once per coarse texel instead of once per finer-level candidate. The target
/// is the coarser level padded by one texel per side: texel i holds the median
/// around coarse position i - 1, so neighbour candidates one texel outside the
/// level read the same value as when the median was computed in place. The
/// 1/64 flow encoding round-trips exactly.
#[allow(dead_code)]
pub const FLOW_MEDIAN_SHADER: &str = r#"
uniform sampler2D u_prev;
uniform vec2 u_prev_inv;

void sort2(inout vec2 a, inout vec2 b) {
    vec2 lo = min(a, b);
    b = max(a, b);
    a = lo;
}

void main() {
    vec2 cp = floor(gl_FragCoord.xy) - 0.5;
    vec2 p[9];
    for (int j = 0; j < 3; j++) {
        for (int i = 0; i < 3; i++) {
            p[j * 3 + i] = decodeFlow(texture2D(u_prev, (cp + vec2(float(i - 1), float(j - 1))) * u_prev_inv));
        }
    }
    sort2(p[1], p[2]); sort2(p[4], p[5]); sort2(p[7], p[8]);
    sort2(p[0], p[1]); sort2(p[3], p[4]); sort2(p[6], p[7]);
    sort2(p[1], p[2]); sort2(p[4], p[5]); sort2(p[7], p[8]);
    sort2(p[0], p[3]); sort2(p[5], p[8]); sort2(p[4], p[7]);
    sort2(p[3], p[6]); sort2(p[1], p[4]); sort2(p[2], p[5]);
    sort2(p[4], p[7]); sort2(p[4], p[2]); sort2(p[6], p[4]);
    sort2(p[4], p[2]);
    gl_FragColor = encodeFlow(p[4]);
}
"#;

/// 1x1 scene-cut flag from motion-compensated full-colour residuals on a 16x16 grid.
/// Chroma is essential: unrelated scenes can have identical luma.
pub const CUT_SHADER: &str = r#"
#define GRID 16
uniform sampler2D u_flow;
uniform sampler2D u_la;
uniform sampler2D u_lb;
uniform vec2 u_size;
uniform vec2 u_inv;

vec2 gridPoint(int i, int j) {
    return floor((vec2(float(i), float(j)) + 0.5) * u_size / float(GRID)) + 0.5;
}
vec3 residual(vec2 p) {
    vec2 q = p + decodeFlow(texture2D(u_flow, p * u_inv));
    return (texture2D(u_la, p * u_inv).rgb - texture2D(u_lb, q * u_inv).rgb) * 255.0;
}

// Mean symmetric KL divergence of 32-bin luma histograms over 3x3 regions of a 64x64 sample
// grid: x unwarped, y with B sampled at the forward flow. Catches cuts between dark shots of
// similar colour, where motion matching finds similar pixels in the other shot and the global
// histogram barely moves. The warped value keeps large real motion from reading as a cut.
int lumaBin(vec4 c) {
    return int(clamp(floor(dot(c.rgb * 255.0, vec3(0.299, 0.587, 0.114)) / 8.0), 0.0, 31.0));
}
vec2 regionalDivergence() {
    vec2 total = vec2(0.0);
    for (int r = 0; r < 9; r++) {
        float hA[32];
        float hB[32];
        float hW[32];
        for (int k = 0; k < 32; k++) { hA[k] = 1.0; hB[k] = 1.0; hW[k] = 1.0; }
        int x0 = (r - (r / 3) * 3) * 64 / 3;
        int x1 = (r - (r / 3) * 3 + 1) * 64 / 3;
        int y0 = (r / 3) * 64 / 3;
        int y1 = (r / 3 + 1) * 64 / 3;
        float n = 32.0;
        for (int jj = 0; jj < 22; jj++) {
            for (int ii = 0; ii < 22; ii++) {
                int i = x0 + ii;
                int j = y0 + jj;
                if (i < x1 && j < y1) {
                    vec2 p = floor((vec2(float(i), float(j)) + 0.5) * u_size / 64.0) + 0.5;
                    hA[lumaBin(texture2D(u_la, p * u_inv))] += 1.0;
                    hB[lumaBin(texture2D(u_lb, p * u_inv))] += 1.0;
                    vec2 q = p + decodeFlow(texture2D(u_flow, p * u_inv));
                    hW[lumaBin(texture2D(u_lb, q * u_inv))] += 1.0;
                    n += 1.0;
                }
            }
        }
        for (int k = 0; k < 32; k++) {
            total += vec2((hA[k] - hB[k]) * log(hA[k] / hB[k]), (hA[k] - hW[k]) * log(hA[k] / hW[k])) / n;
        }
    }
    return total / 9.0;
}
#ifdef WORKGROUP
// Vulkan only (`WORKGROUP_DEFINE`: all 64 invocations of the one 8x8 group): the
// group fetches the samples and counts the regional histograms, whose integer
// counts do not depend on the order; invocation 0 then runs the float sums of
// the serial `main` below in the same order on the stored texels, so the flag
// is bit-identical. A change to the serial `main` must be made here too.
shared vec3 cutA[256];
shared vec3 cutB[256];
shared vec3 cutRawB[256];
// 9 regions x (A, B, B warped) x 32 luma bins.
shared uint cutRegion[864];

int regionStart(int c) { return c * 64 / 3; }
int regionOf(int x) { return x < regionStart(1) ? 0 : (x < regionStart(2) ? 1 : 2); }
void main() {
    uint id = gl_LocalInvocationIndex;
    for (uint k = id; k < 864u; k += 64u) { cutRegion[k] = 0u; }
    for (uint k = id; k < 256u; k += 64u) {
        vec2 p = gridPoint(int(k) % GRID, int(k) / GRID);
        vec2 q = p + decodeFlow(texture2D(u_flow, p * u_inv));
        cutA[k] = texture2D(u_la, p * u_inv).rgb;
        cutB[k] = texture2D(u_lb, q * u_inv).rgb;
        cutRawB[k] = texture2D(u_lb, p * u_inv).rgb;
    }
    memoryBarrierShared();
    barrier();
    int j = int(id);
    for (int i = 0; i < 64; i++) {
        uint base = uint((regionOf(j) * 3 + regionOf(i)) * 96);
        vec2 p = floor((vec2(float(i), float(j)) + 0.5) * u_size / 64.0) + 0.5;
        atomicAdd(cutRegion[base + uint(lumaBin(texture2D(u_la, p * u_inv)))], 1u);
        atomicAdd(cutRegion[base + 32u + uint(lumaBin(texture2D(u_lb, p * u_inv)))], 1u);
        vec2 q = p + decodeFlow(texture2D(u_flow, p * u_inv));
        atomicAdd(cutRegion[base + 64u + uint(lumaBin(texture2D(u_lb, q * u_inv)))], 1u);
    }
    memoryBarrierShared();
    barrier();
    if (id != 0u) { return; }

    vec3 mean = vec3(0.0);
    float histogramA[48];
    float histogramB[48];
    for (int k = 0; k < 48; k++) { histogramA[k] = 0.0; histogramB[k] = 0.0; }
    for (int k = 0; k < GRID * GRID; k++) {
        vec3 a = cutA[k] * 255.0;
        vec3 b = cutB[k] * 255.0;
        mean += a - b;
        vec3 rawB = cutRawB[k] * 255.0;
        ivec3 ia = ivec3(clamp(floor(a / 16.0), 0.0, 15.0));
        ivec3 ib = ivec3(clamp(floor(rawB / 16.0), 0.0, 15.0));
        histogramA[ia.r] += 1.0; histogramA[16 + ia.g] += 1.0; histogramA[32 + ia.b] += 1.0;
        histogramB[ib.r] += 1.0; histogramB[16 + ib.g] += 1.0; histogramB[32 + ib.b] += 1.0;
    }
    mean /= float(GRID * GRID);
    float bad = 0.0;
    for (int k = 0; k < GRID * GRID; k++) {
        vec3 d = abs((cutA[k] - cutB[k]) * 255.0 - mean);
        if (dot(d, vec3(1.0 / 3.0)) > 24.0) { bad += 1.0; }
    }
    vec3 change = abs(mean);
    float count = float(GRID * GRID);
    vec2 total = vec2(0.0);
    for (int r = 0; r < 9; r++) {
        int c = r - (r / 3) * 3;
        float n = 32.0 + float((regionStart(c + 1) - regionStart(c)) * (regionStart(r / 3 + 1) - regionStart(r / 3)));
        for (int k = 0; k < 32; k++) {
            float hA = 1.0 + float(cutRegion[r * 96 + k]);
            float hB = 1.0 + float(cutRegion[r * 96 + 32 + k]);
            float hW = 1.0 + float(cutRegion[r * 96 + 64 + k]);
            total += vec2((hA - hB) * log(hA / hB), (hA - hW) * log(hA / hW)) / n;
        }
    }
    vec2 divergence = total / 9.0;
    float histogramDifference = 0.0;
    for (int k = 0; k < 48; k++) { histogramDifference += abs(histogramA[k] - histogramB[k]); }
    bool distributionChanged = histogramDifference > 0.20 * 6.0 * count;
    float cut = (distributionChanged || bad > 0.6 * count || max(change.r, max(change.g, change.b)) > 40.0
                 || (divergence.x > 0.25 && divergence.y > 0.15)) ? 1.0 : 0.0;
    gl_FragColor = vec4(cut, cut, cut, 1.0);
}
#else
void main() {
    vec3 mean = vec3(0.0);
    float histogramA[48];
    float histogramB[48];
    for (int k = 0; k < 48; k++) { histogramA[k] = 0.0; histogramB[k] = 0.0; }
    for (int j = 0; j < GRID; j++) {
        for (int i = 0; i < GRID; i++) {
            vec2 p = gridPoint(i, j);
            vec2 q = p + decodeFlow(texture2D(u_flow, p * u_inv));
            vec3 a = texture2D(u_la, p * u_inv).rgb * 255.0;
            vec3 b = texture2D(u_lb, q * u_inv).rgb * 255.0;
            mean += a - b;
            // Unwarped colour distribution is insensitive to where motion
            // matching happens to find similar dark pixels in another shot.
            vec3 rawB = texture2D(u_lb, p * u_inv).rgb * 255.0;
            ivec3 ia = ivec3(clamp(floor(a / 16.0), 0.0, 15.0));
            ivec3 ib = ivec3(clamp(floor(rawB / 16.0), 0.0, 15.0));
            histogramA[ia.r] += 1.0; histogramA[16 + ia.g] += 1.0; histogramA[32 + ia.b] += 1.0;
            histogramB[ib.r] += 1.0; histogramB[16 + ib.g] += 1.0; histogramB[32 + ib.b] += 1.0;
        }
    }
    mean /= float(GRID * GRID);
    float bad = 0.0;
    for (int j = 0; j < GRID; j++) {
        for (int i = 0; i < GRID; i++) {
            vec3 d = abs(residual(gridPoint(i, j)) - mean);
            if (dot(d, vec3(1.0 / 3.0)) > 24.0) { bad += 1.0; }
        }
    }
    vec3 change = abs(mean);
    float count = float(GRID * GRID);
    vec2 divergence = regionalDivergence();
    float histogramDifference = 0.0;
    for (int k = 0; k < 48; k++) { histogramDifference += abs(histogramA[k] - histogramB[k]); }
    // RGB total-variation distance averaged over channels, range 0..1.
    bool distributionChanged = histogramDifference > 0.20 * 6.0 * count;
    float cut = (distributionChanged || bad > 0.6 * count || max(change.r, max(change.g, change.b)) > 40.0
                 || (divergence.x > 0.25 && divergence.y > 0.15)) ? 1.0 : 0.0;
    gl_FragColor = vec4(cut, cut, cut, 1.0);
}
#endif
"#;

/// Vulkan builds of a 1x1 pass whose one 8x8 group shares the work
/// ([`CUT_SHADER`], [`NPU_FLAG_SUM_SHADER`]); see `build.rs`.
#[allow(dead_code)]
pub const WORKGROUP_DEFINE: &str = "#define WORKGROUP\n";
/// Vulkan builds of a pass whose 8x8 groups share loads through shared
/// memory: every invocation of a group runs `main` (barriers allowed) and
/// only those inside the output store; see `build.rs`. Part of the defines
/// below.
#[allow(dead_code)]
pub const COOPERATIVE_DEFINE: &str = "#define COOPERATIVE\n";
/// Added to the Vulkan [`NPU_FB_CONF_SHADER`] variants: each
/// group computes the inconsistency and erosion of its halo once
/// (`CONF_SHARED`); the output is byte-identical to the serial form.
#[allow(dead_code)]
pub const CONF_SHARED_DEFINES: &str = "#define COOPERATIVE\n#define CONF_SHARED\n";
/// Added to the Vulkan [`WARP_SHADER`] defines: each group
/// fetches its at most 4x4 mid texels once (`MID_SHARED`); byte-identical.
/// The GLES backend keeps the per-pixel fetches.
#[allow(dead_code)]
pub const MID_SHARED_DEFINES: &str = "#define COOPERATIVE\n#define MID_SHARED\n";
/// Vulkan hybrid analysis: the level-0 forward [`FLOW_SHADER`]
/// pass (fine defines) runs only for the texels [`CUT_SHADER`] reads, its
/// 64x64 sample grid and its 16x16 grid; see `build.rs`. Each texel is the
/// dense pass's value; the rest of the level is left stale.
#[allow(dead_code)]
pub const CUT_POINTS_DEFINE: &str = "#define CUT_POINTS\n";
/// Added to the Vulkan coarsest-level hybrid [`FLOW_SHADER`] variants:
/// the 5x5 seed window fetches its 8x8 target lattice once instead
/// of 16 texels per candidate (`SEED_LATTICE`); byte-identical.
#[allow(dead_code)]
pub const SEED_LATTICE_DEFINE: &str = "#define SEED_LATTICE\n";

/// Quarter-resolution vector and occlusion weight for output time `u_t`.
pub const MID_SHADER: &str = r#"
uniform sampler2D u_f;
uniform sampler2D u_g;
uniform sampler2D u_la;
uniform sampler2D u_lb;
uniform vec2 u_size;
uniform vec2 u_inv;
uniform float u_t;

const float KC = 8.0;
const float KZ = 0.5;
const float TAU = 0.75;

vec2 gBest;
vec2 gA;
vec2 gB;
float gCost;
float gEa;
float gEb;

// Manual bilinear interpolation of a packed (NEAREST) flow texture.
vec2 flowAt(sampler2D s, vec2 p) {
    vec2 q = clamp(p, vec2(0.5), u_size - 0.5) - 0.5;
    vec2 i = floor(q);
    vec2 f = q - i;
    vec2 v00 = decodeFlow(texture2D(s, (i + 0.5) * u_inv));
    vec2 v10 = decodeFlow(texture2D(s, (i + vec2(1.5, 0.5)) * u_inv));
    vec2 v01 = decodeFlow(texture2D(s, (i + vec2(0.5, 1.5)) * u_inv));
    vec2 v11 = decodeFlow(texture2D(s, (i + 1.5) * u_inv));
    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

float lumA(vec2 p) { return texture2D(u_la, p * u_inv).r * 255.0; }
float lumB(vec2 p) { return texture2D(u_lb, p * u_inv).r * 255.0; }

float photo(vec2 a, vec2 b) {
    float s = abs(lumA(a) - lumB(b));
    s += abs(lumA(a + vec2(1.0, 0.0)) - lumB(b + vec2(1.0, 0.0)));
    s += abs(lumA(a - vec2(1.0, 0.0)) - lumB(b - vec2(1.0, 0.0)));
    s += abs(lumA(a + vec2(0.0, 1.0)) - lumB(b + vec2(0.0, 1.0)));
    s += abs(lumA(a - vec2(0.0, 1.0)) - lumB(b - vec2(0.0, 1.0)));
    return s * 0.2;
}

float inside(vec2 p) {
    return (p.x >= 0.0 && p.y >= 0.0 && p.x <= u_size.x && p.y <= u_size.y) ? 1.0 : 0.0;
}

// v is the A-to-B displacement of the block passing through q at time t;
// fa / fb are flowAt(u_f, a) / flowAt(u_g, b) at its endpoints a / b.
void tryVecAt(vec2 q, vec2 v, vec2 fa, vec2 fb) {
    vec2 a = q - u_t * v;
    vec2 b = q + (1.0 - u_t) * v;
    vec2 da = abs(fa - v);
    vec2 db = abs(fb + v);
    float ea = da.x + da.y;
    float eb = db.x + db.y;
    vec2 av = abs(v);
    float c = photo(a, b) + KC * min(ea, eb) + KZ * (av.x + av.y);
    if (c < gCost) {
        gCost = c;
        gBest = v;
        gA = a;
        gB = b;
        gEa = ea;
        gEb = eb;
    }
}

void tryVec(vec2 q, vec2 v) {
    tryVecAt(q, v, flowAt(u_f, q - u_t * v), flowAt(u_g, q + (1.0 - u_t) * v));
}

void main() {
    vec2 q = floor(gl_FragCoord.xy) + 0.5;
    gCost = 1e9;
    gBest = vec2(0.0);
    gA = q;
    gB = q;
    gEa = 0.0;
    gEb = 0.0;
    // The zero vector's endpoints are q itself (q - t * 0 == q), so its
    // samples are the first two candidates.
    vec2 fq = flowAt(u_f, q);
    vec2 gq = flowAt(u_g, q);
    tryVecAt(q, vec2(0.0), fq, gq);
    vec2 c0 = fq;
    vec2 c1 = -gq;
    tryVec(q, c0);
    tryVec(q, c1);
    tryVec(q, flowAt(u_f, q - u_t * c0));
    tryVec(q, -flowAt(u_g, q + (1.0 - u_t) * c1));
    // An endpoint whose own flow disagrees is treated as occluded there.
    float ca = inside(gA) / (1.0 + gEa * gEa / (TAU * TAU));
    float cb = inside(gB) / (1.0 + gEb * gEb / (TAU * TAU));
    float wa = (1.0 - u_t) * (ca + 0.001);
    float wb = u_t * (cb + 0.001);
    gl_FragColor = encodeMid(gBest, wb / (wa + wb));
}
"#;

/// Full-resolution bidirectional warp of the two owned sources.
pub const WARP_SHADER: &str = r#"
uniform sampler2D u_mid;
uniform sampler2D u_a;
uniform sampler2D u_b;
uniform sampler2D u_cut;
uniform vec2 u_size;
uniform vec2 u_inv;
uniform vec2 u_qsize;
uniform vec2 u_qinv;
uniform float u_t;

vec3 midAt(vec2 p) { return decodeMid(texture2D(u_mid, p * u_qinv)); }

#ifdef MID_SHARED
// Vulkan only (MID_SHARED_DEFINES, every invocation runs; see build.rs): the
// group's pixels read at most 4x4 mid texels from o, the index i of its first
// pixel (i is non-decreasing in x and grows by at most 2 over 7 pixels).
// The raw texels are fetched once at the coordinates midAt would use (o + t
// + 0.5 equals i + 0.5 / i + 1.5 exactly) and decoded by each pixel.
shared vec4 midTile[16];
#endif

// Full-resolution sources use NEAREST sampling. Interpolate explicitly in
// pixel coordinates so an exact texel centre stays exact at odd dimensions.
vec4 sourceAt(sampler2D source, vec2 pixel) {
    vec2 q = clamp(pixel, vec2(0.5), u_size - 0.5) - 0.5;
    vec2 base = floor(q);
    vec2 f = q - base;
    vec4 a = texture2D(source, (base + 0.5) * u_inv);
    vec4 b = texture2D(source, (base + vec2(1.5, 0.5)) * u_inv);
    vec4 c = texture2D(source, (base + vec2(0.5, 1.5)) * u_inv);
    vec4 d = texture2D(source, (base + 1.5) * u_inv);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// Select coherent motion at full-resolution boundaries instead of averaging
// foreground/background vectors into a displacement belonging to neither.
// Also returns the two source samples at the candidate's positions: the
// output reuses the selected candidate's samples (same expressions as the
// output positions below) instead of fetching them again.
float warpCost(vec2 x, vec3 candidate, vec3 smoothMotion, out vec4 sa, out vec4 sb) {
    vec2 d = candidate.xy * 4.0;
    vec2 pa = clamp(x - u_t * d, vec2(0.5), u_size - 0.5);
    vec2 pb = clamp(x + (1.0 - u_t) * d, vec2(0.5), u_size - 0.5);
    sa = sourceAt(u_a, pa);
    sb = sourceAt(u_b, pb);
    vec3 delta = abs(sa.rgb - sb.rgb);
    return dot(delta, vec3(0.33333333)) + 0.003 * dot(abs(candidate.xy - smoothMotion.xy), vec2(1.0));
}

void main() {
    vec2 x = gl_FragCoord.xy;
    vec2 q = clamp(x * 0.25, vec2(0.5), u_qsize - 0.5) - 0.5;
    vec2 i = floor(q);
    vec2 f = q - i;
#ifdef MID_SHARED
    vec2 o = floor(clamp((vec2(gl_WorkGroupID.xy * 8u) + 0.5) * 0.25, vec2(0.5), u_qsize - 0.5) - 0.5);
    uint lid = gl_LocalInvocationIndex;
    if (lid < 16u) {
        midTile[lid] = texture2D(u_mid, (o + vec2(float(lid % 4u), float(lid / 4u)) + 0.5) * u_qinv);
    }
    memoryBarrierShared();
    barrier();
    ivec2 t = ivec2(i - o);
    int t00 = t.y * 4 + t.x;
    vec3 m00 = decodeMid(midTile[t00]);
    vec3 m10 = decodeMid(midTile[t00 + 1]);
    vec3 m01 = decodeMid(midTile[t00 + 4]);
    vec3 m11 = decodeMid(midTile[t00 + 5]);
#else
    vec3 m00 = midAt(i + 0.5);
    vec3 m10 = midAt(i + vec2(1.5, 0.5));
    vec3 m01 = midAt(i + vec2(0.5, 1.5));
    vec3 m11 = midAt(i + 1.5);
#endif
    vec3 smoothMotion = mix(mix(m00, m10, f.x), mix(m01, m11, f.x), f.y);
    // The cost depends on a candidate's xy only. A candidate whose xy equals
    // an earlier one's has that earlier cost, which is already >= best, so
    // the strict `<` never selects it: skipping it keeps the same winner.
    vec4 bestA;
    vec4 bestB;
    vec4 sa;
    vec4 sb;
    vec3 m = smoothMotion;
    float best = warpCost(x, m, smoothMotion, bestA, bestB);
    float cost;
    if (m00.xy != smoothMotion.xy) {
        cost = warpCost(x, m00, smoothMotion, sa, sb);
        if (cost < best) { best = cost; m = m00; bestA = sa; bestB = sb; }
    }
    if (m10.xy != smoothMotion.xy && m10.xy != m00.xy) {
        cost = warpCost(x, m10, smoothMotion, sa, sb);
        if (cost < best) { best = cost; m = m10; bestA = sa; bestB = sb; }
    }
    if (m01.xy != smoothMotion.xy && m01.xy != m00.xy && m01.xy != m10.xy) {
        cost = warpCost(x, m01, smoothMotion, sa, sb);
        if (cost < best) { best = cost; m = m01; bestA = sa; bestB = sb; }
    }
    if (m11.xy != smoothMotion.xy && m11.xy != m00.xy && m11.xy != m10.xy && m11.xy != m01.xy) {
        cost = warpCost(x, m11, smoothMotion, sa, sb);
#ifdef FALLBACK
        if (cost < best) { best = cost; m = m11; bestA = sa; bestB = sb; }
#else
        if (cost < best) { m = m11; bestA = sa; bestB = sb; }
#endif
    }
    float w = m.z;
#ifdef FALLBACK
    // No vector matches the two sources here: fade toward the nearer source
    // at zero motion instead of warping (smoothstep over [c, 2c]).
    float k = smoothstep(FALLBACK_COST, 2.0 * FALLBACK_COST, best);
    vec2 near = clamp(x, vec2(0.5), u_size - 0.5);
#endif
    if (texture2D(u_cut, vec2(0.5)).r > 0.5) {
        vec2 d = vec2(0.0);
        w = u_t > 0.5 ? 1.0 : 0.0;
#ifdef FALLBACK
        k = 0.0;
#endif
        vec2 pa = clamp(x - u_t * d, vec2(0.5), u_size - 0.5);
        vec2 pb = clamp(x + (1.0 - u_t) * d, vec2(0.5), u_size - 0.5);
        bestA = sourceAt(u_a, pa);
        bestB = sourceAt(u_b, pb);
    }
    gl_FragColor = mix(bestA, bestB, w);
#ifdef FALLBACK
    // k is 0 for most pixels: skip the still-source fetch there.
    if (k > 0.0) {
        gl_FragColor = mix(gl_FragColor, u_t > 0.5 ? sourceAt(u_b, near) : sourceAt(u_a, near), k);
    }
#endif
}
"#;

// ---------------------------------------------------------------------------
// Optional learned (NPU) synthesis. Vulkan-only: `build.rs` compiles these to
// SPIR-V; the GLES backend never compiles them (they use GLSL 450 builtins
// such as `unpackHalf2x16` after the text translation).
//
// Pixel-centre convention (both shaders): full-resolution texel i has centre
// i + 0.5; network texel n has centre n + 0.5; content occupies network texels
// [0, u_content) from row 0 (raw GL/Vulkan row 0) and the rest is zero padding.
// A full-resolution position x maps to network position x * content / full,
// so centres map to centres under the same half-pixel rule in both directions.

/// Area-filtered resize of one owned full-resolution source into the
/// top-left `u_content` texels of a network-sized RGBA8 image. Up to 8x8
/// explicit-bilinear taps evenly cover each output texel's source footprint;
/// at a 1:1 ratio the single tap lands on the exact source texel centre.
#[allow(dead_code)]
pub const NPU_RESIZE_SHADER: &str = r#"
uniform sampler2D u_src;
uniform vec2 u_size;
uniform vec2 u_inv;
uniform vec2 u_content;

// Identical to sourceAt in WARP_SHADER, except that a tap on a texel centre
// (f == 0, every tap of an integer scale such as 3840 -> 768) reads only that
// texel: mix(x, y, 0.0) == x, so the result is the same.
vec4 sourceAt(sampler2D source, vec2 pixel) {
    vec2 q = clamp(pixel, vec2(0.5), u_size - 0.5) - 0.5;
    vec2 base = floor(q);
    vec2 f = q - base;
    vec4 a = texture2D(source, (base + 0.5) * u_inv);
    if (f.x == 0.0 && f.y == 0.0) {
        return a;
    }
    vec4 b = texture2D(source, (base + vec2(1.5, 0.5)) * u_inv);
    vec4 c = texture2D(source, (base + vec2(0.5, 1.5)) * u_inv);
    vec4 d = texture2D(source, (base + 1.5) * u_inv);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

void main() {
    vec2 n = floor(gl_FragCoord.xy);
    if (n.x >= u_content.x || n.y >= u_content.y) {
        gl_FragColor = vec4(0.0);
    } else {
        vec2 s = u_size / u_content;
        vec2 taps = clamp(ceil(s - 0.0001), vec2(1.0), vec2(8.0));
        vec2 pitch = s / taps;
        vec4 sum = vec4(0.0);
        for (int j = 0; j < 8; j++) {
            if (float(j) >= taps.y) { break; }
            for (int i = 0; i < 8; i++) {
                if (float(i) >= taps.x) { break; }
                sum += sourceAt(u_src, n * s + (vec2(float(i), float(j)) + 0.5) * pitch);
            }
        }
        gl_FragColor = sum / (taps.x * taps.y);
    }
}
"#;

/// Hybrid seed: the learned t = 0.5 fields of a pair as a forward A -> B
/// field on the level-0 grid (one texel per 4x4 full-resolution box),
/// `encodeFlow` in level-0 texels. `u_flow_a` / `u_flow_b` are the
/// `NPU_WARP_SHADER` fields; the forward vector is `flow_b - flow_a` at the
/// network position of the box centre, in network pixels scaled by
/// full / content per axis and divided by 4.
#[allow(dead_code)]
pub const NPU_SEED_SHADER: &str = r#"
uniform sampler2D u_flow_a;
uniform sampler2D u_flow_b;
uniform vec2 u_full;
uniform vec2 u_content;
uniform vec2 u_ninv;

// Identical to halfPair in NPU_WARP_SHADER.
vec2 halfPair(sampler2D s, vec2 c) {
    uvec4 b = uvec4(floor(texture2D(s, c * u_ninv) * 255.0 + 0.5));
    return unpackHalf2x16(b.r | (b.g << 8u) | (b.b << 16u) | (b.a << 24u));
}

// Identical to pairAt in NPU_WARP_SHADER.
vec2 pairAt(sampler2D s, vec2 p) {
    vec2 q = clamp(p, vec2(0.5), u_content - 0.5) - 0.5;
    vec2 i = floor(q);
    vec2 f = q - i;
    vec2 j = min(i + 1.0, u_content - 1.0);
    vec2 v00 = halfPair(s, i + 0.5);
    vec2 v10 = halfPair(s, vec2(j.x, i.y) + 0.5);
    vec2 v01 = halfPair(s, vec2(i.x, j.y) + 0.5);
    vec2 v11 = halfPair(s, j + 0.5);
    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

void main() {
    vec2 n = gl_FragCoord.xy * 4.0 * (u_content / u_full);
    vec2 v = (pairAt(u_flow_b, n) - pairAt(u_flow_a, n)) * (u_full / u_content) * 0.25;
    gl_FragColor = encodeFlow(v);
}
"#;

/// Full-resolution synthesis from learned per-source flows and visibility.
/// `u_flow_a` / `u_flow_b` hold, per network texel, the displacement (in
/// network pixels) at which source A / B is sampled for output time `u_t`
/// (already conditioned on the time by the model: never scaled by `u_t`
/// again). `u_mask` holds the weight of A. Each RGBA8 texel stores two IEEE
/// half floats little-endian (x in bytes 0-1, y in bytes 2-3; the mask uses
/// bytes 0-1). Four NEAREST neighbours are decoded and the decoded values
/// interpolated; packed bytes are never filtered. The scene-cut flag keeps
/// the nearest-original choice of `WARP_SHADER` (a tie takes A).
///
/// With `BLEND` ([`NPU_BLEND_DEFINES`]) the shader also reads the Vulkan warp
/// output of the same phase (`u_gpu`) and the pair's confidence field
/// (`u_conf`, [`NPU_FB_CONF_SHADER`], LINEAR) and the Vulkan mid field
/// (`u_mid`), and writes `mix(gpu, learned, w)`: `w = smoothstep(0.25, 0.5,
/// r)`, `r` the maximum of the bilinear weight at `x`, at the learned A
/// source `x + flow_a` and at the Vulkan A source `x - t v` (with `BLEND_B`
/// also at `x + flow_b`). Never used on cut pairs: the variant has no cut
/// sampler. On a cut it keeps the
/// Vulkan output.
#[allow(dead_code)]
pub const NPU_WARP_SHADER: &str = r#"
uniform sampler2D u_a;
uniform sampler2D u_b;
uniform sampler2D u_flow_a;
uniform sampler2D u_flow_b;
uniform sampler2D u_mask;
#ifndef BLEND
uniform sampler2D u_cut;
#endif
#ifdef BLEND
uniform sampler2D u_gpu;
uniform sampler2D u_conf;
uniform sampler2D u_mid;
#endif
uniform vec2 u_size;
uniform vec2 u_inv;
uniform vec2 u_content;
uniform vec2 u_ninv;
uniform float u_t;

// Identical to sourceAt in WARP_SHADER.
vec4 sourceAt(sampler2D source, vec2 pixel) {
    vec2 q = clamp(pixel, vec2(0.5), u_size - 0.5) - 0.5;
    vec2 base = floor(q);
    vec2 f = q - base;
    vec4 a = texture2D(source, (base + 0.5) * u_inv);
    vec4 b = texture2D(source, (base + vec2(1.5, 0.5)) * u_inv);
    vec4 c = texture2D(source, (base + vec2(0.5, 1.5)) * u_inv);
    vec4 d = texture2D(source, (base + 1.5) * u_inv);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// Exact half pair of the network texel whose centre is c.
vec2 halfPair(sampler2D s, vec2 c) {
    uvec4 b = uvec4(floor(texture2D(s, c * u_ninv) * 255.0 + 0.5));
    return unpackHalf2x16(b.r | (b.g << 8u) | (b.b << 16u) | (b.a << 24u));
}

// Bilinear interpolation of decoded values at network position p; only
// content texels are read (border clamp at the content edge).
vec2 pairAt(sampler2D s, vec2 p) {
    vec2 q = clamp(p, vec2(0.5), u_content - 0.5) - 0.5;
    vec2 i = floor(q);
    vec2 f = q - i;
    vec2 j = min(i + 1.0, u_content - 1.0);
    vec2 v00 = halfPair(s, i + 0.5);
    vec2 v10 = halfPair(s, vec2(j.x, i.y) + 0.5);
    vec2 v01 = halfPair(s, vec2(i.x, j.y) + 0.5);
    vec2 v11 = halfPair(s, j + 0.5);
    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

#ifdef BLEND
// Bilinear dilated mask (A-space blocks) at full-resolution position p.
float maskAt(vec2 p) {
    return texture2D(u_conf, p * 0.25 / vec2(textureSize(u_conf, 0))).r;
}
#endif

void main() {
    vec2 x = gl_FragCoord.xy;
#ifndef BLEND
    if (texture2D(u_cut, vec2(0.5)).r > 0.5) {
        gl_FragColor = u_t > 0.5 ? sourceAt(u_b, x) : sourceAt(u_a, x);
    } else {
#endif
        vec2 n = x * (u_content * u_inv);
        vec2 toFull = u_size / u_content;
        vec2 da = pairAt(u_flow_a, n) * toFull;
        vec2 db = pairAt(u_flow_b, n) * toFull;
#ifdef BLEND
        // The mask is in source-A blocks: also read it where this pixel's
        // content comes from in A, along the learned flow and along the
        // Vulkan vector (nearest mid-field block), and with BLEND_B along
        // the learned B flow. Hardened: the interior is fully learned.
        vec2 qsize = vec2(textureSize(u_mid, 0));
        vec2 dg = decodeMid(texelFetch(u_mid, ivec2(clamp(floor(x * 0.25), vec2(0.0), qsize - 1.0)), 0)).xy * 4.0;
        float r = max(maskAt(x), max(maskAt(x + da), maskAt(x - u_t * dg)));
#ifdef BLEND_B
        r = max(r, maskAt(x + db));
#endif
        float w = smoothstep(0.25, 0.5, r);
        // At w = 0 the mix below returns the Vulkan pixel exactly, so the
        // learned pixel is computed only where it gets weight.
        vec4 gpu = texture2D(u_gpu, x * u_inv);
        if (w > 0.0) {
#endif
        float m = clamp(pairAt(u_mask, n).x, 0.0, 1.0);
        gl_FragColor = mix(sourceAt(u_b, x + db), sourceAt(u_a, x + da), m);
#ifdef BLEND
            gl_FragColor = mix(gpu, gl_FragColor, w);
        } else {
            gl_FragColor = gpu;
        }
#ifdef BLEND_DEBUG
        gl_FragColor.a = w;
#endif
#endif
#ifndef BLEND
    }
#endif
}
"#;

/// Blend confidence field (level-0 size, built with [`NPU_BLEND_DEFINES`])
/// from the pair's level-0 flows `u_fwd` (A -> B) and `u_bwd` (B -> A),
/// `encodeFlow` in level-0 texels. Per block k: `e(k) = |F(k) + G(round(k +
/// F(k)))|` (nearest texel, indices clamped to the grid); mask `m` = 3x3
/// erosion of `e > BLEND_FB_E`; weight `w` = 5x5 dilation of `m`. Writes
/// `r` = w, `g` = m(k), `b` = min(round(10 e(k)), 254) / 255. With `SEEDCHK`
/// ([`NPU_SEEDCHK_DEFINES`]) the erosion is of `e > BLEND_FB_E` or the seed
/// check, which reads the level-0 luma of A (`u_ref`) and the forward seed
/// (`u_npu`, `NPU_SEED_SHADER`); `b` stays the plain inconsistency.
#[allow(dead_code)]
pub const NPU_FB_CONF_SHADER: &str = r#"
uniform sampler2D u_fwd;
uniform sampler2D u_bwd;
#ifdef SEEDCHK
uniform sampler2D u_ref;
uniform sampler2D u_npu;
#endif

float fbAt(vec2 k, vec2 qsize) {
    vec2 c = clamp(k, vec2(0.0), qsize - 1.0);
    vec2 f = decodeFlow(texture2D(u_fwd, (c + 0.5) / qsize));
    vec2 q = clamp(floor(c + f + 0.5), vec2(0.0), qsize - 1.0);
    return length(f + decodeFlow(texture2D(u_bwd, (q + 0.5) / qsize)));
}

#ifdef SEEDCHK
// 1 where the forward flow leaves the seed that the level-0 forward pass
// read (same texel, u_npu_scale 1) on a textured block: the luma range of
// the FLOW_SHADER reference patch (A texels k-1 .. k+2) above SEED_TEX.
// The backward flow is not checked: the mask is in A blocks.
float seedOffAt(vec2 k, vec2 qsize) {
    vec2 c = clamp(k, vec2(0.0), qsize - 1.0);
    vec2 s = decodeFlow(texture2D(u_npu, (c + 0.5) / qsize));
    vec2 f = decodeFlow(texture2D(u_fwd, (c + 0.5) / qsize));
    if (!(length(f - s) > max(SEED_ABS, SEED_REL * length(s)))) {
        return 0.0;
    }
    float lo = 255.0;
    float hi = 0.0;
    for (int y = -1; y <= 2; y++) {
        for (int x = -1; x <= 2; x++) {
            float l = texture2D(u_ref, (c + vec2(float(x), float(y)) + 0.5) / qsize).r * 255.0;
            lo = min(lo, l);
            hi = max(hi, l);
        }
    }
    return hi - lo > SEED_TEX ? 1.0 : 0.0;
}
#endif

#ifdef CONF_SHARED
// Vulkan only (CONF_SHARED_DEFINES, every invocation runs; see build.rs): the
// 8x8 group computes e and the erosion predicate once for its 14x14 halo
// (blocks k0 - 3 .. k0 + 10, the very positions the serial main passes to
// fbAt / seedOffAt, which clamp them), then the 3x3 erosion m once for the
// 12x12 blocks k0 - 2 .. k0 + 9. m is 0 or 1, so the 5x5 max is exact in any
// order; b uses the centre e as in the serial main below, which a change
// must be made in too.
shared float confE[196];
shared float confP[196];
shared float confM[144];

void main() {
    vec2 qsize = vec2(textureSize(u_fwd, 0));
    vec2 k0 = vec2(gl_WorkGroupID.xy * 8u);
    ivec2 l = ivec2(gl_LocalInvocationID.xy);
    int lid = int(gl_LocalInvocationIndex);
    for (int h = lid; h < 196; h += 64) {
        vec2 p = k0 + vec2(float(h % 14 - 3), float(h / 14 - 3));
        float e = fbAt(p, qsize);
        confE[h] = e;
        float on = 1.0;
#ifdef SEEDCHK
        if (!(e > BLEND_FB_E) && !(seedOffAt(p, qsize) > 0.5)) {
#else
        if (!(e > BLEND_FB_E)) {
#endif
            on = 0.0;
        }
        confP[h] = on;
    }
    memoryBarrierShared();
    barrier();
    for (int h = lid; h < 144; h += 64) {
        int mx = h % 12;
        int my = h / 12;
        float m = 1.0;
        for (int jj = -1; jj <= 1; jj++) {
            for (int ii = -1; ii <= 1; ii++) {
                if (!(confP[(my + 1 + jj) * 14 + mx + 1 + ii] > 0.5)) {
                    m = 0.0;
                }
            }
        }
        confM[h] = m;
    }
    memoryBarrierShared();
    barrier();
    float w = 0.0;
    float mc = 0.0;
    for (int b = 1; b <= 5; b++) {
        for (int a = 1; a <= 5; a++) {
            float m = confM[(l.y + b - 1) * 12 + l.x + a - 1];
            w = max(w, m);
            if (a == 3 && b == 3) {
                mc = m;
            }
        }
    }
    gl_FragColor = vec4(w, mc, min(floor(confE[(l.y + 3) * 14 + l.x + 3] * 10.0 + 0.5), 254.0) / 255.0, 1.0);
}
#else
void main() {
    vec2 qsize = vec2(textureSize(u_fwd, 0));
    vec2 k = floor(gl_FragCoord.xy);
    float e[49];
#ifdef SEEDCHK
    float sd[49];
#endif
    for (int j = 0; j < 7; j++) {
        for (int i = 0; i < 7; i++) {
            e[j * 7 + i] = fbAt(k + vec2(float(i - 3), float(j - 3)), qsize);
#ifdef SEEDCHK
            sd[j * 7 + i] = seedOffAt(k + vec2(float(i - 3), float(j - 3)), qsize);
#endif
        }
    }
    float w = 0.0;
    float mc = 0.0;
    for (int b = 1; b <= 5; b++) {
        for (int a = 1; a <= 5; a++) {
            float m = 1.0;
            for (int jj = -1; jj <= 1; jj++) {
                for (int ii = -1; ii <= 1; ii++) {
#ifdef SEEDCHK
                    if (!(e[(b + jj) * 7 + a + ii] > BLEND_FB_E) && !(sd[(b + jj) * 7 + a + ii] > 0.5)) {
#else
                    if (!(e[(b + jj) * 7 + a + ii] > BLEND_FB_E)) {
#endif
                        m = 0.0;
                    }
                }
            }
            w = max(w, m);
            if (a == 3 && b == 3) {
                mc = m;
            }
        }
    }
    gl_FragColor = vec4(w, mc, min(floor(e[24] * 10.0 + 0.5), 254.0) / 255.0, 1.0);
}
#endif
"#;

/// Blend pair flag, pass 1: one texel per 8x8 tile of level-0 blocks, `r` =
/// the number of the tile's unsure blocks (`g` of [`NPU_FB_CONF_SHADER`])
/// divided by 255.
#[allow(dead_code)]
pub const NPU_FLAG_TILE_SHADER: &str = r#"
uniform sampler2D u_conf;

void main() {
    vec2 qsize = vec2(textureSize(u_conf, 0));
    vec2 k0 = floor(gl_FragCoord.xy) * 8.0;
    float n = 0.0;
    for (int j = 0; j < 8; j++) {
        for (int i = 0; i < 8; i++) {
            vec2 k = k0 + vec2(float(i), float(j));
            if (k.x < qsize.x && k.y < qsize.y && texture2D(u_conf, (k + 0.5) / qsize).g > 0.5) {
                n += 1.0;
            }
        }
    }
    gl_FragColor = vec4(n / 255.0, 0.0, 0.0, 1.0);
}
"#;

/// Blend pair flag, pass 2 (1x1): sums the tile counts of
/// [`NPU_FLAG_TILE_SHADER`]; `r` = 1 when the total reaches `BLEND_FLAG_MIN`,
/// `g` / `b` the total (capped at 65535) high / low byte. Built with
/// [`WORKGROUP_DEFINE`]: each of the 64 invocations sums a strided share of
/// the tiles; the counts are integers, so the total does not depend on the order.
#[allow(dead_code)]
pub const NPU_FLAG_SUM_SHADER: &str = r#"
uniform sampler2D u_tiles;

shared uint flagTotal;
void main() {
    uint id = gl_LocalInvocationIndex;
    if (id == 0u) { flagTotal = 0u; }
    memoryBarrierShared();
    barrier();
    ivec2 tiles = textureSize(u_tiles, 0);
    vec2 size = vec2(tiles);
    uint part = 0u;
    for (int t = int(id); t < tiles.x * tiles.y; t += 64) {
        vec2 p = vec2(float(t % tiles.x), float(t / tiles.x)) + 0.5;
        part += uint(floor(texture2D(u_tiles, p / size).r * 255.0 + 0.5));
    }
    atomicAdd(flagTotal, part);
    memoryBarrierShared();
    barrier();
    if (id != 0u) { return; }
    float n = float(flagTotal);
    float c = min(n, 65535.0);
    float hi = floor(c / 256.0);
    gl_FragColor = vec4(n >= BLEND_FLAG_MIN ? 1.0 : 0.0, hi / 255.0, (c - hi * 256.0) / 255.0, 1.0);
}
"#;

/// Blend region fill, level-0 blocks: the density of unsure
/// blocks (`g` of [`NPU_FB_CONF_SHADER`]) over the 5x5 flag tiles around the
/// block (bilinear tile counts, 40x40 blocks = 160 px), and `r` = max(confidence
/// weight, smoothstep(`BLEND_REGION_LO`, `BLEND_REGION_HI`, density)). Fills
/// the holes of a dense unsure region with the learned frame, so no Vulkan
/// blocks are left inside it; `g` / `b` are copied.
#[allow(dead_code)]
pub const NPU_REGION_SHADER: &str = r#"
uniform sampler2D u_conf;
uniform sampler2D u_tiles;

void main() {
    vec2 qsize = vec2(textureSize(u_conf, 0));
    vec2 tsize = vec2(textureSize(u_tiles, 0));
    vec2 k = floor(gl_FragCoord.xy) + 0.5;
    vec4 c = texture2D(u_conf, k / qsize);
    vec2 tc = k / 8.0;
    float n = 0.0;
    for (int j = -2; j <= 2; j++) {
        for (int i = -2; i <= 2; i++) {
            n += texture2D(u_tiles, (tc + vec2(float(i), float(j))) / tsize).r * 255.0;
        }
    }
    float density = n / (25.0 * 64.0);
    gl_FragColor = vec4(max(c.r, smoothstep(BLEND_REGION_LO, BLEND_REGION_HI, density)), c.g, c.b, 1.0);
}
"#;

/// GPU pack of the learned mode: complete GLSL 450 compute
/// shaders, compiled as is, on their own storage-buffer layout. Integer data
/// paths only, so the bytes equal the CPU pack and unpack in `neural.rs`.
/// `npu_pack` writes one source's three FP16 NCHW `frames` planes (network
/// size, padding 0x0000) from its resized content texels, copied tightly
/// into `rgba` (byte c of a texel word is channel c); each half is the
/// `lut` entry of its byte (`neural::byte_f16_table`, two halves per word).
/// One invocation writes one word, the halves at x and x + 1 of a plane row.
#[allow(dead_code)]
pub const NPU_PACK_SHADER: &str = r#"#version 450
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer Rgba { uint rgba[]; };
layout(std430, binding = 1) writeonly buffer Frames { uint frames[]; };
layout(std430, binding = 2) readonly buffer Lut { uint lut[]; };
layout(push_constant) uniform P { uint src; uint dst; uint words; uint net_w; uint n; uint cw; uint ch; uint unused; } p;
uint halfOf(uint texel, uint c) {
    uint b = (texel >> (8u * c)) & 255u;
    return (lut[b >> 1u] >> (16u * (b & 1u))) & 65535u;
}
void main() {
    uint w = gl_GlobalInvocationID.x;
    if (w >= p.words) return;
    uint e = 2u * w;
    uint c = e / p.n;
    uint i = e - c * p.n;
    uint y = i / p.net_w;
    uint x = i - y * p.net_w;
    uint lo = 0u;
    uint hi = 0u;
    if (y < p.ch) {
        uint row = p.src + y * p.cw;
        if (x < p.cw) lo = halfOf(rgba[row + x], c);
        if (x + 1u < p.cw) hi = halfOf(rgba[row + x + 1u], c);
    }
    frames[p.dst + w] = lo | (hi << 16u);
}
"#;

/// `npu_unpack`: one output slot of the model (four FP16 flow
/// planes, then the mask plane) into `upload` in the texel layout of the CPU
/// unpack: word i of region 0 is (flow plane 0, plane 1)[i], of region 1
/// (plane 2, plane 3)[i], of region 2 (mask, 0)[i] (only with `planes` 3).
#[allow(dead_code)]
pub const NPU_UNPACK_SHADER: &str = r#"#version 450
layout(local_size_x = 64) in;
layout(std430, binding = 3) readonly buffer Outputs { uint outputs[]; };
layout(std430, binding = 4) writeonly buffer Upload { uint upload[]; };
layout(push_constant) uniform P { uint src; uint dst; uint n; uint planes; } p;
uint halfAt(uint k) {
    return (outputs[p.src + (k >> 1u)] >> (16u * (k & 1u))) & 65535u;
}
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= p.n) return;
    upload[p.dst + i] = halfAt(i) | (halfAt(p.n + i) << 16u);
    upload[p.dst + p.n + i] = halfAt(2u * p.n + i) | (halfAt(3u * p.n + i) << 16u);
    if (p.planes == 3u) upload[p.dst + 2u * p.n + i] = halfAt(4u * p.n + i);
}
"#;

/// Decoder input (`ycbcr.rs`): a complete GLSL 450 compute
/// shader, compiled as is. The sampler carries an immutable Y'CbCr
/// conversion; one texel centre per output texel inside the crop, rows
/// written in GL order (row 0 = bottom of the picture). Each
/// output channel is dot(row.xyz, sample) + row.w with the rows of
/// `smooth_timeline::decoder_color` (exactly the sample for 8-bit).
#[allow(dead_code)]
pub const YCBCR_SHADER: &str = r#"#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0) uniform sampler2D src;
layout(binding = 1, rgba8) uniform writeonly image2D dst;
layout(push_constant) uniform P { ivec2 size; ivec2 origin; vec2 inv; vec2 pad; vec4 r; vec4 g; vec4 b; } p;
void main() {
    ivec2 id = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(id, p.size))) return;
    vec2 texel = vec2(p.origin.x + id.x, p.origin.y + p.size.y - 1 - id.y) + 0.5;
    vec3 c;
    if (p.pad.y == 0.0) {
        c = texture(src, texel * p.inv).rgb;
    } else {
        // Match the saturation of the full-size RGBA8 image before filtering.
        vec2 a = vec2(p.origin + 2 * ivec2(id.x, p.size.y - 1 - id.y)) + 0.5;
        c = 0.25 * (clamp(texture(src, a * p.inv).rgb, 0.0, 1.0)
                  + clamp(texture(src, (a + vec2(1, 0)) * p.inv).rgb, 0.0, 1.0)
                  + clamp(texture(src, (a + vec2(0, 1)) * p.inv).rgb, 0.0, 1.0)
                  + clamp(texture(src, (a + vec2(1, 1)) * p.inv).rgb, 0.0, 1.0));
    }
    imageStore(dst, id, vec4(dot(p.r.xyz, c) + p.r.w, dot(p.g.xyz, c) + p.g.w, dot(p.b.xyz, c) + p.b.w, 1.0));
}
"#;

/// HDR decoder input (`ycbcr.rs`): the `YCBCR_SHADER` layout and
/// push constants with Media3's HDR-to-SDR tone mapping fused in
/// (`fragment_shader_transformation_external_yuv_es3.glsl`, host reference
/// `smooth_timeline::hdr_tone`). The sampler is `RGB_IDENTITY` (raw codes);
/// the rows are Media3's BT.2020 Y'CbCr matrix with its offsets, then clamp,
/// EOTF (`pad.x` 0 = PQ, 1 = HLG), BT.2020-to-BT.709 OOTF, clamp, gamma 2.2.
/// `pad.y` is the output mode, 0 = SDR BT.709 gamma 2.2 (the only one so far).
/// G = 0 in the PQ OOTF (0 / 0 in Media3) gives black. fp32 throughout.
#[allow(dead_code)] // compiled by build.rs only
pub const YCBCR_HDR_SHADER: &str = r#"#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0) uniform sampler2D src;
layout(binding = 1, rgba8) uniform writeonly image2D dst;
layout(push_constant) uniform P { ivec2 size; ivec2 origin; vec2 inv; vec2 pad; vec4 r; vec4 g; vec4 b; } p;
const mat3 RGB_BT2020_TO_XYZ =
    mat3(0.63695805, 0.26270021, 0.00000000, 0.14461690, 0.67799807,
         0.02807269, 0.16888098, 0.05930172, 1.06098506);
const mat3 XYZ_TO_RGB_BT709 =
    mat3(3.24096994, -0.96924364, 0.05563008, -1.53738318, 1.87596750,
         -0.20397696, -0.49861076, 0.04155506, 1.05697151);
float hlgEotf1(float e) {
    const float a = 0.17883277;
    const float b = 0.28466892;
    const float c = 0.55991073;
    return e <= 0.5 ? e * e / 3.0 : (b + exp((e - c) / a)) / 12.0;
}
vec3 pqEotf(vec3 e) {
    const float m1 = (2610.0 / 16384.0);
    const float m2 = (2523.0 / 4096.0) * 128.0;
    const float c1 = (3424.0 / 4096.0);
    const float c2 = (2413.0 / 4096.0) * 32.0;
    const float c3 = (2392.0 / 4096.0) * 32.0;
    vec3 t = pow(clamp(e, 0.0, 1.0), 1.0 / vec3(m2));
    t = max(t - c1, 0.0) / (c2 - c3 * t);
    return pow(t, 1.0 / vec3(m1));
}
vec3 hlgOotf(vec3 rgb) {
    const float hlgGamma = 1.0735674018211279;
    vec3 xyz = RGB_BT2020_TO_XYZ * rgb;
    xyz = xyz * pow(xyz[1], hlgGamma - 1.0);
    return clamp(XYZ_TO_RGB_BT709 * xyz, 0.0, 1.0);
}
vec3 pqOotf(vec3 rgb) {
    const float maxIn = 1000.0;
    const float maxOut = 500.0;
    rgb = rgb * 10000.0;
    float nits = clamp(rgb.y, 0.0, maxIn);
    float x1 = maxOut * 0.75;
    float y1 = x1;
    float x2 = x1 + (maxIn - x1) / 2.0;
    float y2 = y1 + (maxOut - y1) * 0.75;
    float h12 = x2 - x1;
    float h23 = maxIn - x2;
    float m1 = (y2 - y1) / h12;
    float m3 = (maxOut - y2) / h23;
    float m2 = (m1 + m3) / 2.0;
    if (nits < x1) {
        nits = nits * (y1 / x1);
    } else if (nits < x2) {
        float t = (nits - x1) / h12;
        nits = (y1 * (1.0 + 2.0 * t) + h12 * m1 * t) * (1.0 - t) * (1.0 - t) +
               (y2 * (3.0 - 2.0 * t) + h12 * m2 * (t - 1.0)) * t * t;
    } else {
        float t = (nits - x2) / h23;
        nits = (y2 * (1.0 + 2.0 * t) + h23 * m2 * t) * (1.0 - t) * (1.0 - t) +
               (maxOut * (3.0 - 2.0 * t) + h23 * m3 * (t - 1.0)) * t * t;
    }
    rgb = rgb * (rgb.y > 0.0 ? nits / rgb.y : 0.0);
    rgb = rgb / maxOut;
    return XYZ_TO_RGB_BT709 * RGB_BT2020_TO_XYZ * rgb;
}
void main() {
    ivec2 id = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(id, p.size))) return;
    vec2 texel = vec2(p.origin.x + id.x, p.origin.y + p.size.y - 1 - id.y) + 0.5;
    vec3 c = texture(src, texel * p.inv).rgb;
    vec3 e = clamp(vec3(dot(p.r.xyz, c) + p.r.w, dot(p.g.xyz, c) + p.g.w, dot(p.b.xyz, c) + p.b.w), 0.0, 1.0);
    vec3 linear = p.pad.x < 0.5 ? pqOotf(pqEotf(e)) : hlgOotf(vec3(hlgEotf1(e.r), hlgEotf1(e.g), hlgEotf1(e.b)));
    imageStore(dst, id, vec4(pow(clamp(linear, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0));
}
"#;

/// HDR output (`smooth_timeline::hdr_output`), three SPIR-V
/// derived from `YCBCR_HDR_SHADER` so the math stays in one place (the build
/// panics if a derivation anchor is missing):
/// * `ycbcr_hdr_out`: the decoder pass without the tone map: Media3's matrix,
///   clamp, and the clamped BT.2020 R'G'B' signal (PQ or HLG coded) stored to
///   an `rgba16f` display image.
/// * `present_hdr`: the present pass (`PRESENT_SHADER` geometry) copying that
///   signal into an `rgb10_a2` HDR swapchain image; push constants gain
///   `vec4 mode` (48 bytes).
/// * `present_hdr_sdr`: the same, tone-mapping the signal to SDR BT.709 gamma
///   2.2 with the `YCBCR_HDR_SHADER` functions into an `rgba8` swapchain (`mode.x` 0 = PQ,
///   1 = HLG): the fallback when the surface has no HDR colour space.
#[allow(dead_code)] // called by build.rs only
pub fn hdr_output_sources() -> [(&'static str, String); 3] {
    fn swap(text: &str, from: &str, to: &str) -> String {
        assert_eq!(
            text.matches(from).count(),
            1,
            "hdr output shader anchor {from:?}"
        );
        text.replacen(from, to, 1)
    }
    let tone = "    vec3 linear = p.pad.x < 0.5 ? pqOotf(pqEotf(e)) : hlgOotf(vec3(hlgEotf1(e.r), hlgEotf1(e.g), hlgEotf1(e.b)));\n    imageStore(dst, id, vec4(pow(clamp(linear, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0));\n";
    let input = swap(
        &swap(
            YCBCR_HDR_SHADER,
            "layout(binding = 1, rgba8) uniform writeonly image2D dst;",
            "layout(binding = 1, rgba16f) uniform writeonly image2D dst;",
        ),
        tone,
        "    imageStore(dst, id, vec4(e, 1.0));\n",
    );
    let start = YCBCR_HDR_SHADER
        .find("const mat3 RGB_BT2020_TO_XYZ")
        .expect("tone map functions start");
    let end = YCBCR_HDR_SHADER
        .find("void main()")
        .expect("tone map functions end");
    let functions = &YCBCR_HDR_SHADER[start..end];
    let present = |format: &str, functions: &str, inside: &str| {
        format!(
            "#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0) uniform sampler2D src;
layout(binding = 1, {format}) uniform writeonly image2D dst;
layout(push_constant) uniform P {{ vec2 kx; vec2 ky; vec2 offset; ivec2 size; vec4 mode; }} p;
{functions}void main() {{
    ivec2 id = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(id, p.size))) return;
    vec2 c = vec2(id) + 0.5;
    vec2 t = vec2(dot(p.kx, c), dot(p.ky, c)) + p.offset;
    vec4 color = vec4(0.0);
    if (all(greaterThanEqual(t, vec2(0.0))) && all(lessThan(t, vec2(1.0)))) {{
        vec3 e = clamp(texture(src, t).rgb, 0.0, 1.0);
{inside}    }}
    imageStore(dst, id, color);
}}
"
        )
    };
    let copy = present("rgb10_a2", "", "        color = vec4(e, 1.0);\n");
    let mapped = present(
        "rgba8",
        functions,
        "        vec3 linear = p.mode.x < 0.5 ? pqOotf(pqEotf(e)) : hlgOotf(vec3(hlgEotf1(e.r), hlgEotf1(e.g), hlgEotf1(e.b)));\n        color = vec4(pow(clamp(linear, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);\n",
    );
    [
        ("ycbcr_hdr_out", input),
        ("present_hdr", copy),
        ("present_hdr_sdr", mapped),
    ]
}

/// Present pass (`present.rs`): swapchain image pixel centre ->
/// source texture coordinate through one affine map (output rotation,
/// fit-scaling and any swapchain pre-rotation folded in on the CPU), sampled
/// with the linear sampler; outside the picture: (0, 0, 0, 0), as Media3's
/// clear. fp32 throughout.
#[allow(dead_code)] // compiled by build.rs only
pub const PRESENT_SHADER: &str = r#"#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0) uniform sampler2D src;
layout(binding = 1, rgba8) uniform writeonly image2D dst;
layout(push_constant) uniform P { vec2 kx; vec2 ky; vec2 offset; ivec2 size; } p;
void main() {
    ivec2 id = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(id, p.size))) return;
    vec2 c = vec2(id) + 0.5;
    vec2 t = vec2(dot(p.kx, c), dot(p.ky, c)) + p.offset;
    vec4 color = vec4(0.0);
    if (all(greaterThanEqual(t, vec2(0.0))) && all(lessThan(t, vec2(1.0)))) color = texture(src, t);
    imageStore(dst, id, color);
}
"#;
