// IQ3_S {f16 d; u8 qs[64]; u8 qh[8]; u8 signs[32]; u8 scales[4]} = 110 B per 256 (2-byte aligned).
// Unit = 32 weights (one ib32): four 9-bit iq3s_grid index pairs, sign byte signs[4 ib + l], qh bits
// at qh[ib], scale = the low (first ib32 of a pair) or high (second) nibble of scales[ib / 2].
// Unit decoder: needs x4(i) from the including skeleton.
#include "wbuf.glsl"
#include "grids.glsl"
uint xsel;
vec4 x4(uint i) { return x4c(xsel, i); }
float unit_dot(uint64_t ra, uint u) {
    uint sb = u >> 3, ib = u & 7u, p = ib >> 1, h = ib & 1u;
    W16 w = W16(ra + uint64_t(110u * sb));
    float d = unpackHalf2x16(uint(w.v[0])).x;
    uint sc = b8(w, 106u + p);
    float db = d * (1.0 + 2.0 * float(h == 0u ? (sc & 15u) : (sc >> 4)));
    uint qh = b8(w, 66u + 2u * p + h);
    uint e0 = 64u * sb + 8u * ib;
    float r = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint q1 = b8(w, 2u + 16u * p + 8u * h + 2u * l);
        uint q2 = b8(w, 3u + 16u * p + 8u * h + 2u * l);
        uint i1 = q1 | ((qh << (8u - 2u * l)) & 256u);
        uint i2 = q2 | ((qh << (7u - 2u * l)) & 256u);
        uint sg = b8(w, 74u + 8u * p + 4u * h + l);
        uint g1 = IQ3S_GRID[i1], g2 = IQ3S_GRID[i2];
        vec4 a, b;
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            a[j] = float((g1 >> (8u * j)) & 255u) * ((sg & (1u << j)) != 0u ? -1.0 : 1.0);
            b[j] = float((g2 >> (8u * j)) & 255u) * ((sg & (16u << j)) != 0u ? -1.0 : 1.0);
        }
        r += db * (dot(a, x4(e0 + 2u * l)) + dot(b, x4(e0 + 2u * l + 1u)));
    }
    return r;
}
#include "unit_percol.glsl"
