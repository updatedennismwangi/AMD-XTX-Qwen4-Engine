// IQ2_S {f16 d; u8 qs[64]; u8 qh[8]; u8 scales[8]} = 82 B per 256 (2-byte aligned: u16 loads).
// Unit = 32 weights (one ib32): four 10-bit iq2s_grid indices (8 low bits from qs[4 ib + l], 2 high
// bits from qh[ib]), sign bytes in qs[32 + 4 ib + l], scale low/high nibble per 16 weights.
// Unit decoder: needs x4(i) from the including skeleton.
#include "wbuf.glsl"
#include "grids.glsl"
uint xsel;
vec4 x4(uint i) { return x4c(xsel, i); }
float unit_dot(uint64_t ra, uint u) {
    uint sb = u >> 3, ib = u & 7u;
    W16 w = W16(ra + uint64_t(82u * sb));
    float d = unpackHalf2x16(uint(w.v[0])).x;
    uint sc = b8(w, 74u + ib);
    float d0 = d * (0.5 + float(sc & 15u)) * 0.25;
    float d1 = d * (0.5 + float(sc >> 4)) * 0.25;
    uint qh = b8(w, 66u + ib);
    uint e0 = 64u * sb + 8u * ib;
    float r = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint idx = b8(w, 2u + 4u * ib + l) | ((qh << (8u - 2u * l)) & 0x300u);
        uint sg = b8(w, 34u + 4u * ib + l);
        uint lo = IQ2S_LO[idx], hi = IQ2S_HI[idx];
        vec4 a, b;
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            a[j] = float((lo >> (8u * j)) & 255u) * ((sg & (1u << j)) != 0u ? -1.0 : 1.0);
            b[j] = float((hi >> (8u * j)) & 255u) * ((sg & (16u << j)) != 0u ? -1.0 : 1.0);
        }
        float dl = l < 2u ? d0 : d1;
        r += dl * (dot(a, x4(e0 + 2u * l)) + dot(b, x4(e0 + 2u * l + 1u)));
    }
    return r;
}
#include "unit_percol.glsl"
