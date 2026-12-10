// IQ2_XS {f16 d; u16 qs[32]; u8 scales[8]} = 74 B per 256 (2-byte aligned: u16 loads).
// Unit = 32 weights (one ib32): four grid words (9-bit iq2xs_grid index + 7-bit sign code), one
// scale byte (low nibble for the first 16 weights, high nibble for the second 16).
// Unit decoder: needs x4(i) from the including skeleton.
#include "wbuf.glsl"
#include "grids.glsl"
uint xsel;
vec4 x4(uint i) { return x4c(xsel, i); }
float unit_dot(uint64_t ra, uint u) {
    uint sb = u >> 3, ib = u & 7u;
    W16 w = W16(ra + uint64_t(74u * sb));
    float d = unpackHalf2x16(uint(w.v[0])).x;
    uint sc = b8(w, 66u + ib);
    float d0 = d * (0.5 + float(sc & 15u)) * 0.25;
    float d1 = d * (0.5 + float(sc >> 4)) * 0.25;
    uint e0 = 64u * sb + 8u * ib;
    float r = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint word = uint(w.v[1u + 4u * ib + l]);
        uint idx = word & 511u;
        uint lo = IQ2XS_LO[idx], hi = IQ2XS_HI[idx];
        uint sg = iq_ksign(word >> 9u);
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
