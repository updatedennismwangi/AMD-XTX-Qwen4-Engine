// IQ3_XXS {f16 d; u8 qs[96]} = 98 B per 256 (2-byte aligned: u16 loads); qs[64 .. 96) holds one
// u32 per ib32 (4 × 7-bit sign codes and a 4-bit scale).
// Unit = 32 weights (one ib32): eight iq3xxs_grid indices (4 values each) and one scale/sign word.
// Unit decoder: needs x4(i) from the including skeleton.
#include "wbuf.glsl"
#include "grids.glsl"
uint xsel;
vec4 x4(uint i) { return x4c(xsel, i); }
float unit_dot(uint64_t ra, uint u) {
    uint sb = u >> 3, ib = u & 7u;
    W16 w = W16(ra + uint64_t(98u * sb));
    float d = unpackHalf2x16(uint(w.v[0])).x;
    uint aux = b8(w, 66u + 4u * ib) | (b8(w, 67u + 4u * ib) << 8)
             | (b8(w, 68u + 4u * ib) << 16) | (b8(w, 69u + 4u * ib) << 24);
    float db = d * (0.5 + float(aux >> 28)) * 0.5;
    uint e0 = 64u * sb + 8u * ib;
    float r = 0.0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint sg = iq_ksign((aux >> (7u * l)) & 127u);
        uint g1 = IQ3XXS_GRID[b8(w, 2u + 8u * ib + 2u * l)];
        uint g2 = IQ3XXS_GRID[b8(w, 3u + 8u * ib + 2u * l)];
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
