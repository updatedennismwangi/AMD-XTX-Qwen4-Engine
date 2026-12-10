// IQ2_XS groups for the prefill GEMM (inc/dq.glsl): group gg = half of ib32 ib (l = 2 half, 2 half + 1),
// 8 weights per grid word, scale = the low (half 0) or high (half 1) nibble of scales[ib].
#include "grids.glsl"
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, gg = g & 15u, ib = gg >> 1, hf = gg & 1u;
    W16 w = W16(ra + uint64_t(74u * sb));
    float d = unpackHalf2x16(uint(w.v[0])).x;
    uint sc = b8(w, 66u + ib);
    precise float dl = d * (0.5 + float(hf == 0u ? (sc & 15u) : (sc >> 4))) * 0.25;
    [[unroll]] for (uint h = 0u; h < 2u; h++) {
        uint l = 2u * hf + h;
        uint word = uint(w.v[1u + 4u * ib + l]);
        uint lo = IQ2XS_LO[word & 511u], hi = IQ2XS_HI[word & 511u];
        uint sg = iq_ksign(word >> 9u);
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            precise float y0 = dl * float((lo >> (8u * j)) & 255u) * ((sg & (1u << j)) != 0u ? -1.0 : 1.0);
            precise float y1 = dl * float((hi >> (8u * j)) & 255u) * ((sg & (16u << j)) != 0u ? -1.0 : 1.0);
            wq[8u * h + j] = y0;
            wq[8u * h + j + 4u] = y1;
        }
    }
}
