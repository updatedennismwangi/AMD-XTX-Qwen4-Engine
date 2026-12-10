// IQ2_S groups for the prefill GEMM (inc/dq.glsl): group gg = half of ib32 ib (l = 2 half, 2 half + 1),
// 10-bit idx = qs[4 ib + l] | qh[ib] bits, sign byte qs[32 + 4 ib + l], scale nibble per 16 weights.
#include "grids.glsl"
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, gg = g & 15u, ib = gg >> 1, hf = gg & 1u;
    W16 w = W16(ra + uint64_t(82u * sb));
    float d = unpackHalf2x16(uint(w.v[0])).x;
    uint sc = b8(w, 74u + ib);
    uint qh = b8(w, 66u + ib);
    precise float dl = d * (0.5 + float(hf == 0u ? (sc & 15u) : (sc >> 4))) * 0.25;
    [[unroll]] for (uint h = 0u; h < 2u; h++) {
        uint l = 2u * hf + h;
        uint idx = b8(w, 2u + 4u * ib + l) | ((qh << (8u - 2u * l)) & 0x300u);
        uint sg = b8(w, 34u + 4u * ib + l);
        uint lo = IQ2S_LO[idx], hi = IQ2S_HI[idx];
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            precise float y0 = dl * float((lo >> (8u * j)) & 255u) * ((sg & (1u << j)) != 0u ? -1.0 : 1.0);
            precise float y1 = dl * float((hi >> (8u * j)) & 255u) * ((sg & (16u << j)) != 0u ? -1.0 : 1.0);
            wq[8u * h + j] = y0;
            wq[8u * h + j + 4u] = y1;
        }
    }
}
