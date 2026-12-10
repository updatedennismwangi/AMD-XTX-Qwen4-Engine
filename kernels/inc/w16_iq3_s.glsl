// IQ3_S groups for the prefill GEMM (inc/dq.glsl): group gg = half of ib32 ib (l = 2 half, 2 half + 1),
// 9-bit index pairs qs[16 p + 8 h32 + 2 l], qh bits at qh[2 p + h32], sign byte signs[8 p + 4 h32 + l],
// scale nibble of scales[p] chosen by h32 = ib & 1.
#include "grids.glsl"
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, gg = g & 15u, ib = gg >> 1, hf = gg & 1u;
    uint p = ib >> 1, h32 = ib & 1u;
    W16 w = W16(ra + uint64_t(110u * sb));
    float d = unpackHalf2x16(uint(w.v[0])).x;
    uint sc = b8(w, 106u + p);
    precise float dl = d * (1.0 + 2.0 * float(h32 == 0u ? (sc & 15u) : (sc >> 4)));
    uint qh = b8(w, 66u + 2u * p + h32);
    [[unroll]] for (uint h = 0u; h < 2u; h++) {
        uint l = 2u * hf + h;
        uint q1 = b8(w, 2u + 16u * p + 8u * h32 + 2u * l);
        uint q2 = b8(w, 3u + 16u * p + 8u * h32 + 2u * l);
        uint i1 = q1 | ((qh << (8u - 2u * l)) & 256u);
        uint i2 = q2 | ((qh << (7u - 2u * l)) & 256u);
        uint sg = b8(w, 74u + 8u * p + 4u * h32 + l);
        uint g1 = IQ3S_GRID[i1], g2 = IQ3S_GRID[i2];
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            precise float y0 = dl * float((g1 >> (8u * j)) & 255u) * ((sg & (1u << j)) != 0u ? -1.0 : 1.0);
            precise float y1 = dl * float((g2 >> (8u * j)) & 255u) * ((sg & (16u << j)) != 0u ? -1.0 : 1.0);
            wq[8u * h + j] = y0;
            wq[8u * h + j + 4u] = y1;
        }
    }
}
