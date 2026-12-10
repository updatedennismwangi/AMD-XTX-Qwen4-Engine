// IQ3_XXS groups for the prefill GEMM (inc/dq.glsl): group gg = half of ib32 ib (l = 2 half, 2 half + 1),
// 8 weights per l: iq3xxs_grid[qs[8 ib + 2 l]] then [.. + 2 l + 1], one scale/sign word per ib32.
#include "grids.glsl"
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, gg = g & 15u, ib = gg >> 1, hf = gg & 1u;
    W16 w = W16(ra + uint64_t(98u * sb));
    float d = unpackHalf2x16(uint(w.v[0])).x;
    uint aux = b8(w, 66u + 4u * ib) | (b8(w, 67u + 4u * ib) << 8)
             | (b8(w, 68u + 4u * ib) << 16) | (b8(w, 69u + 4u * ib) << 24);
    precise float dl = d * (0.5 + float(aux >> 28)) * 0.5;
    [[unroll]] for (uint h = 0u; h < 2u; h++) {
        uint l = 2u * hf + h;
        uint sg = iq_ksign((aux >> (7u * l)) & 127u);
        uint g1 = IQ3XXS_GRID[b8(w, 2u + 8u * ib + 2u * l)];
        uint g2 = IQ3XXS_GRID[b8(w, 3u + 8u * ib + 2u * l)];
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            precise float y0 = dl * float((g1 >> (8u * j)) & 255u) * ((sg & (1u << j)) != 0u ? -1.0 : 1.0);
            precise float y1 = dl * float((g2 >> (8u * j)) & 255u) * ((sg & (16u << j)) != 0u ? -1.0 : 1.0);
            wq[8u * h + j] = y0;
            wq[8u * h + j + 4u] = y1;
        }
    }
}
