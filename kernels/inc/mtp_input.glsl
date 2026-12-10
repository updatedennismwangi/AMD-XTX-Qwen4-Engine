shared float red[8];
float wg_sum(float v) {
    v = subgroupAdd(v);
    barrier();
    if (subgroupElect()) red[gl_SubgroupID] = v;
    barrier();
    float t = 0.0;
    for (uint i = 0u; i < gl_NumSubgroups; i++) t += red[i];
    return t;
}
float bf16_row(uint64_t row, uint i) {
    U16Buf b = U16Buf(row);
    return uintBitsToFloat(uint(b.v[i]) << 16);
}

