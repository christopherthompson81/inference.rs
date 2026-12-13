// A block of BLOCK_LANES lanes holding 4 values each, quantized as quantize_q8_1 does (clustered subgroup ops, so every
// lane of the cluster calls it): this lane's packed word, the block's (d, d * sum q), and what the int8 values left.

uint q8_cluster(vec4 v, out vec2 ds, out vec4 rest) {
    vec4 av = abs(v);
    float amax = subgroupClusteredMax(max(max(av.x, av.y), max(av.z, av.w)), BLOCK_LANES);
    float d = amax / 127.0;
    float rcp = d > 0.0 ? 1.0 / d : 0.0;
    ivec4 qv = ivec4(round(v * rcp));
    int sum = subgroupClusteredAdd(qv.x + qv.y + qv.z + qv.w, BLOCK_LANES);
    ds = vec2(d, d * float(sum));
    rest = v - vec4(qv) * d;
    return (uint(qv.x) & 0xffu) | ((uint(qv.y) & 0xffu) << 8) | ((uint(qv.z) & 0xffu) << 16)
        | ((uint(qv.w) & 0xffu) << 24);
}
