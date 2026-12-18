// Gemma's attention softcap: a scaled score s as cap tanh(s / cap) where cap > 0. A masked score (below SOFTCAP_MASKED,
// as every kernel's masked sentinel is) stays as it is, and the tanh argument is clamped: past 15 it is 1 in f32, and
// NVIDIA's tanh came out NaN for large arguments.
const float SOFTCAP_MASKED = -1e29;
const float SOFTCAP_TANH_LIMIT = 15.0;

float soft_cap(float s, float cap) {
    return cap > 0.0 && s > SOFTCAP_MASKED ? cap * tanh(clamp(s / cap, -SOFTCAP_TANH_LIMIT, SOFTCAP_TANH_LIMIT)) : s;
}

#ifdef SOFTCAP_SPECIALIZED
// the prompt builds' capped twins set constant 0: compiled in, even skipped, the cap cost cm2 prompts up to half again
layout(constant_id = 0) const bool CAPPED = false;

float capped(float s, float cap) {
    return CAPPED ? soft_cap(s, cap) : s;
}
#endif
