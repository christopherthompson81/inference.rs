// Argsort's bitonic compare-exchange rule over u32 keys.

// whether pair (a at the lower slot, b above it) swaps: padding indices (>= ncols) sort past every real one
bool asort_swap(uint a, uint b, uint ka, uint kb, uint ncols, bool up, bool asc) {
    if (up) {
        return a >= ncols || (b < ncols && (asc ? ka > kb : ka < kb));
    }
    return b >= ncols || (a < ncols && (asc ? ka < kb : ka > kb));
}
