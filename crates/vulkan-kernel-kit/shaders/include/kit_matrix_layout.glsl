// Cooperative-matrix fragment layouts for kernels that pin one (index a lane's elements by row and column at compile
// time) and check it once at run time. `Bench::matrix_layout` reads a device's layouts; these give NVIDIA's.
#ifndef KIT_MATRIX_LAYOUT
#define KIT_MATRIX_LAYOUT

// NVIDIA's 16 x 16 accumulator (two mma.m16n8 tiles), 8 elements a lane of 32: lane l holds rows l / 4 (+ 8) and
// columns 2 (l % 4) (+ 1, + 8); element bit 0 steps a column, bit 1 eight columns, bit 2 eight rows
uint kit_nv_acc16_row(uint lane, uint e) {
    return lane / 4 + ((e >> 2) & 1) * 8;
}

uint kit_nv_acc16_col(uint lane, uint e) {
    return (lane % 4) * 2 + (e & 1) + ((e >> 1) & 1) * 8;
}

// NVIDIA's int8 16 x k A operand (k 16 or 32; mma.m16n8k32's fragment), k / 2 elements a lane: lane l holds rows
// l / 4 (+ 8) and columns 4 (l % 4) + 0..3 (+ 16), so a lane's 4 consecutive k bytes of a row are one packed word
uint kit_nv_i8_a16_row(uint lane, uint e, uint k) {
    return lane / 4 + e / (k / 4) * 8;
}

uint kit_nv_i8_a16_col(uint lane, uint e, uint k) {
    return (lane % 4) * 4 + (e & 3) + (e >> 2) % (k / 16) * 16;
}

// the k x 16 B operand: A's layout transposed
uint kit_nv_i8_b16_row(uint lane, uint e, uint k) {
    return kit_nv_i8_a16_col(lane, e, k);
}

uint kit_nv_i8_b16_col(uint lane, uint e, uint k) {
    return kit_nv_i8_a16_row(lane, e, k);
}

// fills `positions` (shared or buffer ints) with each place's row * cols + col, `count` places, `threads` invocations
// from `first`; a fragment loaded from it row-major (stride: the row's cols) holds its own positions
#define KIT_FILL_POSITIONS(positions, first, threads, count) \
    for (uint kit_i = (first); kit_i < (count); kit_i += (threads)) { \
        positions[kit_i] = int(kit_i); \
    }

// whether an element read from a fragment loaded from KIT_FILL_POSITIONS's array (`position`) sits at (row, col) of a
// matrix `cols` wide: the check, over every element in the kernel's own (unrolled) loop, a pinned layout runs once
bool kit_layout_at(uint position, uint row, uint col, uint cols) {
    return position == row * cols + col;
}

#endif
