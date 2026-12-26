//! Makes a shader's f32 `fma` round once. SPIR-V lets a driver split GLSL's into a multiply and an add, and RADV does in
//! some expressions, which breaks error-free arithmetic (an exact division's remainder); SPV_KHR_fma's may not be split.

const HEADER_WORDS: usize = 5;
const OP_EXTENSION: u32 = 10;
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_FMA_KHR: u32 = 4427;
const CAPABILITY_FMA_KHR: u32 = 6030;
const GLSL_FMA: u32 = 50;
const EXT_INST_FMA_WORDS: usize = 8;
const GLSL_SET: &str = "GLSL.std.450";
const EXTENSION: &str = "SPV_KHR_fma";

/// `code` with every f32 `fma` (scalar or vector) as SPV_KHR_fma's, for a device with `Features::fused_fma`.
pub(crate) fn fuse(code: Vec<u32>) -> Vec<u32> {
    let mut glsl = None;
    let mut f32_types = Vec::new();
    let mut out = Vec::with_capacity(code.len() + 8);
    let mut after_capabilities = HEADER_WORDS;
    let mut fused = false;
    out.extend_from_slice(&code[..HEADER_WORDS]);
    let mut at = HEADER_WORDS;
    while at < code.len() {
        let count = ((code[at] >> 16) as usize).max(1);
        let w = &code[at..(at + count).min(code.len())];
        at += count;
        match code[at - count] & 0xffff {
            OP_CAPABILITY => after_capabilities = out.len() + w.len(),
            OP_EXT_INST_IMPORT if w[2..] == string(GLSL_SET) => glsl = Some(w[1]),
            // a fourth word names another encoding of the width
            OP_TYPE_FLOAT if w.len() == 3 && w[2] == 32 => f32_types.push(w[1]),
            OP_TYPE_VECTOR if f32_types.contains(&w[2]) => f32_types.push(w[1]),
            OP_EXT_INST
                if w.len() == EXT_INST_FMA_WORDS
                    && Some(w[3]) == glsl
                    && w[4] == GLSL_FMA
                    && f32_types.contains(&w[1]) =>
            {
                out.extend([op(OP_FMA_KHR, 6), w[1], w[2], w[5], w[6], w[7]]);
                fused = true;
                continue;
            }
            _ => {}
        }
        out.extend_from_slice(w);
    }
    if !fused {
        return code;
    }
    let name = string(EXTENSION);
    let declared = [
        op(OP_CAPABILITY, 2),
        CAPABILITY_FMA_KHR,
        op(OP_EXTENSION, 1 + name.len()),
    ];
    out.splice(
        after_capabilities..after_capabilities,
        declared.into_iter().chain(name),
    );
    out
}

fn op(code: u32, words: usize) -> u32 {
    (words as u32) << 16 | code
}

// a SPIR-V literal string: nul-terminated, padded to whole words
fn string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.resize((s.len() / 4 + 1) * 4, 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: [u32; HEADER_WORDS] = [0x0723_0203, 0x0001_0500, 0, 100, 0];
    const OP_MEMORY_MODEL: u32 = 14;
    const SHADER: u32 = 1;
    const GLSL_SQRT: u32 = 31;

    fn module(float_bits: u32, instruction: u32) -> Vec<u32> {
        let set = string(GLSL_SET);
        let mut code = HEADER.to_vec();
        code.extend([op(OP_CAPABILITY, 2), SHADER]);
        code.extend([op(OP_EXT_INST_IMPORT, 2 + set.len()), 1]);
        code.extend(set);
        code.extend([op(OP_MEMORY_MODEL, 3), 0, 1]);
        code.extend([op(OP_TYPE_FLOAT, 3), 2, float_bits]);
        code.extend([op(OP_TYPE_VECTOR, 4), 3, 2, 4]);
        for ty in [2, 3] {
            code.extend([op(OP_EXT_INST, 8), ty, 10 + ty, 1, instruction, 20, 21, 22]);
        }
        code
    }

    #[test]
    fn f32_fmas_become_the_extensions() {
        let before = module(32, GLSL_FMA);
        let after = fuse(before.clone());
        let mut declared = vec![
            op(OP_CAPABILITY, 2),
            CAPABILITY_FMA_KHR,
            op(OP_EXTENSION, 4),
        ];
        declared.extend(string(EXTENSION));
        let at = HEADER_WORDS + 2;
        assert_eq!(after[..at], before[..at]);
        assert_eq!(after[at..at + declared.len()], declared);
        let fmas = [
            [op(OP_FMA_KHR, 6), 2, 12, 20, 21, 22],
            [op(OP_FMA_KHR, 6), 3, 13, 20, 21, 22],
        ]
        .concat();
        let kept = &before[at..before.len() - 2 * EXT_INST_FMA_WORDS];
        assert_eq!(after[at + declared.len()..], [kept, &fmas].concat());
    }

    #[test]
    fn modules_without_f32_fmas_stay_as_they_are() {
        for code in [module(16, GLSL_FMA), module(32, GLSL_SQRT)] {
            assert_eq!(fuse(code.clone()), code);
        }
    }
}
