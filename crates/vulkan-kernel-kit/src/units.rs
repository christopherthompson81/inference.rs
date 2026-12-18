use std::fmt;

use ash::vk;

// SPIR-V opcodes and operands the unit scan reads
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_COMPOSITE: u32 = 44;
const OP_SPEC_CONSTANT: u32 = 50;
const OP_SPEC_CONSTANT_COMPOSITE: u32 = 51;
const OP_EXECUTION_MODE: u32 = 16;
const OP_DECORATE: u32 = 71;
const MODE_LOCAL_SIZE: u32 = 17;
const MODE_LOCAL_SIZE_ID: u32 = 38;
const DECORATION_SPEC_ID: u32 = 1;
const DECORATION_BUILT_IN: u32 = 11;
const BUILT_IN_WORKGROUP_SIZE: u32 = 25;
const OP_SDOT: u32 = 4450;
const OP_SUDOT_ACC_SAT: u32 = 4455;
const OP_TYPE_COOPERATIVE_MATRIX: u32 = 4456;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_MATRIX: u32 = 24;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_VARIABLE: u32 = 59;
const STORAGE_WORKGROUP: u32 = 4;
const OP_SPEC_CONSTANT_TRUE: u32 = 48;
const OP_SPEC_CONSTANT_FALSE: u32 = 49;
const OP_SPEC_CONSTANT_OP: u32 = 52;
const OP_I_ADD: u32 = 128;
const OP_I_SUB: u32 = 130;
const OP_I_MUL: u32 = 132;
const OP_U_DIV: u32 = 134;
const OP_LOGICAL_NOT: u32 = 168;
const OP_SELECT: u32 = 169;
const OP_I_EQUAL: u32 = 170;
const OP_U_GREATER_THAN: u32 = 172;
const SCOPE_WORKGROUP: u32 = 2;
const FP_ENCODING_BFLOAT16: u32 = 0;
const FP_ENCODING_E4M3: u32 = 4214;
const FP_ENCODING_E5M2: u32 = 4215;
const MATRIX_USE_A: u32 = 0;
const MATRIX_USE_ACCUMULATOR: u32 = 2;

/// A value type a kernel computes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Element {
    E4m3,
    E5m2,
    I8,
    U8,
    F16,
    Bf16,
    I32,
    U32,
    F32,
}

impl Element {
    /// The cooperative-matrix component type, where the kit knows it.
    pub fn from_component(component: vk::ComponentTypeKHR) -> Option<Self> {
        Some(match component.as_raw() {
            x if x == vk::ComponentTypeKHR::FLOAT16.as_raw() => Self::F16,
            x if x == vk::ComponentTypeKHR::FLOAT32.as_raw() => Self::F32,
            x if x == vk::ComponentTypeKHR::SINT8.as_raw() => Self::I8,
            x if x == vk::ComponentTypeKHR::UINT8.as_raw() => Self::U8,
            x if x == vk::ComponentTypeKHR::SINT32.as_raw() => Self::I32,
            x if x == vk::ComponentTypeKHR::UINT32.as_raw() => Self::U32,
            COMPONENT_BFLOAT16 => Self::Bf16,
            COMPONENT_E4M3 => Self::E4m3,
            COMPONENT_E5M2 => Self::E5m2,
            _ => return None,
        })
    }

    pub fn bits(self) -> u32 {
        match self {
            Self::E4m3 | Self::E5m2 | Self::I8 | Self::U8 => 8,
            Self::F16 | Self::Bf16 => 16,
            Self::I32 | Self::U32 | Self::F32 => 32,
        }
    }

    pub fn is_integer(self) -> bool {
        matches!(self, Self::I8 | Self::U8 | Self::I32 | Self::U32)
    }

    /// Its GLSL type name.
    pub fn glsl(self) -> &'static str {
        match self {
            Self::E4m3 => "floate4m3_t",
            Self::E5m2 => "floate5m2_t",
            Self::I8 => "int8_t",
            Self::U8 => "uint8_t",
            Self::F16 => "float16_t",
            Self::Bf16 => "bfloat16_t",
            Self::I32 => "int32_t",
            Self::U32 => "uint32_t",
            Self::F32 => "float",
        }
    }

    // `v` (a small integer: |v| <= 4) in this type's bits, exact in every type
    #[cfg(feature = "bench")]
    pub(crate) fn small_int_bits(self, v: i32) -> u32 {
        // exponent and mantissa widths of each float type
        let float = |exponent: u32, mantissa: u32| -> u32 {
            if v == 0 {
                return 0;
            }
            let sign = if v < 0 { 1 << (exponent + mantissa) } else { 0 };
            let a = v.unsigned_abs();
            let e = 31 - a.leading_zeros();
            let bias = (1 << (exponent - 1)) - 1;
            sign | ((e + bias) << mantissa) | ((a - (1 << e)) << (mantissa - e))
        };
        match self {
            Self::E4m3 => float(4, 3),
            Self::E5m2 => float(5, 2),
            Self::F16 => float(5, 10),
            Self::Bf16 => float(8, 7),
            Self::F32 => float(8, 23),
            Self::I8 | Self::U8 => v as u8 as u32,
            Self::I32 | Self::U32 => v as u32,
        }
    }

    // a value of this type, `bits` wide, as f64
    #[cfg(feature = "bench")]
    pub(crate) fn decode(self, bits: u32) -> f64 {
        match self {
            Self::F32 => f64::from(f32::from_bits(bits)),
            Self::F16 => {
                let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
                let e = ((bits >> 10) & 0x1f) as i32;
                let m = f64::from(bits & 0x3ff);
                sign * match e {
                    0 => m * 2f64.powi(-24),
                    31 => f64::INFINITY,
                    _ => (1.0 + m / 1024.0) * 2f64.powi(e - 15),
                }
            }
            Self::I32 => f64::from(bits as i32),
            Self::U32 => f64::from(bits),
            _ => f64::NAN,
        }
    }

    // the step one rounding of a value of this type may move it by, relative to the value; integers round nothing
    #[cfg(feature = "bench")]
    pub(crate) fn epsilon(self) -> f64 {
        match self {
            Self::F32 => f64::from(f32::EPSILON),
            Self::F16 => 2f64.powi(-10),
            Self::Bf16 => 2f64.powi(-7),
            Self::E4m3 => 2f64.powi(-3),
            Self::E5m2 => 2f64.powi(-2),
            Self::I8 | Self::U8 | Self::I32 | Self::U32 => 0.0,
        }
    }
}

const COMPONENT_BFLOAT16: i32 = 1_000_141_000;
const COMPONENT_E4M3: i32 = 1_000_491_002;
const COMPONENT_E5M2: i32 = 1_000_491_003;

impl fmt::Display for Element {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::E4m3 => "e4m3",
            Self::E5m2 => "e5m2",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::F32 => "f32",
        })
    }
}

/// What a kernel's multiply-adds run on, which sets the peak it is read against.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Unit {
    /// Scalar f32 fused multiply-adds.
    #[default]
    Fma,
    /// Packed int8 dot products (4 multiply-adds an instruction).
    Dot,
    /// A transfer command (a copy or fill), on the copy engines rather than the shader cores.
    Transfer,
    /// Cooperative matrices: `operand` inputs into `accumulator` sums.
    Matrix {
        operand: Element,
        accumulator: Element,
    },
}

/// A compute shader's invocations a workgroup, from its SPIR-V with `values` for specialization constants 0..: a
/// `WorkgroupSize` built-in's components where it declares one, else its `LocalSizeId` or `LocalSize` execution mode.
pub(crate) fn workgroup_threads(code: &[u32], values: &[u32]) -> Option<u32> {
    use std::collections::HashMap;
    let mut spec_ids: HashMap<u32, u32> = HashMap::new();
    let mut scalars: HashMap<u32, u32> = HashMap::new();
    let mut composites: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut built_in = None;
    let mut mode: Option<(u32, Vec<u32>)> = None;
    let mut at = 5;
    while at < code.len() {
        let count = ((code[at] >> 16) as usize).max(1);
        let op = code[at] & 0xffff;
        let w = &code[at..(at + count).min(code.len())];
        match op {
            OP_EXECUTION_MODE
                if w.len() >= 6 && matches!(w[2], MODE_LOCAL_SIZE | MODE_LOCAL_SIZE_ID) =>
            {
                mode = Some((w[2], w[3..6].to_vec()));
            }
            OP_DECORATE if w.len() >= 4 && w[2] == DECORATION_SPEC_ID => {
                spec_ids.insert(w[1], w[3]);
            }
            OP_DECORATE
                if w.len() >= 4
                    && w[2] == DECORATION_BUILT_IN
                    && w[3] == BUILT_IN_WORKGROUP_SIZE =>
            {
                built_in = Some(w[1]);
            }
            OP_CONSTANT | OP_SPEC_CONSTANT if w.len() >= 4 => {
                scalars.insert(w[2], w[3]);
            }
            OP_CONSTANT_COMPOSITE | OP_SPEC_CONSTANT_COMPOSITE if w.len() >= 6 => {
                composites.insert(w[2], w[3..6].to_vec());
            }
            _ => {}
        }
        at += count;
    }
    let value = |id: u32| {
        spec_ids
            .get(&id)
            .and_then(|&spec| values.get(spec as usize).copied())
            .or_else(|| scalars.get(&id).copied())
    };
    let ids = match (built_in.and_then(|id| composites.get(&id)), &mode) {
        (Some(ids), _) => ids.clone(),
        (None, Some((MODE_LOCAL_SIZE_ID, ids))) => ids.clone(),
        (None, Some((_, sizes))) => return Some(sizes.iter().product()),
        (None, None) => return None,
    };
    ids.into_iter().map(value).product::<Option<u32>>()
}

/// A compute shader's shared memory, from its SPIR-V with `values` for specialization constants 0..
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SharedMemory {
    /// Its workgroup variables' bytes, packed, as the validation layers count them (none where an array's length is
    /// a specialization constant expression).
    pub bytes: Option<u64>,
    /// It declares workgroup-scope cooperative matrices (VK_NV_cooperative_matrix2), whose shared memory the driver
    /// reserves out of the device's.
    pub workgroup_matrices: bool,
}

pub(crate) fn shared_memory(code: &[u32], values: &[u32]) -> SharedMemory {
    use std::collections::HashMap;
    let mut spec_ids: HashMap<u32, u32> = HashMap::new();
    let mut scalars: HashMap<u32, u32> = HashMap::new();
    let mut types: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut pointers: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut variables: Vec<u32> = Vec::new();
    let mut matrix_scopes: Vec<u32> = Vec::new();
    let mut spec_ops: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut at = 5;
    while at < code.len() {
        let count = ((code[at] >> 16) as usize).max(1);
        let op = code[at] & 0xffff;
        let w = &code[at..(at + count).min(code.len())];
        match op {
            OP_DECORATE if w.len() >= 4 && w[2] == DECORATION_SPEC_ID => {
                spec_ids.insert(w[1], w[3]);
            }
            OP_CONSTANT | OP_SPEC_CONSTANT if w.len() >= 4 => {
                scalars.insert(w[2], w[3]);
            }
            OP_SPEC_CONSTANT_TRUE | OP_SPEC_CONSTANT_FALSE if w.len() >= 3 => {
                scalars.insert(w[2], u32::from(op == OP_SPEC_CONSTANT_TRUE));
            }
            OP_SPEC_CONSTANT_OP if w.len() >= 4 => {
                spec_ops.insert(w[2], w[3..].to_vec());
            }
            OP_TYPE_BOOL | OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_VECTOR | OP_TYPE_MATRIX
            | OP_TYPE_ARRAY | OP_TYPE_STRUCT
                if w.len() >= 2 =>
            {
                types.insert(w[1], w.to_vec());
            }
            OP_TYPE_COOPERATIVE_MATRIX if w.len() >= 4 => {
                matrix_scopes.push(w[3]);
            }
            OP_TYPE_POINTER if w.len() >= 4 => {
                pointers.insert(w[1], (w[2], w[3]));
            }
            OP_VARIABLE if w.len() >= 4 && w[3] == STORAGE_WORKGROUP => {
                variables.push(w[1]);
            }
            _ => {}
        }
        at += count;
    }
    // a constant's value: a specialization constant's given or default, or the integer ops lengths are made of
    fn evaluate(
        id: u32,
        spec_ids: &HashMap<u32, u32>,
        scalars: &HashMap<u32, u32>,
        spec_ops: &HashMap<u32, Vec<u32>>,
        values: &[u32],
    ) -> Option<u32> {
        if let Some(v) = spec_ids
            .get(&id)
            .and_then(|&spec| values.get(spec as usize).copied())
            .or_else(|| scalars.get(&id).copied())
        {
            return Some(v);
        }
        let ops = spec_ops.get(&id)?;
        let arg = |i: usize| evaluate(*ops.get(i)?, spec_ids, scalars, spec_ops, values);
        Some(match ops[0] {
            OP_I_ADD => arg(1)?.wrapping_add(arg(2)?),
            OP_I_SUB => arg(1)?.wrapping_sub(arg(2)?),
            OP_I_MUL => arg(1)?.wrapping_mul(arg(2)?),
            OP_U_DIV => arg(1)?.checked_div(arg(2)?)?,
            OP_LOGICAL_NOT => u32::from(arg(1)? == 0),
            OP_I_EQUAL => u32::from(arg(1)? == arg(2)?),
            OP_U_GREATER_THAN => u32::from(arg(1)? > arg(2)?),
            OP_SELECT => {
                if arg(1)? != 0 {
                    arg(2)?
                } else {
                    arg(3)?
                }
            }
            _ => return None,
        })
    }
    let value = |id: u32| evaluate(id, &spec_ids, &scalars, &spec_ops, values);
    fn size(
        id: u32,
        types: &HashMap<u32, Vec<u32>>,
        value: &dyn Fn(u32) -> Option<u32>,
    ) -> Option<u64> {
        let w = types.get(&id)?;
        match w[0] & 0xffff {
            OP_TYPE_BOOL => Some(4),
            OP_TYPE_INT | OP_TYPE_FLOAT => Some(u64::from(*w.get(2)?) / 8),
            OP_TYPE_VECTOR | OP_TYPE_MATRIX => {
                Some(size(*w.get(2)?, types, value)? * u64::from(*w.get(3)?))
            }
            OP_TYPE_ARRAY => Some(size(*w.get(2)?, types, value)? * u64::from(value(*w.get(3)?)?)),
            OP_TYPE_STRUCT => w[2..].iter().map(|&m| size(m, types, value)).sum(),
            _ => None,
        }
    }
    let bytes = variables
        .iter()
        .map(|&pointer| {
            let &(_, pointee) = pointers.get(&pointer)?;
            size(pointee, &types, &value)
        })
        .sum();
    SharedMemory {
        bytes,
        workgroup_matrices: matrix_scopes
            .iter()
            .any(|&scope| value(scope) == Some(SCOPE_WORKGROUP)),
    }
}

impl Unit {
    /// From a shader's SPIR-V words: the matrix types it multiplies (the widest operand and accumulator where it
    /// declares several), else int8 dot products where it takes any, else f32 FMA.
    pub fn of_spirv(code: &[u32]) -> Self {
        use std::collections::HashMap;
        let mut elements: HashMap<u32, Element> = HashMap::new();
        let mut constants: HashMap<u32, u32> = HashMap::new();
        let mut matrices: Vec<(u32, u32)> = Vec::new();
        let mut dot = false;
        let mut at = 5;
        while at < code.len() {
            let count = ((code[at] >> 16) as usize).max(1);
            let op = code[at] & 0xffff;
            let w = &code[at..(at + count).min(code.len())];
            match op {
                OP_TYPE_INT if w.len() >= 4 => {
                    let element = match (w[2], w[3]) {
                        (8, 0) => Some(Element::U8),
                        (8, _) => Some(Element::I8),
                        (32, 0) => Some(Element::U32),
                        (32, _) => Some(Element::I32),
                        _ => None,
                    };
                    if let Some(element) = element {
                        elements.insert(w[1], element);
                    }
                }
                OP_TYPE_FLOAT if w.len() >= 3 => {
                    let element = match (w[2], w.get(3).copied()) {
                        (32, None) => Some(Element::F32),
                        (16, None) => Some(Element::F16),
                        (16, Some(FP_ENCODING_BFLOAT16)) => Some(Element::Bf16),
                        (8, Some(FP_ENCODING_E4M3)) => Some(Element::E4m3),
                        (8, Some(FP_ENCODING_E5M2)) => Some(Element::E5m2),
                        _ => None,
                    };
                    if let Some(element) = element {
                        elements.insert(w[1], element);
                    }
                }
                OP_CONSTANT if w.len() >= 4 => {
                    constants.insert(w[2], w[3]);
                }
                OP_TYPE_COOPERATIVE_MATRIX if w.len() >= 7 => matrices.push((w[2], w[6])),
                OP_SDOT..=OP_SUDOT_ACC_SAT => dot = true,
                _ => {}
            }
            at += count;
        }
        let widest = |wanted: u32| {
            matrices
                .iter()
                .filter(|&&(_, usage)| constants.get(&usage) == Some(&wanted))
                .filter_map(|(component, _)| elements.get(component).copied())
                .max_by_key(|e| (e.bits(), *e))
        };
        match (widest(MATRIX_USE_A), widest(MATRIX_USE_ACCUMULATOR)) {
            (Some(operand), Some(accumulator)) => Self::Matrix {
                operand,
                accumulator,
            },
            _ if dot => Self::Dot,
            _ => Self::Fma,
        }
    }
}

impl fmt::Display for Unit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fma => f.write_str("f32 FMA"),
            Self::Dot => f.write_str("int8 dot"),
            Self::Transfer => f.write_str("transfer"),
            Self::Matrix {
                operand,
                accumulator,
            } => write!(f, "{operand}>{accumulator} matrix"),
        }
    }
}

#[cfg(all(test, feature = "bench"))]
mod tests {
    use super::*;

    // small integers decode back from their bits in every float type the checks pack
    #[test]
    fn small_ints_are_exact_in_every_float_type() {
        assert_eq!(Element::F16.small_int_bits(3), 0x4200);
        assert_eq!(Element::Bf16.small_int_bits(-2), 0xc000);
        assert_eq!(Element::E4m3.small_int_bits(3), 0x44);
        assert_eq!(Element::E5m2.small_int_bits(4), 0x44);
        assert_eq!(Element::F32.small_int_bits(4), 4f32.to_bits());
        assert_eq!(Element::F16.decode(Element::F16.small_int_bits(-4)), -4.0);
    }
}
