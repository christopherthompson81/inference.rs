// Shared math and constants for 3D Gaussian splatting (matching kernels/cuda/gsplat.cu).

const float GS_ALPHA_THRESHOLD = 1.0 / 255.0;
const float GS_MAX_ALPHA = 0.999;
const float GS_MIN_TRANSMITTANCE = 1e-4;
const float GS_EXTEND = 3.33;
const float GS_SH_C0 = 0.28209479177387814;
const uint GS_CHANNELS = 4u;
const uint GS_PACKED_STRIDE = 13u;

void gs_viewmat(vec4 vm0, vec4 vm1, vec4 vm2, out mat3 R, out vec3 t) {
    R = mat3(
        vec3(vm0.x, vm1.x, vm2.x),
        vec3(vm0.y, vm1.y, vm2.y),
        vec3(vm0.z, vm1.z, vm2.z)
    );
    t = vec3(vm0.w, vm1.w, vm2.w);
}

mat3 gs_quat_to_rotmat(vec4 q) {
    float inv = inversesqrt(dot(q, q));
    float w = q.x * inv, x = q.y * inv, y = q.z * inv, z = q.w * inv;
    float x2 = x * x, y2 = y * y, z2 = z * z;
    float xy = x * y, xz = x * z, yz = y * z;
    float wx = w * x, wy = w * y, wz = w * z;
    return mat3(
        vec3(1.0 - 2.0 * (y2 + z2), 2.0 * (xy + wz), 2.0 * (xz - wy)),
        vec3(2.0 * (xy - wz), 1.0 - 2.0 * (x2 + z2), 2.0 * (yz + wx)),
        vec3(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (x2 + y2))
    );
}

vec4 gs_quat_to_rotmat_vjp(vec4 q, mat3 v_R) {
    float inv = inversesqrt(dot(q, q));
    float w = q.x * inv, x = q.y * inv, y = q.z * inv, z = q.w * inv;
    vec4 vn = vec4(
        2.0 * (x * (v_R[1][2] - v_R[2][1]) + y * (v_R[2][0] - v_R[0][2]) + z * (v_R[0][1] - v_R[1][0])),
        2.0 * (-2.0 * x * (v_R[1][1] + v_R[2][2]) + y * (v_R[0][1] + v_R[1][0]) + z * (v_R[0][2] + v_R[2][0]) +
               w * (v_R[1][2] - v_R[2][1])),
        2.0 * (x * (v_R[0][1] + v_R[1][0]) - 2.0 * y * (v_R[0][0] + v_R[2][2]) + z * (v_R[1][2] + v_R[2][1]) +
               w * (v_R[2][0] - v_R[0][2])),
        2.0 * (x * (v_R[0][2] + v_R[2][0]) + y * (v_R[1][2] + v_R[2][1]) - 2.0 * z * (v_R[0][0] + v_R[1][1]) +
               w * (v_R[0][1] - v_R[1][0]))
    );
    vec4 qn = vec4(w, x, y, z);
    float d = dot(vn, qn);
    return (vn - d * qn) * inv;
}

mat3 gs_diag(vec3 s) {
    return mat3(
        vec3(s.x, 0.0, 0.0),
        vec3(0.0, s.y, 0.0),
        vec3(0.0, 0.0, s.z)
    );
}

mat2 gs_inverse2(mat2 a) {
    float inv_det = 1.0 / (a[0][0] * a[1][1] - a[1][0] * a[0][1]);
    return mat2(
        vec2(a[1][1] * inv_det, -a[0][1] * inv_det),
        vec2(-a[1][0] * inv_det, a[0][0] * inv_det)
    );
}

struct GsPersp {
    float rz, rz2, tx, ty, lim_x_pos, lim_x_neg, lim_y_pos, lim_y_neg;
    mat3x2 J;
};

GsPersp gs_persp(vec3 p, float fx, float fy, float cx, float cy, uint w, uint h) {
    GsPersp o;
    float fw = float(w), fh = float(h);
    float tan_fovx = 0.5 * fw / fx, tan_fovy = 0.5 * fh / fy;
    o.lim_x_pos = (fw - cx) / fx + 0.3 * tan_fovx;
    o.lim_x_neg = cx / fx + 0.3 * tan_fovx;
    o.lim_y_pos = (fh - cy) / fy + 0.3 * tan_fovy;
    o.lim_y_neg = cy / fy + 0.3 * tan_fovy;
    o.rz = 1.0 / p.z;
    o.rz2 = o.rz * o.rz;
    o.tx = p.z * clamp(p.x * o.rz, -o.lim_x_neg, o.lim_x_pos);
    o.ty = p.z * clamp(p.y * o.rz, -o.lim_y_neg, o.lim_y_pos);
    o.J = mat3x2(
        vec2(fx * o.rz, 0.0),
        vec2(0.0, fy * o.rz),
        vec2(-fx * o.tx * o.rz2, -fy * o.ty * o.rz2)
    );
    return o;
}

void gs_tile_rect(ivec2 rad, vec2 m2d, uint tile_size, uint tile_width, uint tile_height, out uvec2 lo, out uvec2 hi) {
    float inv_ts = 1.0 / float(tile_size);
    float trx = float(rad.x) * inv_ts;
    float try_ = float(rad.y) * inv_ts;
    float tx = m2d.x * inv_ts;
    float ty = m2d.y * inv_ts;
    lo.x = uint(clamp(int(floor(tx - trx)), 0, int(tile_width)));
    lo.y = uint(clamp(int(floor(ty - try_)), 0, int(tile_height)));
    hi.x = uint(clamp(int(ceil(tx + trx)), 0, int(tile_width)));
    hi.y = uint(clamp(int(ceil(ty + try_)), 0, int(tile_height)));
}
