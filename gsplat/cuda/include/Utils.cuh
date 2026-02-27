#define GLM_ENABLE_EXPERIMENTAL
#pragma once

#include "Common.h"
#include "auxiliary.h"
#include <glm/gtx/pca.hpp>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace gsplat {

namespace cg = cooperative_groups;

///////////////////////////////
// Coordinate Transformations
///////////////////////////////

// Transforms a 3D position from world coordinates to camera coordinates.
// [R | t] is the world-to-camera transformation.
inline __device__ void posW2C(
    const mat3 R,
    const vec3 t,
    const vec3 pW, // Input position in world coordinates
    vec3 &pC       // Output position in camera coordinates
) {
    pC = R * pW + t;
}

// Computes the vector-Jacobian product (VJP) for posW2C.
// This function computes gradients of the transformation with respect to
// inputs.
inline __device__ void posW2C_VJP(
    // Forward inputs
    const mat3 R,
    const vec3 t,
    const vec3 pW, // Input position in world coordinates
    // Gradient output
    const vec3 v_pC, // Gradient of the output position in camera coordinates
    // Gradient inputs (to be accumulated)
    mat3 &v_R, // Gradient w.r.t. R
    vec3 &v_t, // Gradient w.r.t. t
    vec3 &v_pW // Gradient w.r.t. pW
) {
    // Using the rule for differentiating a linear transformation:
    // For D = W * X, G = dL/dD
    // dL/dW = G * X^T, dL/dX = W^T * G
    v_R += glm::outerProduct(v_pC, pW);
    v_t += v_pC;
    v_pW += glm::transpose(R) * v_pC;
}

// Transforms a covariance matrix from world coordinates to camera coordinates.
inline __device__ void covarW2C(
    const mat3 R,
    const mat3 covarW, // Input covariance matrix in world coordinates
    mat3 &covarC       // Output covariance matrix in camera coordinates
) {
    covarC = R * covarW * glm::transpose(R);
}

// Computes the vector-Jacobian product (VJP) for covarW2C.
// This function computes gradients of the transformation with respect to
// inputs.
inline __device__ void covarW2C_VJP(
    // Forward inputs
    const mat3 R,
    const mat3 covarW, // Input covariance matrix in world coordinates
    // Gradient output
    const mat3 v_covarC, // Gradient of the output covariance matrix in camera
                         // coordinates
    // Gradient inputs (to be accumulated)
    mat3 &v_R,     // Gradient w.r.t. rotation matrix
    mat3 &v_covarW // Gradient w.r.t. world covariance matrix
) {
    // Using the rule for differentiating quadratic forms:
    // For D = W * X * W^T, G = dL/dD
    // dL/dX = W^T * G * W
    // dL/dW = G * W * X^T + G^T * W * X
    v_R += v_covarC * R * glm::transpose(covarW) +
           glm::transpose(v_covarC) * R * covarW;
    v_covarW += glm::transpose(R) * v_covarC * R;
}

///////////////////////////////
// Reduce
///////////////////////////////

template <uint32_t DIM, class WarpT>
inline __device__ void warpSum(float *val, WarpT &warp) {
#pragma unroll
    for (uint32_t i = 0; i < DIM; i++) {
        val[i] = cg::reduce(warp, val[i], cg::plus<float>());
    }
}

template <class WarpT> inline __device__ void warpSum(float &val, WarpT &warp) {
    val = cg::reduce(warp, val, cg::plus<float>());
}

template <class WarpT> inline __device__ void warpSum(vec4 &val, WarpT &warp) {
    val.x = cg::reduce(warp, val.x, cg::plus<float>());
    val.y = cg::reduce(warp, val.y, cg::plus<float>());
    val.z = cg::reduce(warp, val.z, cg::plus<float>());
    val.w = cg::reduce(warp, val.w, cg::plus<float>());
}

template <class WarpT> inline __device__ void warpSum(vec3 &val, WarpT &warp) {
    val.x = cg::reduce(warp, val.x, cg::plus<float>());
    val.y = cg::reduce(warp, val.y, cg::plus<float>());
    val.z = cg::reduce(warp, val.z, cg::plus<float>());
}

template <class WarpT> inline __device__ void warpSum(vec2 &val, WarpT &warp) {
    val.x = cg::reduce(warp, val.x, cg::plus<float>());
    val.y = cg::reduce(warp, val.y, cg::plus<float>());
}

template <class WarpT> inline __device__ void warpSum(mat4 &val, WarpT &warp) {
    warpSum(val[0], warp);
    warpSum(val[1], warp);
    warpSum(val[2], warp);
    warpSum(val[3], warp);
}

template <class WarpT> inline __device__ void warpSum(mat3 &val, WarpT &warp) {
    warpSum(val[0], warp);
    warpSum(val[1], warp);
    warpSum(val[2], warp);
}

template <class WarpT> inline __device__ void warpSum(mat2 &val, WarpT &warp) {
    warpSum(val[0], warp);
    warpSum(val[1], warp);
}

template <class WarpT> inline __device__ void warpMax(float &val, WarpT &warp) {
    val = cg::reduce(warp, val, cg::greater<float>());
}

///////////////////////////////
// Quaternion
///////////////////////////////

inline __device__ mat3 quat_to_rotmat(const vec4 quat) {
    float w = quat[0], x = quat[1], y = quat[2], z = quat[3];
    // normalize
    float inv_norm = rsqrt(x * x + y * y + z * z + w * w);
    x *= inv_norm;
    y *= inv_norm;
    z *= inv_norm;
    w *= inv_norm;
    float x2 = x * x, y2 = y * y, z2 = z * z;
    float xy = x * y, xz = x * z, yz = y * z;
    float wx = w * x, wy = w * y, wz = w * z;
    return mat3(
        (1.f - 2.f * (y2 + z2)),
        (2.f * (xy + wz)),
        (2.f * (xz - wy)), // 1st col
        (2.f * (xy - wz)),
        (1.f - 2.f * (x2 + z2)),
        (2.f * (yz + wx)), // 2nd col
        (2.f * (xz + wy)),
        (2.f * (yz - wx)),
        (1.f - 2.f * (x2 + y2)) // 3rd col
    );
}

inline __device__ void
quat_to_rotmat_vjp(const vec4 quat, const mat3 v_R, vec4 &v_quat) {
    float w = quat[0], x = quat[1], y = quat[2], z = quat[3];
    // normalize
    float inv_norm = rsqrt(x * x + y * y + z * z + w * w);
    x *= inv_norm;
    y *= inv_norm;
    z *= inv_norm;
    w *= inv_norm;
    vec4 v_quat_n = vec4(
        2.f * (x * (v_R[1][2] - v_R[2][1]) + y * (v_R[2][0] - v_R[0][2]) +
               z * (v_R[0][1] - v_R[1][0])),
        2.f *
            (-2.f * x * (v_R[1][1] + v_R[2][2]) + y * (v_R[0][1] + v_R[1][0]) +
             z * (v_R[0][2] + v_R[2][0]) + w * (v_R[1][2] - v_R[2][1])),
        2.f * (x * (v_R[0][1] + v_R[1][0]) - 2.f * y * (v_R[0][0] + v_R[2][2]) +
               z * (v_R[1][2] + v_R[2][1]) + w * (v_R[2][0] - v_R[0][2])),
        2.f * (x * (v_R[0][2] + v_R[2][0]) + y * (v_R[1][2] + v_R[2][1]) -
               2.f * z * (v_R[0][0] + v_R[1][1]) + w * (v_R[0][1] - v_R[1][0]))
    );

    vec4 quat_n = vec4(w, x, y, z);
    v_quat += (v_quat_n - glm::dot(v_quat_n, quat_n) * quat_n) * inv_norm;
}

inline __device__ void quat_scale_to_covar_preci(
    const vec4 quat,
    const vec3 scale,
    // optional outputs
    mat3 *covar,
    mat3 *preci
) {
    mat3 R = quat_to_rotmat(quat);
    if (covar != nullptr) {
        // C = R * S * S * Rt
        mat3 S =
            mat3(scale[0], 0.f, 0.f, 0.f, scale[1], 0.f, 0.f, 0.f, scale[2]);
        mat3 M = R * S;
        *covar = M * glm::transpose(M);
    }
    if (preci != nullptr) {
        // P = R * S^-1 * S^-1 * Rt
        mat3 S = mat3(
            1.0f / scale[0],
            0.f,
            0.f,
            0.f,
            1.0f / scale[1],
            0.f,
            0.f,
            0.f,
            1.0f / scale[2]
        );
        mat3 M = R * S;
        *preci = M * glm::transpose(M);
    }
}

inline __device__ void quat_scale_to_covar_vjp(
    // fwd inputs
    const vec4 quat,
    const vec3 scale,
    // precompute
    const mat3 R,
    // grad outputs
    const mat3 v_covar,
    // grad inputs
    vec4 &v_quat,
    vec3 &v_scale
) {
    float w = quat[0], x = quat[1], y = quat[2], z = quat[3];
    float sx = scale[0], sy = scale[1], sz = scale[2];

    // M = R * S
    mat3 S = mat3(sx, 0.f, 0.f, 0.f, sy, 0.f, 0.f, 0.f, sz);
    mat3 M = R * S;

    // https://math.stackexchange.com/a/3850121
    // for D = W * X, G = df/dD
    // df/dW = G * XT, df/dX = WT * G
    // so
    // for D = M * Mt,
    // df/dM = df/dM + df/dMt = G * M + (Mt * G)t = G * M + Gt * M
    mat3 v_M = (v_covar + glm::transpose(v_covar)) * M;
    mat3 v_R = v_M * S;

    // grad for (quat, scale) from covar
    quat_to_rotmat_vjp(quat, v_R, v_quat);

    v_scale[0] +=
        R[0][0] * v_M[0][0] + R[0][1] * v_M[0][1] + R[0][2] * v_M[0][2];
    v_scale[1] +=
        R[1][0] * v_M[1][0] + R[1][1] * v_M[1][1] + R[1][2] * v_M[1][2];
    v_scale[2] +=
        R[2][0] * v_M[2][0] + R[2][1] * v_M[2][1] + R[2][2] * v_M[2][2];
}

inline __device__ void quat_scale_to_preci_vjp(
    // fwd inputs
    const vec4 quat,
    const vec3 scale,
    // precompute
    const mat3 R,
    // grad outputs
    const mat3 v_preci,
    // grad inputs
    vec4 &v_quat,
    vec3 &v_scale
) {
    float w = quat[0], x = quat[1], y = quat[2], z = quat[3];
    float sx = 1.0f / scale[0], sy = 1.0f / scale[1], sz = 1.0f / scale[2];

    // M = R * S
    mat3 S = mat3(sx, 0.f, 0.f, 0.f, sy, 0.f, 0.f, 0.f, sz);
    mat3 M = R * S;

    // https://math.stackexchange.com/a/3850121
    // for D = W * X, G = df/dD
    // df/dW = G * XT, df/dX = WT * G
    // so
    // for D = M * Mt,
    // df/dM = df/dM + df/dMt = G * M + (Mt * G)t = G * M + Gt * M
    mat3 v_M = (v_preci + glm::transpose(v_preci)) * M;
    mat3 v_R = v_M * S;

    // grad for (quat, scale) from preci
    quat_to_rotmat_vjp(quat, v_R, v_quat);

    v_scale[0] +=
        -sx * sx *
        (R[0][0] * v_M[0][0] + R[0][1] * v_M[0][1] + R[0][2] * v_M[0][2]);
    v_scale[1] +=
        -sy * sy *
        (R[1][0] * v_M[1][0] + R[1][1] * v_M[1][1] + R[1][2] * v_M[1][2]);
    v_scale[2] +=
        -sz * sz *
        (R[2][0] * v_M[2][0] + R[2][1] * v_M[2][1] + R[2][2] * v_M[2][2]);
}

inline __device__ void quat_scale_to_covar_preci_half(
    const vec4 quat,
    const vec3 scale,
    // optional outputs
    mat3 *covar_half,
    mat3 *preci_half
) {
    mat3 R = quat_to_rotmat(quat);
    if (covar_half != nullptr) {
        // C = R * S
        mat3 S =
            mat3(scale[0], 0.f, 0.f, 0.f, scale[1], 0.f, 0.f, 0.f, scale[2]);
        *covar_half = R * S;
    }
    if (preci_half != nullptr) {
        // P = R * S^-1
        mat3 S = mat3(
            1.0f / scale[0],
            0.f,
            0.f,
            0.f,
            1.0f / scale[1],
            0.f,
            0.f,
            0.f,
            1.0f / scale[2]
        );
        *preci_half = R * S;
    }
}

inline __device__ void quat_scale_to_preci_half_vjp(
    // fwd inputs
    const vec4 quat,
    const vec3 scale,
    // precompute
    const mat3 R,
    // grad outputs
    const mat3 v_M, // M is perci_half
    // grad inputs
    vec4 &v_quat,
    vec3 &v_scale
) {
    float w = quat[0], x = quat[1], y = quat[2], z = quat[3];
    float sx = 1.0f / scale[0], sy = 1.0f / scale[1], sz = 1.0f / scale[2];

    // M = R * S
    mat3 S = mat3(sx, 0.f, 0.f, 0.f, sy, 0.f, 0.f, 0.f, sz);
    mat3 v_R = v_M * S;

    // grad for (quat, scale) from preci
    quat_to_rotmat_vjp(quat, v_R, v_quat);

    v_scale[0] +=
        -sx * sx *
        (R[0][0] * v_M[0][0] + R[0][1] * v_M[0][1] + R[0][2] * v_M[0][2]);
    v_scale[1] +=
        -sy * sy *
        (R[1][0] * v_M[1][0] + R[1][1] * v_M[1][1] + R[1][2] * v_M[1][2]);
    v_scale[2] +=
        -sz * sz *
        (R[2][0] * v_M[2][0] + R[2][1] * v_M[2][1] + R[2][2] * v_M[2][2]);
}

///////////////////////////////
// Misc
///////////////////////////////

inline __device__ void
inverse_vjp(const mat2 Minv, const mat2 v_Minv, mat2 &v_M) {
    // P = M^-1
    // df/dM = -P * df/dP * P
    v_M += -Minv * v_Minv * Minv;
}

inline __device__ float
add_blur(const float eps2d, mat2 &covar, float &compensation) {
    float det_orig = covar[0][0] * covar[1][1] - covar[0][1] * covar[1][0];
    covar[0][0] += eps2d;
    covar[1][1] += eps2d;
    float det_blur = covar[0][0] * covar[1][1] - covar[0][1] * covar[1][0];
    compensation = sqrt(max(0.f, det_orig / det_blur));
    return det_blur;
}

inline __device__ void add_blur_vjp(
    const float eps2d,
    const mat2 conic_blur,
    const float compensation,
    const float v_compensation,
    mat2 &v_covar
) {
    // comp = sqrt(det(covar) / det(covar_blur))

    // d [det(M)] / d M = adj(M)
    // d [det(M + aI)] / d M  = adj(M + aI) = adj(M) + a * I
    // d [det(M) / det(M + aI)] / d M
    // = (det(M + aI) * adj(M) - det(M) * adj(M + aI)) / (det(M + aI))^2
    // = adj(M) / det(M + aI) - adj(M + aI) / det(M + aI) * comp^2
    // = (adj(M) - adj(M + aI) * comp^2) / det(M + aI)
    // given that adj(M + aI) = adj(M) + a * I
    // = (adj(M + aI) - aI - adj(M + aI) * comp^2) / det(M + aI)
    // given that adj(M) / det(M) = inv(M)
    // = (1 - comp^2) * inv(M + aI) - aI / det(M + aI)
    // given det(inv(M)) = 1 / det(M)
    // = (1 - comp^2) * inv(M + aI) - aI * det(inv(M + aI))
    // = (1 - comp^2) * conic_blur - aI * det(conic_blur)

    float det_conic_blur = conic_blur[0][0] * conic_blur[1][1] -
                           conic_blur[0][1] * conic_blur[1][0];
    float v_sqr_comp = v_compensation * 0.5 / (compensation + 1e-6);
    float one_minus_sqr_comp = 1 - compensation * compensation;
    v_covar[0][0] += v_sqr_comp * (one_minus_sqr_comp * conic_blur[0][0] -
                                   eps2d * det_conic_blur);
    v_covar[0][1] += v_sqr_comp * (one_minus_sqr_comp * conic_blur[0][1]);
    v_covar[1][0] += v_sqr_comp * (one_minus_sqr_comp * conic_blur[1][0]);
    v_covar[1][1] += v_sqr_comp * (one_minus_sqr_comp * conic_blur[1][1] -
                                   eps2d * det_conic_blur);
}

///////////////////////////////
// Projection Related
///////////////////////////////

inline __device__ void ortho_proj(
    // inputs
    const vec3 mean3d,
    const mat3 cov3d,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const uint32_t width,
    const uint32_t height,
    // outputs
    mat2 &cov2d,
    vec2 &mean2d
) {
    float x = mean3d[0], y = mean3d[1], z = mean3d[2];

    // mat3x2 is 3 columns x 2 rows.
    mat3x2 J = mat3x2(
        fx,
        0.f, // 1st column
        0.f,
        fy, // 2nd column
        0.f,
        0.f // 3rd column
    );
    cov2d = J * cov3d * glm::transpose(J);
    mean2d = vec2({fx * x + cx, fy * y + cy});
}

inline __device__ void ortho_proj_vjp(
    // fwd inputs
    const vec3 mean3d,
    const mat3 cov3d,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const uint32_t width,
    const uint32_t height,
    // grad outputs
    const mat2 v_cov2d,
    const vec2 v_mean2d,
    // grad inputs
    vec3 &v_mean3d,
    mat3 &v_cov3d
) {
    float x = mean3d[0], y = mean3d[1], z = mean3d[2];

    // mat3x2 is 3 columns x 2 rows.
    mat3x2 J = mat3x2(
        fx,
        0.f, // 1st column
        0.f,
        fy, // 2nd column
        0.f,
        0.f // 3rd column
    );

    // cov = J * V * Jt; G = df/dcov = v_cov
    // -> df/dV = Jt * G * J
    // -> df/dJ = G * J * Vt + Gt * J * V
    v_cov3d += glm::transpose(J) * v_cov2d * J;

    // df/dx = fx * df/dpixx
    // df/dy = fy * df/dpixy
    // df/dz = 0
    v_mean3d += vec3(fx * v_mean2d[0], fy * v_mean2d[1], 0.f);
}

__forceinline__ __device__ mat3 sym3_make_I() {
    return mat3(
        1.f, 0.f, 0.f,
        0.f, 1.f, 0.f,
        0.f, 0.f, 1.f
    );
}

__forceinline__ __device__ bool sym3_inverse_reg(
    const mat3& C,
    mat3& Cinv,
    float rel_jitter = 1e-6f,   // 推荐 1e-6~1e-4，越大越稳但越“糊”
    float abs_jitter = 1e-8f    // 最小 jitter
) {
    // 对称化（避免数值误差导致非对称）
    mat3 Cs = 0.5f * (C + glm::transpose(C));

    float tr = Cs[0][0] + Cs[1][1] + Cs[2][2];
    float lam = fmaxf(abs_jitter, rel_jitter * fmaxf(tr, abs_jitter));

    mat3 Creg = Cs + lam * sym3_make_I();

    // glm::inverse 对 3x3 会生成较多指令，但比 eigen 稳定很多
    Cinv = glm::inverse(Creg);

    // 简单 sanity（可选）
    float s = Cinv[0][0] + Cinv[1][1] + Cinv[2][2];
    return isfinite(s);
}


inline __device__ void persp_proj(
    const vec3 mean3d,
    const mat3 cov3d,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const uint32_t width,
    const uint32_t height,
    mat2 &cov2d,
    vec2 &mean2d,
    vec2 &ray_plane,
    vec3 &normal
) {
    const float x = mean3d[0], y = mean3d[1], z = mean3d[2];

    const float tan_fovx = 0.5f * (float)width  / fx;
    const float tan_fovy = 0.5f * (float)height / fy;
    const float lim_x_pos = ((float)width  - cx) / fx + 0.3f * tan_fovx;
    const float lim_x_neg = cx / fx + 0.3f * tan_fovx;
    const float lim_y_pos = ((float)height - cy) / fy + 0.3f * tan_fovy;
    const float lim_y_neg = cy / fy + 0.3f * tan_fovy;

    const float rz  = 1.f / z;
    const float rz2 = rz * rz;

    const float u = min(lim_x_pos, max(-lim_x_neg, x * rz));
    const float v = min(lim_y_pos, max(-lim_y_neg, y * rz));
    const float tx = z * u;
    const float ty = z * v;

    mat3x2 J = mat3x2(
        fx * rz, 0.f,
        0.f, fy * rz,
        -fx * tx * rz2, -fy * ty * rz2
    );

    cov2d = J * cov3d * glm::transpose(J);
    mean2d.x = fx * x * rz + cx;
    mean2d.y = fy * y * rz + cy;

    auto length3 = [](float a, float b, float c) {
        return sqrtf(a * a + b * b + c * c);
    };

    // 默认输出清零（便于早退）
    ray_plane.x = 0.f; ray_plane.y = 0.f;
    normal.x = 0.f; normal.y = 0.f; normal.z = 0.f;

    // --------- 不用 eigen：inverse + jitter ---------
    mat3 cov3d_inv;
    if (!sym3_inverse_reg(cov3d, cov3d_inv, /*rel_jitter=*/1e-6f, /*abs_jitter=*/1e-8f)) {
        return;
    }

    vec3 uvh; uvh.x = u; uvh.y = v; uvh.z = 1.f;
    const vec3 Cinv_uvh = cov3d_inv * uvh;

    const float Cn = length3(Cinv_uvh.x, Cinv_uvh.y, Cinv_uvh.z);
    if (Cn < 1E-12f || !isfinite(Cn)) {
        return;
    }

    const float l = length3(tx, ty, z);
    mat3 nJ_T = glm::mat3(
        rz, 0.f, -tx * rz2,
        0.f, rz, -ty * rz2,
        tx / l, ty / l, z / l
    );

    const float uu = u * u;
    const float vv = v * v;
    const float uv = u * v;

    mat3x2 nJ_inv_T = mat3x2(
        vv + 1.f, -uv,
        -uv, uu + 1.f,
        -u, -v
    );

    const float nl = uu + vv + 1.f;
    const float factor = l / nl;

    const vec3 Cinv_uvh_n = Cinv_uvh / Cn;
    float vbn = glm::dot(Cinv_uvh_n, uvh);
    if (!isfinite(vbn)) {
        return;
    }
    vbn = max(vbn, 1E-7f);

    const vec2 plane = nJ_inv_T * (Cinv_uvh_n / vbn);

    vec3 ray_normal_vector;
    ray_normal_vector.x = -plane.x * factor;
    ray_normal_vector.y = -plane.y * factor;
    ray_normal_vector.z = -1.f;

    const vec3 cam_normal_vector = nJ_T * ray_normal_vector;

    const float n2 =
        cam_normal_vector.x * cam_normal_vector.x +
        cam_normal_vector.y * cam_normal_vector.y +
        cam_normal_vector.z * cam_normal_vector.z;

    if (n2 > 1e-20f && isfinite(n2)) {
        const float invn = rsqrtf(n2);
        normal.x = cam_normal_vector.x * invn;
        normal.y = cam_normal_vector.y * invn;
        normal.z = cam_normal_vector.z * invn;
    }

    ray_plane.x = plane.x * factor / fx;
    ray_plane.y = plane.y * factor / fy;

    // // for debug
    // ray_plane.x = 0.5f;
    // ray_plane.y = 0.6f;
    // normal.x = 0.1f;
    // normal.y = 0.2f;
    // normal.z = 0.3f;
}

inline __device__ void persp_proj_vjp(
    const vec3 mean3d,
    const mat3 cov3d,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const uint32_t width,
    const uint32_t height,
    const mat2 v_cov2d,
    const vec2 v_mean2d,
    const vec2 v_ray_plane_in,
    const vec3 v_normal_in,
    vec3 &v_mean3d,
    mat3 &v_cov3d,
    mat3 &v_K,
    const bool has_radegs_grad
) {
    const float x = mean3d[0], y = mean3d[1], z = mean3d[2];

    // If radegs grad is disabled, treat them as zero
    const vec2 v_ray_plane_val = has_radegs_grad ? v_ray_plane_in : vec2(0.f);
    const vec3 v_normal_val    = has_radegs_grad ? v_normal_in    : vec3(0.f);

    const float tan_fovx = 0.5f * (float)width  / fx;
    const float tan_fovy = 0.5f * (float)height / fy;
    const float lim_x_pos = ((float)width  - cx) / fx + 0.3f * tan_fovx;
    const float lim_x_neg = cx / fx + 0.3f * tan_fovx;
    const float lim_y_pos = ((float)height - cy) / fy + 0.3f * tan_fovy;
    const float lim_y_neg = cy / fy + 0.3f * tan_fovy;

    const float rz  = 1.f / z;
    const float rz2 = rz * rz;
    const float u = min(lim_x_pos, max(-lim_x_neg, x * rz));
    const float v = min(lim_y_pos, max(-lim_y_neg, y * rz));
    const float tx = z * u;
    const float ty = z * v;

    mat3x2 J = mat3x2(
        fx * rz, 0.f,
        0.f, fy * rz,
        -fx * tx * rz2, -fy * ty * rz2
    );

    auto length3 = [](float a, float b, float c) {
        return sqrtf(a * a + b * b + c * c);
    };

    // ------------------------------------------------------------
    // 1) RaDe-GS branch (no eigen): inverse(sym(C)+lam I)
    // ------------------------------------------------------------
    mat3 v_cov3d_radegs = mat3(0.f);
    float v_u = 0.f, v_v = 0.f, v_l = 0.f;
    float l = 1.f;
    mat3 v_nJ_T = mat3(0.f);

    // Only do RaDeGS VJP if grads are enabled (otherwise keep them 0)
    if (has_radegs_grad) {
        mat3 cov3d_inv;
        const bool inv_ok = sym3_inverse_reg(cov3d, cov3d_inv, /*rel_jitter=*/1e-6f, /*abs_jitter=*/1e-8f);

        vec3 uvh; uvh.x = u; uvh.y = v; uvh.z = 1.f;

        vec3 Cinv_uvh = vec3(0.f);
        float Cn = 0.f;
        if (inv_ok) {
            Cinv_uvh = cov3d_inv * uvh;
            Cn = length3(Cinv_uvh.x, Cinv_uvh.y, Cinv_uvh.z);
        }

        if (inv_ok && !(Cn < 1E-12f || !isfinite(Cn))) {
            l = length3(tx, ty, z);

            mat3 nJ_T = glm::mat3(
                rz, 0.f, -tx * rz2,
                0.f, rz, -ty * rz2,
                tx / l, ty / l, z / l
            );

            const float uu = u * u;
            const float vv = v * v;
            const float uv_ = u * v;

            mat3x2 nJ_inv_T = mat3x2(
                vv + 1.f, -uv_,
                -uv_, uu + 1.f,
                -u, -v
            );

            const float nl = uu + vv + 1.f;
            const float factor = l / nl;

            const float u_Cinv_u = glm::dot(Cinv_uvh, uvh);
            const float u_Cinv_u_clamp = max(u_Cinv_u, 1E-7f);

            const vec3 Cinv_uvh_n = Cinv_uvh / Cn;
            float vbn = glm::dot(Cinv_uvh_n, uvh);
            const float vbn_clamp = max(vbn, 1E-7f);

            const mat3 cov3d_inv_u = cov3d_inv / u_Cinv_u_clamp;
            const vec3 Cinv_uvh_u  = Cinv_uvh_n / vbn_clamp;

            const vec2 plane = nJ_inv_T * Cinv_uvh_u;

            // ---- normal branch ----
            vec3 ray_normal_vector;
            ray_normal_vector.x = -plane.x * factor;
            ray_normal_vector.y = -plane.y * factor;
            ray_normal_vector.z = -1.f;

            const vec3 cam_normal_vector = nJ_T * ray_normal_vector;

            const float n2 =
                cam_normal_vector.x * cam_normal_vector.x +
                cam_normal_vector.y * cam_normal_vector.y +
                cam_normal_vector.z * cam_normal_vector.z;

            vec3 v_cam_normal_vector = vec3(0.f);
            vec3 v_ray_normal_vector = vec3(0.f);

            if ((n2 > 1e-20f) && isfinite(n2)) {
                const float invlen = rsqrtf(n2);
                const vec3 normal_f = cam_normal_vector * invlen;
                const float cam_len = 1.f / invlen;

                const vec3 v_normal_l = v_normal_val / cam_len;
                v_cam_normal_vector = v_normal_l - normal_f * glm::dot(normal_f, v_normal_l);

                v_ray_normal_vector = glm::transpose(nJ_T) * v_cam_normal_vector;
                v_nJ_T = glm::outerProduct(v_cam_normal_vector, ray_normal_vector);
            } else {
                v_nJ_T = mat3(0.f);
            }

            // ---- ray_plane branch ----
            vec2 ray_plane_uv;
            ray_plane_uv.x = plane.x * factor;
            ray_plane_uv.y = plane.y * factor;

            vec2 v_ray_plane_uv;
            v_ray_plane_uv.x = v_ray_plane_val.x / fx;
            v_ray_plane_uv.y = v_ray_plane_val.y / fy;

            // d(ray_plane = ray_plane_uv / f)/df
            v_K[0][0] += -v_ray_plane_val.x * ray_plane_uv.x / (fx * fx);
            v_K[1][1] += -v_ray_plane_val.y * ray_plane_uv.y / (fy * fy);

            vec2 minus_v_ray_n_xy;
            minus_v_ray_n_xy.x = -v_ray_normal_vector.x;
            minus_v_ray_n_xy.y = -v_ray_normal_vector.y;

            v_l = glm::dot(plane, minus_v_ray_n_xy + v_ray_plane_uv) / nl;

            vec2 v_plane;
            v_plane.x = factor * (-v_ray_normal_vector.x + v_ray_plane_uv.x);
            v_plane.y = factor * (-v_ray_normal_vector.y + v_ray_plane_uv.y);

            const float v_nl =
                (-v_ray_normal_vector.x * ray_normal_vector.x -
                 v_ray_normal_vector.y * ray_normal_vector.y -
                 v_ray_plane_uv.x * ray_plane_uv.x -
                 v_ray_plane_uv.y * ray_plane_uv.y) / nl;

            const float tmp = glm::dot(v_plane, plane);

            v_cov3d_radegs += -glm::outerProduct(
                Cinv_uvh,
                cov3d_inv_u *
                    (uvh * (-tmp) + glm::transpose(nJ_inv_T) * v_plane)
            );

            const vec3 v_uvh = cov3d_inv_u *
                               (2.f * (-tmp) * uvh + glm::transpose(nJ_inv_T) * v_plane);
            const mat3x2 v_nJ_inv_T = glm::outerProduct(v_plane, Cinv_uvh_u);

            v_u = v_nl * 2.f * u
                  + v_uvh.x
                  + (v_nJ_inv_T[0][1] + v_nJ_inv_T[1][0]) * (-v)
                  + 2.f * v_nJ_inv_T[1][1] * u
                  - v_nJ_inv_T[2][0];

            v_v = v_nl * 2.f * v
                  + v_uvh.y
                  + (v_nJ_inv_T[0][1] + v_nJ_inv_T[1][0]) * (-u)
                  + 2.f * v_nJ_inv_T[0][0] * v
                  - v_nJ_inv_T[2][1];
        }
    }

    // ------------------------------------------------------------
    // 2) cov2d / mean2d VJP (keep)
    // ------------------------------------------------------------
    mat3 v_cov3d_total = mat3(0.f);
    v_cov3d_total += v_cov3d_radegs;
    v_cov3d_total += glm::transpose(J) * v_cov2d * J;
    v_cov3d += v_cov3d_total;

    vec3 v_mean3d_ = vec3(0.f);
    v_mean3d_ += vec3(
        fx * rz * v_mean2d[0],
        fy * rz * v_mean2d[1],
        -(fx * x * v_mean2d[0] + fy * y * v_mean2d[1]) * rz2
    );

    v_K[0][0] += x * rz * v_mean2d[0];
    v_K[1][1] += y * rz * v_mean2d[1];
    v_K[2][0] += v_mean2d[0];
    v_K[2][1] += v_mean2d[1];

    const float rz3 = rz2 * rz;
    const mat3x2 v_J = v_cov2d * J * glm::transpose(cov3d) +
                       glm::transpose(v_cov2d) * J * cov3d;

    const float l3 = l * l * l;

    const float v_mean3d_x =
        -fx * rz2 * v_J[2][0] + v_u * rz - v_nJ_T[0][2] * rz2 +
        v_nJ_T[2][0] * (1.f / l - tx * tx / l3) +
        (v_nJ_T[2][1] * ty + v_nJ_T[2][2] * z) * (-tx / l3) +
        v_l * tx / l;

    const float v_mean3d_y =
        -fy * rz2 * v_J[2][1] + v_v * rz - v_nJ_T[1][2] * rz2 +
        (v_nJ_T[2][0] * tx + v_nJ_T[2][2] * z) * (-ty / l3) +
        v_nJ_T[2][1] * (1.f / l - ty * ty / l3) +
        v_l * ty / l;

    if (x * rz <= lim_x_pos && x * rz >= -lim_x_neg) {
        v_mean3d_.x += v_mean3d_x;
        v_K[0][0] -= tx * rz2 * v_J[2][0];
    } else {
        v_mean3d_.z += v_mean3d_x * u;
        v_K[2][0] += rz * v_J[2][0];
    }

    if (y * rz <= lim_y_pos && y * rz >= -lim_y_neg) {
        v_mean3d_.y += v_mean3d_y;
        v_K[1][1] -= ty * rz2 * v_J[2][1];
    } else {
        v_mean3d_.z += v_mean3d_y * v;
        v_K[2][1] += rz * v_J[2][1];
    }

    v_mean3d_.z +=
        -fx * rz2 * v_J[0][0] - fy * rz2 * v_J[1][1] +
        2.f * fx * tx * rz3 * v_J[2][0] +
        2.f * fy * ty * rz3 * v_J[2][1] -
        (v_u * tx + v_v * ty) * rz2 +
        v_nJ_T[0][0] * (-rz2) + v_nJ_T[1][1] * (-rz2) +
        v_nJ_T[0][2] * (2.f * tx * rz3) +
        v_nJ_T[1][2] * (2.f * ty * rz3) +
        (v_nJ_T[2][0] * tx + v_nJ_T[2][1] * ty) * (-z / l3) +
        v_nJ_T[2][2] * (1.f / l - z * z / l3) +
        v_l * z / l;

    v_mean3d += v_mean3d_;

    v_K[0][0] += rz * v_J[0][0];
    v_K[1][1] += rz * v_J[1][1];
}

inline __device__ void fisheye_proj(
    // inputs
    const vec3 mean3d,
    const mat3 cov3d,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const uint32_t width,
    const uint32_t height,
    // outputs
    mat2 &cov2d,
    vec2 &mean2d
) {
    float x = mean3d[0], y = mean3d[1], z = mean3d[2];

    float eps = 0.0000001f;
    float xy_len = glm::length(glm::vec2({x, y})) + eps;
    float theta = glm::atan(xy_len, z + eps);
    mean2d = vec2({x * fx * theta / xy_len + cx, y * fy * theta / xy_len + cy});

    float x2 = x * x + eps;
    float y2 = y * y;
    float xy = x * y;
    float x2y2 = x2 + y2;
    float x2y2z2_inv = 1.f / (x2y2 + z * z);

    float b = glm::atan(xy_len, z) / xy_len / x2y2;
    float a = z * x2y2z2_inv / (x2y2);
    mat3x2 J = mat3x2(
        fx * (x2 * a + y2 * b),
        fy * xy * (a - b),
        fx * xy * (a - b),
        fy * (y2 * a + x2 * b),
        -fx * x * x2y2z2_inv,
        -fy * y * x2y2z2_inv
    );
    cov2d = J * cov3d * glm::transpose(J);
}

inline __device__ void fisheye_proj_vjp(
    // fwd inputs
    const vec3 mean3d,
    const mat3 cov3d,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const uint32_t width,
    const uint32_t height,
    // grad outputs
    const mat2 v_cov2d,
    const vec2 v_mean2d,
    // grad inputs
    vec3 &v_mean3d,
    mat3 &v_cov3d
) {
    float x = mean3d[0], y = mean3d[1], z = mean3d[2];

    const float eps = 0.0000001f;
    float x2 = x * x + eps;
    float y2 = y * y;
    float xy = x * y;
    float x2y2 = x2 + y2;
    float len_xy = length(glm::vec2({x, y})) + eps;
    const float x2y2z2 = x2y2 + z * z;
    float x2y2z2_inv = 1.f / x2y2z2;
    float b = glm::atan(len_xy, z) / len_xy / x2y2;
    float a = z * x2y2z2_inv / (x2y2);
    v_mean3d += vec3(
        fx * (x2 * a + y2 * b) * v_mean2d[0] + fy * xy * (a - b) * v_mean2d[1],
        fx * xy * (a - b) * v_mean2d[0] + fy * (y2 * a + x2 * b) * v_mean2d[1],
        -fx * x * x2y2z2_inv * v_mean2d[0] - fy * y * x2y2z2_inv * v_mean2d[1]
    );

    const float theta = glm::atan(len_xy, z);
    const float J_b = theta / len_xy / x2y2;
    const float J_a = z * x2y2z2_inv / (x2y2);
    // mat3x2 is 3 columns x 2 rows.
    mat3x2 J = mat3x2(
        fx * (x2 * J_a + y2 * J_b),
        fy * xy * (J_a - J_b), // 1st column
        fx * xy * (J_a - J_b),
        fy * (y2 * J_a + x2 * J_b), // 2nd column
        -fx * x * x2y2z2_inv,
        -fy * y * x2y2z2_inv // 3rd column
    );
    v_cov3d += glm::transpose(J) * v_cov2d * J;

    mat3x2 v_J = v_cov2d * J * glm::transpose(cov3d) +
                 glm::transpose(v_cov2d) * J * cov3d;
    float l4 = x2y2z2 * x2y2z2;

    float E = -l4 * x2y2 * theta + x2y2z2 * x2y2 * len_xy * z;
    float F = 3 * l4 * theta - 3 * x2y2z2 * len_xy * z - 2 * x2y2 * len_xy * z;

    float A = x * (3 * E + x2 * F);
    float B = y * (E + x2 * F);
    float C = x * (E + y2 * F);
    float D = y * (3 * E + y2 * F);

    float S1 = x2 - y2 - z * z;
    float S2 = y2 - x2 - z * z;
    float inv1 = x2y2z2_inv * x2y2z2_inv;
    float inv2 = inv1 / (x2y2 * x2y2 * len_xy);

    float dJ_dx00 = fx * A * inv2;
    float dJ_dx01 = fx * B * inv2;
    float dJ_dx02 = fx * S1 * inv1;
    float dJ_dx10 = fy * B * inv2;
    float dJ_dx11 = fy * C * inv2;
    float dJ_dx12 = 2.f * fy * xy * inv1;

    float dJ_dy00 = dJ_dx01;
    float dJ_dy01 = fx * C * inv2;
    float dJ_dy02 = 2.f * fx * xy * inv1;
    float dJ_dy10 = dJ_dx11;
    float dJ_dy11 = fy * D * inv2;
    float dJ_dy12 = fy * S2 * inv1;

    float dJ_dz00 = dJ_dx02;
    float dJ_dz01 = dJ_dy02;
    float dJ_dz02 = 2.f * fx * x * z * inv1;
    float dJ_dz10 = dJ_dx12;
    float dJ_dz11 = dJ_dy12;
    float dJ_dz12 = 2.f * fy * y * z * inv1;

    float dL_dtx_raw = dJ_dx00 * v_J[0][0] + dJ_dx01 * v_J[1][0] +
                       dJ_dx02 * v_J[2][0] + dJ_dx10 * v_J[0][1] +
                       dJ_dx11 * v_J[1][1] + dJ_dx12 * v_J[2][1];
    float dL_dty_raw = dJ_dy00 * v_J[0][0] + dJ_dy01 * v_J[1][0] +
                       dJ_dy02 * v_J[2][0] + dJ_dy10 * v_J[0][1] +
                       dJ_dy11 * v_J[1][1] + dJ_dy12 * v_J[2][1];
    float dL_dtz_raw = dJ_dz00 * v_J[0][0] + dJ_dz01 * v_J[1][0] +
                       dJ_dz02 * v_J[2][0] + dJ_dz10 * v_J[0][1] +
                       dJ_dz11 * v_J[1][1] + dJ_dz12 * v_J[2][1];
    v_mean3d.x += dL_dtx_raw;
    v_mean3d.y += dL_dty_raw;
    v_mean3d.z += dL_dtz_raw;
}

inline __device__ vec3 safe_normalize(vec3 v) {
    const float l = v.x * v.x + v.y * v.y + v.z * v.z;
    return l > 0.0f ? (v * rsqrtf(l)) : v;
}

inline __device__ vec3 safe_normalize_bw(const vec3 &v, const vec3 &d_out) {
    const float l = v.x * v.x + v.y * v.y + v.z * v.z;
    if (l > 0.0f) {
        const float il = rsqrtf(l);
        const float il3 = (il * il * il);
        return il * d_out - il3 * glm::dot(d_out, v) * v;
    }
    return d_out;
}

} // namespace gsplat
