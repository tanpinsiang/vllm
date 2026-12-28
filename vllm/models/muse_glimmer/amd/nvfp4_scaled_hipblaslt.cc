// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Multi-shape, HIP-graph-safe alpha-aware BF16 hipBLASLt launcher for
// Muse Glimmer's cached-BF16 W4A16_NVFP4 mid-M projections on MI355X (gfx950).
//
// Computes row-major Y[m, n] = bf16(alpha * (A[m, k] @ W[n, k]^T)) with FP32
// accumulation and a native FP32 scalar epilogue before BF16 output rounding.

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

struct ShapeKey {
    int m;
    int n;
    int k;

    bool operator==(const ShapeKey& other) const noexcept {
        return m == other.m && n == other.n && k == other.k;
    }
};

struct ShapeKeyHash {
    size_t operator()(const ShapeKey& key) const noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(key.m));
        h = (h * 0x9e3779b97f4a7c15ULL) ^
            static_cast<uint64_t>(static_cast<uint32_t>(key.n));
        h = (h * 0x9e3779b97f4a7c15ULL) ^
            static_cast<uint64_t>(static_cast<uint32_t>(key.k));
        return static_cast<size_t>(h ^ (h >> 33));
    }
};

struct ShapeDescs {
    hipblasLtMatmulDesc_t operation = nullptr;
    hipblasLtMatrixLayout_t weight = nullptr;
    hipblasLtMatrixLayout_t activation = nullptr;
    hipblasLtMatrixLayout_t output = nullptr;
};

std::mutex g_mutex;
hipblasLtHandle_t g_handle = nullptr;
std::unordered_map<int, hipblasLtMatmulAlgo_t> g_algorithms;
std::unordered_map<ShapeKey, ShapeDescs, ShapeKeyHash> g_shapes;

int ensure_shape_locked(int m, int n, int k, ShapeDescs** out_desc) {
    const ShapeKey key{m, n, k};
    auto it = g_shapes.find(key);
    if (it != g_shapes.end()) {
        *out_desc = &it->second;
        return 0;
    }

    ShapeDescs desc{};
    hipblasOperation_t transpose = HIPBLAS_OP_T;
    auto cleanup = [&]() {
        if (desc.output) hipblasLtMatrixLayoutDestroy(desc.output);
        if (desc.activation) hipblasLtMatrixLayoutDestroy(desc.activation);
        if (desc.weight) hipblasLtMatrixLayoutDestroy(desc.weight);
        if (desc.operation) hipblasLtMatmulDescDestroy(desc.operation);
    };

    hipblasStatus_t status =
        hipblasLtMatmulDescCreate(&desc.operation, HIPBLAS_COMPUTE_32F, HIP_R_32F);
    if (status != HIPBLAS_STATUS_SUCCESS) {
        cleanup();
        return static_cast<int>(status);
    }
    status = hipblasLtMatmulDescSetAttribute(
        desc.operation, HIPBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose));
    if (status != HIPBLAS_STATUS_SUCCESS) {
        cleanup();
        return static_cast<int>(status);
    }
    // Row-major A[m, k] @ W[n, k]^T == Col-major W_col[k, n]^T @ A_col[k, m] = Y_col[n, m].
    status = hipblasLtMatrixLayoutCreate(&desc.weight, HIP_R_16BF, k, n, k);
    if (status != HIPBLAS_STATUS_SUCCESS) {
        cleanup();
        return static_cast<int>(status);
    }
    status = hipblasLtMatrixLayoutCreate(&desc.activation, HIP_R_16BF, k, m, k);
    if (status != HIPBLAS_STATUS_SUCCESS) {
        cleanup();
        return static_cast<int>(status);
    }
    status = hipblasLtMatrixLayoutCreate(&desc.output, HIP_R_16BF, n, m, n);
    if (status != HIPBLAS_STATUS_SUCCESS) {
        cleanup();
        return static_cast<int>(status);
    }

    auto inserted = g_shapes.emplace(key, desc);
    *out_desc = &inserted.first->second;
    return 0;
}

}  // namespace

extern "C" int glimmer_nvfp4_lt_init() {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_handle != nullptr) {
        return 0;
    }
    hipblasStatus_t status = hipblasLtCreate(&g_handle);
    if (status != HIPBLAS_STATUS_SUCCESS) {
        g_handle = nullptr;
        return static_cast<int>(status);
    }
    std::vector<hipblasLtMatmulHeuristicResult_t> found;
    status = hipblaslt_ext::getAllAlgos(
        g_handle,
        hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
        HIPBLAS_OP_T,
        HIPBLAS_OP_N,
        HIP_R_16BF,
        HIP_R_16BF,
        HIP_R_16BF,
        HIP_R_16BF,
        HIPBLAS_COMPUTE_32F,
        found);
    if (status != HIPBLAS_STATUS_SUCCESS) {
        hipblasLtDestroy(g_handle);
        g_handle = nullptr;
        return static_cast<int>(status);
    }
    g_algorithms.reserve(found.size());
    for (auto& row : found) {
        g_algorithms.emplace(hipblaslt_ext::getIndexFromAlgo(row.algo), row.algo);
    }
    return 0;
}

extern "C" int glimmer_nvfp4_lt_has_solution(int solution) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_handle == nullptr) {
        return 0;
    }
    return g_algorithms.find(solution) != g_algorithms.end() ? 1 : 0;
}

extern "C" int glimmer_nvfp4_lt_prepare_shape(int m, int n, int k) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_handle == nullptr) {
        return -2;
    }
    ShapeDescs* desc = nullptr;
    return ensure_shape_locked(m, n, k, &desc);
}

extern "C" int glimmer_nvfp4_lt_run(
    int m,
    int n,
    int k,
    int solution,
    const void* w,
    const void* x,
    void* y,
    void* workspace,
    size_t workspace_bytes,
    hipStream_t stream,
    float alpha) {
    hipblasLtHandle_t handle = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    ShapeDescs desc{};
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (g_handle == nullptr) {
            return -2;
        }
        const auto algo_it = g_algorithms.find(solution);
        if (algo_it == g_algorithms.end()) {
            return -1;
        }
        ShapeDescs* desc_ptr = nullptr;
        const int rc = ensure_shape_locked(m, n, k, &desc_ptr);
        if (rc != 0) {
            return rc;
        }
        handle = g_handle;
        algo = algo_it->second;
        desc = *desc_ptr;
    }
    const float beta = 0.0f;
    return static_cast<int>(hipblasLtMatmul(
        handle,
        desc.operation,
        &alpha,
        w,
        desc.weight,
        x,
        desc.activation,
        &beta,
        y,
        desc.output,
        y,
        desc.output,
        &algo,
        workspace,
        workspace_bytes,
        stream));
}
