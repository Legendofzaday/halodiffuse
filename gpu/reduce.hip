#include <hip/hip_runtime.h>

using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using float8 = float __attribute__((ext_vector_type(8)));

enum class ReduceMode : unsigned int {
  L2NORM,
  LAYERNORM,
  LOGSOFTMAX,
  RMSNORM,
  SOFTMAX,
};

template <unsigned int NUM_THREADS, unsigned int D, float EPS>
__global__ void
    __attribute__((amdgpu_flat_work_group_size(NUM_THREADS, NUM_THREADS)))
    reduce(const bf16x8 *const __restrict__ data_ptr,
           const bf16x8 *const __restrict__ beta_ptr,
           const bf16x8 *const __restrict__ gamma_ptr,
           const bf16x8 *const __restrict__ residual_ptr,
           bf16x8 *const __restrict__ norm_ptr) {}