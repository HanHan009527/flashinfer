// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cute/atom/copy_traits_sm75.hpp>
#include <cutlass/pipeline/sm90_pipeline.hpp>

#include "../../arch/barrier.cuh"
#include "common.cuh"
#include "../dsv41_fp8/convert.cuh"
namespace flashinfer::sparse_mla_sm120::cute_prefill::integrated {
// CTA: one query token, up to 32 heads, 64 sparse candidates/tile, 512 features.
// All heads of this query use the same candidate indices. Head ranges below are
// relative to head_base; warp numbers are local to their 128-thread warpgroup.
//
// Phase 1: WG2 loads K (warps 0/1) and V (warps 2/3) on independent pipelines.
// Phase 2: WG0 computes QK and publishes complete score tiles to WG1.
// Phase 3: WG1 maintains online softmax and accumulates PV in registers.
// Phase 4: WG1 normalizes and writes the output after all candidate tiles.
// Phases 1-3 overlap; the numbering describes dataflow, not CTA-wide barriers.
// Mega specializes Q RoPE and inverse-output-RoPE/FP8 conversion at compile time.
// Broadcast each warp-uniform arrival address to avoid the predicated/address-offset
// code generation that produces async-copy racecheck reports.
using Params = PagedParams;
enum class Role { load_k, load_v, mma_qk, mma_pv };
using Pipeline = cutlass::PipelineAsync<3>;
using SharedKvPipeline = cutlass::PipelineAsync<2>;
struct alignas(128) Shared {
  union {
    struct {
      uint8_t k[3][2][64 * 128];  // (stage, feature-half, candidate, feature)
      uint8_t v[3][64 * 128];     // (stage, candidate, feature)
    } split;
    uint8_t kv[2][4][64 * 128];  // (tile, feature quarter, candidate, feature)
  } data;
  uint8_t k_sf[2][64 * 16];   // (tile parity, candidate, 32-feature scale group)
  uint8_t v_sf[2][64 * 16];   // Same (candidate, feature-group) layout as the cache.
  float scores[2][32 * 64];   // (tile parity, head, candidate), swizzled below.
  union {
    Pipeline::SharedStorage split;
    SharedKvPipeline::SharedStorage shared;
  } k_pipeline;
  Pipeline::SharedStorage v_pipeline;
};
static_assert(sizeof(Shared) == 94336);
// K and V use three ring slots independently of the feature-loop extent.
// K: (candidate=64, micro-feature=128, feature-half=2, ring-slot=3).
// V: (candidate=64, micro-feature=128, ring-slot=3).
using MicroLayout =
    decltype(composition(Swizzle<3, 4, 3>{}, Layout<Shape<_64, _128>, Stride<_128, _1>>{}));
using MicroTransposed =
    decltype(composition(Swizzle<3, 4, 3>{}, Layout<Shape<_128, _64>, Stride<_1, _128>>{}));

// E2M1 magnitude codes are ordered numerically. Reducing the codes
// needs no conversion of the other values before the group maximum is known.
__device__ __forceinline__ float max_fp4_magnitude(uint32_t a, uint32_t b) {
  constexpr uint32_t LowNibble = 0x07070707;
  const auto mags_a = __vmaxu4(a & LowNibble, (a >> 4) & LowNibble);
  const auto mags_b = __vmaxu4(b & LowNibble, (b >> 4) & LowNibble);
  const auto lanes = __vmaxu4(mags_a, mags_b);
  const auto pair = __vmaxu4(lanes, lanes >> 16);
  const auto code = __vmaxu4(pair, pair >> 8) & 7;
  return nvfp4::e2m1x2_code_to_float2(static_cast<uint8_t>(code)).x;
}

__device__ __forceinline__ uint16_t fp4_pair_to_e4m3(uint8_t byte, uint32_t gain) {
  uint16_t converted;
  uint32_t input = byte;
  asm(
      "{ .reg .b8 packed; .reg .b32 half_pair; "
      "mov.b32 {packed, _, _, _}, %1; "
      "cvt.rn.f16x2.e2m1x2 half_pair, packed; "
      "mul.rn.f16x2 half_pair, half_pair, %2; "
      "cvt.rn.satfinite.e4m3x2.f16x2 %0, half_pair; }"
      : "=h"(converted) : "r"(input), "r"(gain));
  return converted;
}

__device__ __forceinline__ uint4 fp4_words_to_e4m3(uint32_t a, uint32_t b, float gain) {
  union {
    __half2 pair;
    uint32_t bits;
  } gain_h = {__float2half2_rn(gain)};
  const uint32_t words[2] = {a, b};
  uint32_t out[4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const uint32_t word = words[i] >> (16 * j);
      out[2 * i + j] = uint32_t(fp4_pair_to_e4m3(uint8_t(word), gain_h.bits)) |
                       (uint32_t(fp4_pair_to_e4m3(uint8_t(word >> 8), gain_h.bits)) << 16);
    }
  }
  return make_uint4(out[0], out[1], out[2], out[3]);
}

// Mixed inline pages expose contiguous 288-byte rows. Convert exactly
// the active 32-feature group using SG's E2M1/E4M3 to E4M3/UE8M0 rule.
__device__ __forceinline__ void load_fp4_group(const Params& p, int id, int group,
                                                uint8_t* dst_lo, uint8_t* dst_hi, uint8_t* scale) {
  if (id < 0) {
    *reinterpret_cast<uint4*>(dst_lo) = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(dst_hi) = make_uint4(0, 0, 0, 0);
    *scale = 0;
    return;
  }
  using Format = Dsv41Fp4InlineLayout;
  const auto* row = p.extra_kv + size_t(id) * p.extra_stride;
  const auto packed = *reinterpret_cast<const uint4*>(row + group * sizeof(uint4));
  const auto scales =
      *reinterpret_cast<const uint16_t*>(row + Format::DATA_BYTES + group * sizeof(uint16_t));
  const uint8_t code_lo = scales;
  const uint8_t code_hi = scales >> 8;
  const float scale_lo = nvfp4::e4m3_byte_to_float(code_lo);
  const float scale_hi = nvfp4::e4m3_byte_to_float(code_hi);
  const float max_lo = max_fp4_magnitude(packed.x, packed.y);
  const float max_hi = max_fp4_magnitude(packed.z, packed.w);
  const float amax = fmaxf(max_lo * fabsf(scale_lo), max_hi * fabsf(scale_hi));
  const int exponent = ceil_log2_positive(fmaxf(__fdiv_rn(amax, 448.f), 1e-4f));
  const float inverse = exp2f(float(-exponent));
  // The product of finite E4M3 and E2M1 mantissas is exact in F16.
  // Keep the scalar route for exceptional scale encodings or an all-zero
  // half-group with an out-of-range gain.
  const float gain_lo = scale_lo * inverse;
  const float gain_hi = scale_hi * inverse;
  if (fabsf(gain_lo) <= 65504.f && fabsf(gain_hi) <= 65504.f) {
    *scale = static_cast<uint8_t>(exponent + 127);
    *reinterpret_cast<uint4*>(dst_lo) = fp4_words_to_e4m3(packed.x, packed.y, gain_lo);
    *reinterpret_cast<uint4*>(dst_hi) = fp4_words_to_e4m3(packed.z, packed.w, gain_hi);
  } else {
    alignas(16) uint4 converted[2];
    requantize_e2m1_e4m3_g16_to_e4m3_ue8m0_g32(
        packed, scales, reinterpret_cast<uint8_t*>(converted), scale);
    *reinterpret_cast<uint4*>(dst_lo) = converted[0];
    *reinterpret_cast<uint4*>(dst_hi) = converted[1];
  }
}

// Score swizzle (float elements): row bit0 -> column bit4, row bit1 -> column bit3.
// It preserves QK's 2-float stores and PV's 4-float loads.
// Named barriers: 1 QK-local; 2/3 S-ready; 4/5 S-free.
// PQuantGroup defaults to 32; development harnesses can instantiate 64.
// Both use the same 64-candidate load tile and shared-memory allocation.
// The softmax reduction spans 64 candidates regardless of PQuantGroup;
// quantization-group size alone does not determine FP32 reduction order.
// Host validation accepts H=8/16/32/64. FullHeadTiles is selected for H%32==0;
// the remaining cases contain only whole eight-head PV warps.
template <bool Mega, int PQuantGroup = 32, bool FullHeadTiles = false, bool Inline = true,
          bool ExtraFp4 = false>
__global__ __launch_bounds__(384, 1) void prefill(Params p) {
  static_assert(PQuantGroup == 32 || PQuantGroup == 64);
  static_assert(!ExtraFp4 || Inline);
  extern __shared__ __align__(128) unsigned char raw[];
  auto& sm = *reinterpret_cast<Shared*>(raw);
  const int lane = threadIdx.x % 32;
  const int wg = threadIdx.x / 128;
  const int warp = (threadIdx.x % 128) / 32;
  const Role role = wg == 0    ? Role::mma_qk
                    : wg == 1  ? Role::mma_pv
                    : warp < 2 ? Role::load_k
                               : Role::load_v;
  using KPipeline = std::conditional_t<ExtraFp4, SharedKvPipeline, Pipeline>;
  const bool loader = role == Role::load_k || role == Role::load_v;
  typename KPipeline::Params k_params;
  Pipeline::Params v_params;
  k_params.producer_arv_count = ExtraFp4 ? 128 : 64;
  v_params.producer_arv_count = 64;
  k_params.consumer_arv_count = v_params.consumer_arv_count = 128;
  k_params.dst_blockid = v_params.dst_blockid = 0;
  if constexpr (ExtraFp4) {
    k_params.role = loader ? KPipeline::ThreadCategory::Producer
                           : KPipeline::ThreadCategory::Consumer;
  } else {
    k_params.role = role == Role::mma_qk
                        ? KPipeline::ThreadCategory::Consumer
                        : (role == Role::load_k ? KPipeline::ThreadCategory::Producer
                                                : KPipeline::ThreadCategory::NonParticipant);
  }
  v_params.role = role == Role::mma_pv
                      ? Pipeline::ThreadCategory::Consumer
                      : (role == Role::load_v ? Pipeline::ThreadCategory::Producer
                                              : Pipeline::ThreadCategory::NonParticipant);
  auto& k_storage = [&]() -> typename KPipeline::SharedStorage& {
    if constexpr (ExtraFp4)
      return sm.k_pipeline.shared;
    else
      return sm.k_pipeline.split;
  }();
  KPipeline k_pipeline(k_storage, k_params);
  Pipeline v_pipeline(sm.v_pipeline, v_params);
  __syncthreads();
  // Traverse the main selection, then the extra selection; each has its own
  // length and padded index width. Round each selection up to a 64-row tile.
  // Loaders zero-fill negative IDs and tails; QK masks their scores to -infinity.
  const int token = blockIdx.x / ((p.heads + 31) / 32);
  const int head_base = blockIdx.x % ((p.heads + 31) / 32) * 32;
  const int main_len = max(0, min(p.topk, p.lengths ? p.lengths[token] : p.topk));
  const int extra_len =
      max(0, min(p.extra_topk, p.extra_lengths ? p.extra_lengths[token] : p.extra_topk));
  const int main_tiles = (main_len + 63) / 64;
  const int tiles = main_tiles + (extra_len + 63) / 64;
  Mma mma;
  auto thr_mma = mma.get_slice(lane);

  // Register redistribution must execute uniformly across the loader warpgroup,
  // before its two-warp K and V roles diverge.
  if (wg == 2) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");

  if constexpr (ExtraFp4) {
    if (loader) {
      // QK waits for the entire tile before publishing scores. PV consumes the
      // same swizzled bytes and is the sole releaser after its final feature.
      auto write_state = cutlass::make_producer_start_state<KPipeline>();
      const int loader_tid = threadIdx.x % 128;
      for (int tile = 0; tile < tiles; ++tile) {
        const bool extra = tile >= main_tiles;
        const int tile_start = (extra ? tile - main_tiles : tile) * 64;
        const int length = extra ? extra_len : main_len;
        const int width = extra ? p.extra_topk : p.topk;
        const int* ids = (extra ? p.extra_indices : p.indices) + size_t(token) * width;
        const int id_lo = tile_start + lane < length ? ids[tile_start + lane] : -1;
        const int id_hi = tile_start + lane + 32 < length ? ids[tile_start + lane + 32] : -1;
        k_pipeline.producer_acquire(write_state);
        const int stage = write_state.index();
        uint8_t* scales = sm.k_sf[stage];
        if (extra) {
#pragma unroll 1
          for (int i = loader_tid; i < 64 * 16; i += 128) {
            const int row = i / 16, group = i % 16, d = (group % 4) * 32;
            const int id = __shfl_sync(0xffffffff, row < 32 ? id_lo : id_hi, row % 32);
            auto* dst = sm.data.kv[stage][group / 4];
            load_fp4_group(p, id, group, dst + MicroLayout{}(row, d),
                           dst + MicroLayout{}(row, d + 16), scales + row * 16 + group);
          }
          k_pipeline.producer_commit(write_state);
        } else {
          if (loader_tid < 64) {
            const int id = loader_tid < 32 ? id_lo : id_hi;
            const auto address = static_cast<uint32_t>(__cvta_generic_to_shared(scales + loader_tid * 16));
            const auto* src = cache_row<Inline, true>(p, false, id);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src),
                         "r"(id >= 0 ? 16 : 0) : "memory");
          }
#pragma unroll 1
          for (int i = loader_tid; i < 64 * 32; i += 128) {
            const int row = i / 32, chunk = i % 32;
            const int id = __shfl_sync(0xffffffff, row < 32 ? id_lo : id_hi, row % 32);
            const auto* src = cache_row<Inline, false>(p, false, id) + chunk * 16;
            auto* dst = sm.data.kv[stage][chunk / 8] + MicroLayout{}(row, (chunk % 8) * 16);
            const auto address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src),
                         "r"(id >= 0 ? 16 : 0) : "memory");
          }
          k_pipeline.producer_commit(write_state, [](uint64_t const* barrier) {
            unsigned address = __shfl_sync(0xffffffff, cute::cast_smem_ptr_to_uint(barrier), 0);
            cutlass::arch::cpasync_barrier_arrive(
                reinterpret_cast<uint64_t const*>(__cvta_shared_to_generic(address)));
          });
        }
        ++write_state;
      }
      k_pipeline.producer_tail(write_state);
      return;
    }
  }

  if (role == Role::load_k) {
    // Phase 1a — K loader: WG2, warps 0/1.
    // Warp 0: K[0:64,   0:256]; warp 1: K[0:64, 256:512].
    // Each warp copies two 128-feature microtiles per candidate tile. Both
    // halves share one K pipeline state; K advances independently of V.
    auto write_state = cutlass::make_producer_start_state<KPipeline>();
    const int loader_tid = threadIdx.x % 64;
#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
      const bool extra = tile >= main_tiles;
      const int tile_start = (extra ? tile - main_tiles : tile) * 64;
      const int length = extra ? extra_len : main_len;
      const int width = extra ? p.extra_topk : p.topk;
      const int* ids = (extra ? p.extra_indices : p.indices) + size_t(token) * width;
      // Cache all 64 sparse row IDs per loader warp, reused across feature slices.
      const int id_lo = tile_start + lane < length ? ids[tile_start + lane] : -1;
      const int id_hi = tile_start + lane + 32 < length ? ids[tile_start + lane + 32] : -1;
#pragma unroll 1
      for (int micro = 0; micro < 2; ++micro) {
        // Acquire FREE before writing either scales or payload. Scale factors
        // are copied once per candidate tile; payload slots advance per microtile.
        k_pipeline.producer_acquire(write_state);
        const int stage = write_state.index();
        if (micro == 0) {
          int id = warp ? id_hi : id_lo;
          uint8_t* dst = sm.k_sf[tile & 1] + loader_tid * 16;
          uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
          const uint8_t* src = cache_row<Inline, true>(p, extra, id);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src),
                       "r"(id >= 0 ? 16 : 0)
                       : "memory");
        }
        uint8_t* dst = sm.data.split.k[stage][warp];
        const int feature_base = micro * 128 + warp * 256;
#pragma unroll 1
        for (int i = lane; i < 64 * 8; i += 32) {
          int n = i / 8, d = (i % 8) * 16;
          int id = __shfl_sync(0xffffffff, n < 32 ? id_lo : id_hi, n % 32);
          uint32_t address =
              static_cast<uint32_t>(__cvta_generic_to_shared(dst + MicroLayout{}(n, d)));
          const uint8_t* src = cache_row<Inline, false>(p, extra, id) + feature_base + d;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src),
                       "r"(id >= 0 ? 16 : 0)
                       : "memory");
        }
        // Publish READY through hardware completion of the preceding async
        // copies. The loader can advance without waiting for those copies here.
        k_pipeline.producer_commit(write_state, [](uint64_t const* barrier) {
          unsigned address = __shfl_sync(0xffffffff, cute::cast_smem_ptr_to_uint(barrier), 0);
          cutlass::arch::cpasync_barrier_arrive(
              reinterpret_cast<uint64_t const*>(__cvta_shared_to_generic(address)));
        });
        ++write_state;
      }
    }
    k_pipeline.producer_tail(write_state);
  } else if (role == Role::load_v) {
    // Phase 1b — V loader: WG2, warps 2/3.
    // The 64 loader threads cooperate on V[0:64, 0:512], advancing through
    // four 128-feature microtiles per candidate tile on their own pipeline.
    auto write_state = cutlass::make_producer_start_state<Pipeline>();
    const int loader_tid = threadIdx.x % 64;
#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
      const bool extra = tile >= main_tiles;
      const int tile_start = (extra ? tile - main_tiles : tile) * 64;
      const int length = extra ? extra_len : main_len;
      const int width = extra ? p.extra_topk : p.topk;
      const int* ids = (extra ? p.extra_indices : p.indices) + size_t(token) * width;
      // Cache all 64 sparse row IDs per loader warp, reused across feature slices.
      const int id_lo = tile_start + lane < length ? ids[tile_start + lane] : -1;
      const int id_hi = tile_start + lane + 32 < length ? ids[tile_start + lane + 32] : -1;
#pragma unroll 1
      for (int micro = 0; micro < 4; ++micro) {
        // Acquire FREE before issuing async writes to scales or payload.
        // Copy the scale tile only on the first microtile, in cache order.
        v_pipeline.producer_acquire(write_state);
        const int stage = write_state.index();
        if (micro == 0) {
          int id = (warp % 2) ? id_hi : id_lo;
          uint8_t* dst = sm.v_sf[tile & 1] + loader_tid * 16;
          uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
          const uint8_t* src = cache_row<Inline, true>(p, extra, id);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src),
                       "r"(id >= 0 ? 16 : 0)
                       : "memory");
        }
        uint8_t* dst = sm.data.split.v[stage];
        const int feature_base = micro * 128;
#pragma unroll 1
        for (int i = loader_tid; i < 64 * 8; i += 64) {
          int n = i / 8, d = (i % 8) * 16;
          int id = __shfl_sync(0xffffffff, n < 32 ? id_lo : id_hi, n % 32);
          uint32_t address =
              static_cast<uint32_t>(__cvta_generic_to_shared(dst + MicroLayout{}(n, d)));
          const uint8_t* src = cache_row<Inline, false>(p, extra, id) + feature_base + d;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src),
                       "r"(id >= 0 ? 16 : 0)
                       : "memory");
        }
        // Publish the async scale and payload copies through the same READY
        // handshake; hardware completes the copy-dependent arrival.
        v_pipeline.producer_commit(write_state, [](uint64_t const* barrier) {
          unsigned address = __shfl_sync(0xffffffff, cute::cast_smem_ptr_to_uint(barrier), 0);
          cutlass::arch::cpasync_barrier_arrive(
              reinterpret_cast<uint64_t const*>(__cvta_shared_to_generic(address)));
        });
        ++write_state;
      }
    }
    v_pipeline.producer_tail(write_state);
  } else if (role == Role::mma_qk) {
    // Phase 2 — QK: WG0. Each warp computes a partial S[16 heads, 64 candidates].
    // warp 0: heads  0:16, features   0:256
    // warp 1: heads 16:32, features   0:256
    // warp 2: heads  0:16, features 256:512
    // warp 3: heads 16:32, features 256:512
    const float* cs = nullptr;
    if constexpr (Mega) cs = p.cos_sin + size_t(p.positions[token]) * 64;
    asm volatile("setmaxnreg.inc.sync.aligned.u32 208;" ::: "memory");
    // Prologue: load Q once, optionally apply RoPE on features 448:512, then
    // retain FP8 Q fragments and their 32-feature scales across all candidate tiles.
    auto cQ = make_identity_tensor(Shape<_16, _256>{});
    auto tQcQ = thr_mma.partition_A(cQ);
    auto tQrQ = make_tensor<E4>(shape(tQcQ));
    auto rQScale = make_tensor<float>(Shape<_2, _8>{});
    const int h0 = head_base + (warp % 2) * 16;
    const int d0 = (warp / 2) * 256;
// No Q SMEM stage. Each A fragment has two rows, eight features/row/lane.
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float q[16];
#pragma unroll
      for (int v = 0; v < 16; v += 4) {
        auto coord = tQcQ(v, 0, k);
        int h = h0 + get<0>(coord), d = d0 + get<1>(coord);
        uint2 packed =
            h < p.heads
                ? *reinterpret_cast<const uint2*>(p.q + (size_t(token) * p.heads + h) * 512 + d)
                : make_uint2(0, 0);
        auto q4 = make_tensor(make_rmem_ptr(reinterpret_cast<bf16*>(&packed)), Layout<_4>{});
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float x = to_float(q4(j));
          if (Mega && d + j >= 448) {
            float y = to_float(q4(j ^ 1));
            x = to_float(to_bf16(mega_rotate<false>(x, y, d + j, cs)));
          }
          q[v + j] = x;
        }
      }
#pragma unroll
      for (int row = 0; row < 2; ++row) {
        float amax = 1.e-4f;
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(q[(j / 4) * 8 + row * 4 + j % 4]));
        amax = row_max4(amax);
        uint32_t bits = (__float_as_uint(amax / 448.f) + 0x007fffff) & 0x7f800000;
        float scale = __uint_as_float(bits);
        rQScale(row, k) = scale;
        auto rQ_packed = recast<uint32_t>(tQrQ);
#pragma unroll
        for (int part = 0; part < 2; ++part) {
          int v = part * 8 + row * 4;
          rQ_packed(part * 2 + row, 0, k) =
              cvt_e4m3x4(q[v] / scale, q[v + 1] / scale, q[v + 2] / scale, q[v + 3] / scale);
        }
      }
    }
    auto cS = make_identity_tensor(Shape<_16, _64>{});
    auto tScS = thr_mma.partition_C(cS);
    auto tSrS = thr_mma.partition_fragment_C(cS);

    typename KPipeline::PipelineState read_state;
    for (int tile = 0; tile < tiles; ++tile) {
      const int slot = tile & 1;
      // Reuse a score slot only after PV has copied its previous contents.
      if (tile >= 2) bar_sync_alt<4, 5, 256>(slot);
      const bool extra = tile >= main_tiles;
      const int tile_start = (extra ? tile - main_tiles : tile) * 64;
      const int length = extra ? extra_len : main_len;
      const int width = extra ? p.extra_topk : p.topk;
      const int* ids = (extra ? p.extra_indices : p.indices) + size_t(token) * width;
      clear(tSrS);
      // Contract the warp's 256 features in eight 32-feature MMA steps.
      // Each READY microtile supplies four steps; release it after the last read.
      // Capture the scales for each feature half when its microtile is READY.
      auto rKScale = make_tensor<uint32_t>(Shape<_2, _2, _8>{});  // (micro, candidate-pair, N tile)
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int micro = k / 4;
        const int stage = read_state.index();
        if (k % 4 == 0) {
          if constexpr (ExtraFp4) {
            if (k == 0) k_pipeline.consumer_wait(read_state);
          } else {
            k_pipeline.consumer_wait(read_state);
          }
          if (k == 0) {
            const uint8_t* scales = sm.k_sf[ExtraFp4 ? stage : slot];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
              for (int c = 0; c < 2; ++c) {
                const int candidate = get<1>(tScS(c, 0, n));
                const uint2 packed =
                    *reinterpret_cast<const uint2*>(scales + candidate * 16 + d0 / 32);
                rKScale(0, c, n) = packed.x;
                rKScale(1, c, n) = packed.y;
              }
            }
          }
        }
        auto* kv = ExtraFp4 ? sm.data.kv[stage][(warp / 2) * 2 + micro]
                            : sm.data.split.k[stage][warp / 2];
        auto sK = make_tensor(make_smem_ptr(reinterpret_cast<E4*>(kv)), MicroLayout{});
        auto sKTile = local_tile(sK, Shape<_64, _32>{}, make_coord(_0{}, k % 4));
        auto tSrK = make_tensor<E4>(Shape<Shape<_4, _2>, _8, _1>{});
        auto rPartial = thr_mma.partition_fragment_C(cS);
        clear(rPartial);
        auto copy_mma = make_tiled_mma(SM89_16x8x32_F32E4M3E4M3F32_TN{},
                                       Layout<Shape<_1, _1, _1>>{}, Tile<_16, _16, _32>{});
        auto copy_k = make_tiled_copy_B(Copy_Atom<SM75_U32x4_LDSM_N, E4>{}, copy_mma);
        auto thr_copy_k = copy_k.get_slice(lane);
        auto tSrK_cv = thr_copy_k.retile_D(tSrK);
        copy(copy_k, thr_copy_k.partition_S(sKTile), tSrK_cv);
        gemm(mma, tQrQ(_, _, k), tSrK(_, _, 0), rPartial);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            auto coord = tScS(v, 0, n);
            int row = get<0>(coord) / 8;
            uint8_t sf = (rKScale(micro, v % 2, n) >> ((k % 4) * 8)) & 255;
            float scale = rQScale(row, k) * ue8(sf);
            tSrS(v, 0, n) += rPartial(v, 0, n) * scale;
          }
        }
        if constexpr (!ExtraFp4) {
          if (k % 4 == 3) {
            k_pipeline.consumer_release(read_state);
            ++read_state;
          }
        }
      }
      if constexpr (ExtraFp4) ++read_state;
      // Combine feature halves: warps 0/1 store their partial scores; warps 2/3
      // add the other half, apply attention scaling and mask invalid candidates.
      // Publish S-ready only after all 512 features have contributed.
      auto sS = make_tensor(
          make_smem_ptr(sm.scores[slot] + (warp % 2) * 16 * 64),
          composition(
              Swizzle<2, 3, 3>{},
              make_layout(Layout<Shape<_2, _2, _4>, Stride<_128, _64, _256>>{}, Layout<_64>{})));
      auto tSsS = thr_mma.partition_C(sS);
      if (warp < 2) copy_aligned(tSrS, tSsS);
      bar_sync_t<1, 128>();
      if (warp >= 2) {
        auto rOther = make_tensor_like(tSrS);
        copy_aligned(tSsS, rOther);
// A visited tile has length > 0. Clamp only the index load to keep
// tail accesses in bounds; retain the original position for masking.
// Each candidate occurs in two head rows of the C fragment.
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            int candidate = get<1>(tScS(c, 0, n));
            int position = tile_start + candidate;
            int id = ids[min(position, length - 1)];
            int valid = int(position < length) & int(id >= 0);
#pragma unroll
            for (int row = 0; row < 2; ++row) {
              int v = row * 2 + c;
              float score = (rOther(v, 0, n) + tSrS(v, 0, n)) * (p.sm_scale * LOG2E);
              tSrS(v, 0, n) = valid ? score : -INFINITY;
            }
          }
        }
        copy_aligned(tSrS, tSsS);
      }
      bar_sync_t<1, 128>();
      bar_arrive_alt<2, 3, 256>(slot);
    }
  } else if (role == Role::mma_pv) {
    // Phase 3 — Online softmax and PV: WG1.
    // Warp w owns heads [8*w, 8*(w+1)) and all 512 output features.
    // Running max, denominator and unnormalized output survive across tiles.
    asm volatile("setmaxnreg.inc.sync.aligned.u32 256;" ::: "memory");
    // CuTe GEMM modes: M=features, N=heads, K=candidates.
    // A=V^T[512,64], B=P[8,64], C=O^T[512,8]. Four lanes own one head's P.
    const int h0 = head_base + warp * 8;
    auto cP = make_identity_tensor(Shape<_8, _64>{});
    auto tPcP = thr_mma.partition_B(cP);
    auto rP = make_tensor<float>(shape(tPcP));
    auto rP8 = make_tensor<E4>(shape(tPcP));
    auto cO = make_identity_tensor(Shape<_512, _8>{});
    auto tOcO = thr_mma.partition_C(cO);
    auto rO = thr_mma.partition_fragment_C(cO);
    clear(rO);
    float row_m = -INFINITY, row_l = 0.f;
    const int own_head = lane / 4;
    Pipeline::PipelineState read_state;
    typename KPipeline::PipelineState shared_state;
    for (int tile = 0; tile < tiles; ++tile) {
      int slot = tile & 1;
      // Acquire S-ready, copy the score tile to registers, then return S-free.
      // QK may reuse SMEM while this warp computes softmax and PV from registers.
      bar_sync_alt<2, 3, 256>(slot);
      auto sS = make_tensor(
          make_smem_ptr(sm.scores[slot] + warp * 8 * 64),
          composition(
              Swizzle<2, 3, 3>{},
              make_layout(Layout<Shape<_2, _2, _2>, Stride<_128, _64, _256>>{}, Layout<_64>{})));
      copy(thr_mma.partition_B(sS), rP);
      bar_arrive_alt<4, 5, 256>(slot);
      // Scores use log2 units: P=exp2(S-new_m). Rescale the old denominator
      // and output by alpha=exp2(old_m-new_m) before adding this tile.
      float tile_m = -INFINITY;
#pragma unroll
      for (int i = 0; i < size(rP); ++i) tile_m = fmaxf(tile_m, rP(i));
      float new_m = fmaxf(row_m, row_max4(tile_m));
      float alpha = isfinite(row_m) ? exp2f(row_m - new_m) : 0.f;
      float tile_l = 0.f;
#pragma unroll
      for (int i = 0; i < size(rP); ++i) {
        rP(i) = isfinite(rP(i)) ? exp2f(rP(i) - new_m) : 0.f;
        tile_l += rP(i);
      }
      row_l = row_l * alpha + row_sum4(tile_l);
      row_m = new_m;
      // Each thread owns two head columns. Compute their rescaling factors
      // once to avoid repeating shuffles for every feature tile.
      float alpha0 = __shfl_sync(0xffffffff, alpha, (lane % 4) * 8);
      float alpha1 = __shfl_sync(0xffffffff, alpha, (lane % 4) * 8 + 4);
#pragma unroll
      for (int m = 0; m < 32; ++m) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          rO(v, m, 0) *= (v % 2 == 0 ? alpha0 : alpha1);
        }
      }
      // Visit all 16 output-feature groups (32 features each). Four groups
      // consume one 128-feature V microtile, followed by its FREE release.
      // A native-layout word holds four adjacent feature-group scales for one
      // candidate. Load it once per microtile and select its byte per group.
      auto rVScale = make_tensor<uint32_t>(Shape<_8, _2>{});  // (candidate fragment, K tile)
#pragma unroll
      for (int group = 0; group < 16; ++group) {
        const int micro = group / 4;
        const int stage = ExtraFp4 ? shared_state.index() : read_state.index();
        if (group % 4 == 0) {
          if constexpr (ExtraFp4) {
            if (group == 0) k_pipeline.consumer_wait(shared_state);
          } else {
            v_pipeline.consumer_wait(read_state);
          }
          const auto* scales = ExtraFp4 ? sm.k_sf[stage] : sm.v_sf[slot];
#pragma unroll
          for (int k = 0; k < 2; ++k) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
              int n = get<1>(tPcP(v, 0, k));
              rVScale(v, k) =
                  *reinterpret_cast<const uint32_t*>(scales + n * 16 + micro * 4);
            }
          }
        }
        // Fold V's per-candidate scale into P for this output-feature group:
        // rScaled[h,n] = P[h,n] * V_scale[n,group]. Requantize that product
        // over PQuantGroup candidates; MMA consumes the stored FP8 V bytes.
        auto rScaled = make_tensor_like(rP);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
#pragma unroll
          for (int v = 0; v < 8; ++v)
            rScaled(v, 0, k) = rP(v, 0, k) * ue8((rVScale(v, k) >> ((group % 4) * 8)) & 255);
        }
        // B's K mode is (candidate=32, candidate-group=2). Keep the
        // 64-candidate load tile independent of the P quantization extent.
        float p_scale[64 / PQuantGroup];
#pragma unroll
        for (int g = 0; g < 64 / PQuantGroup; ++g) {
          float amax = 1.e-10f;
#pragma unroll
          for (int k = 0; k < PQuantGroup / 32; ++k) {
#pragma unroll
            for (int v = 0; v < 8; ++v)
              amax = fmaxf(amax, fabsf(rScaled(v, 0, g * (PQuantGroup / 32) + k)));
          }
          p_scale[g] = row_max4(amax) / 448.f;
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          auto rP8_packed = recast<uint32_t>(rP8(_, _, k));
          float scale = p_scale[k / (PQuantGroup / 32)];
#pragma unroll
          for (int i = 0; i < size(rP8_packed); ++i)
            rP8_packed(i) =
                cvt_e4m3x4(rScaled(i * 4, 0, k) / scale, rScaled(i * 4 + 1, 0, k) / scale,
                           rScaled(i * 4 + 2, 0, k) / scale, rScaled(i * 4 + 3, 0, k) / scale);
        }
        auto* kv = ExtraFp4 ? sm.data.kv[stage][micro] : sm.data.split.v[stage];
        auto sVStage = make_tensor(make_smem_ptr(reinterpret_cast<E4*>(kv)), MicroTransposed{});
        auto sV = local_tile(sVStage, Shape<_32, _64>{}, make_coord(group % 4, _0{}));
        auto rV = thr_mma.partition_fragment_A(sV);
        auto tiled_copy = make_tiled_copy_A(Copy_Atom<SM120_U8x16_LDSM_T_RAW, E4>{}, mma);
        auto thr_copy = tiled_copy.get_slice(lane);
        auto rV_cv = thr_copy.retile_D(rV);
        copy(tiled_copy, thr_copy.partition_S(sV), rV_cv);
        auto rPV = thr_mma.partition_fragment_C(make_identity_tensor(Shape<_32, _8>{}));
#pragma unroll
        for (int g = 0; g < 64 / PQuantGroup; ++g) {
          clear(rPV);
          if constexpr (PQuantGroup == 64)
            gemm(mma, rV, rP8, rPV);
          else
            gemm(mma, rV(_, _, g), rP8(_, _, g), rPV);
          float scale0 = __shfl_sync(0xffffffff, p_scale[g], (lane % 4) * 8);
          float scale1 = __shfl_sync(0xffffffff, p_scale[g], (lane % 4) * 8 + 4);
#pragma unroll
          for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int v = 0; v < 4; ++v)
              rO(v, group * 2 + m, 0) += rPV(v, m, 0) * (v % 2 == 0 ? scale0 : scale1);
          }
        }
        if constexpr (ExtraFp4) {
          if (group == 15) {
            k_pipeline.consumer_release(shared_state);
            ++shared_state;
          }
        } else if (group % 4 == 3) {
          v_pipeline.consumer_release(read_state);
          ++read_state;
        }
      }
    }
    // Supported head counts are multiples of eight. All pipeline/barrier
    // participation is complete; each PV warp now owns eight valid heads or none.
    if constexpr (!FullHeadTiles) {
      if (h0 >= p.heads) return;
    }
    const float* cs = nullptr;
    if constexpr (Mega) cs = p.cos_sin + size_t(p.positions[token]) * 64;
    // Phase 4 — PV epilogue, once all main and extra candidate tiles are consumed.
    // The sink contributes to the softmax denominator but has no value vector.
    // Write LSE in the caller's units; an empty row without a sink gets -infinity
    // and zero output. Normalize at the BF16 context rounding boundary.
    float denominator = row_l;
    float out_factor = 1.f;
    float sink = p.sink ? p.sink[h0 + own_head] * LOG2E : -INFINITY;
    if (sink == INFINITY) {
      out_factor = 0.f;
      denominator = 1.f;
      if ((lane % 4) == 0) p.lse[size_t(token) * p.lse_stride + h0 + own_head] = INFINITY;
    } else if (sink != -INFINITY) {
      float shift = fmaxf(row_m, sink);
      out_factor = isfinite(row_m) ? exp2f(row_m - shift) : 0.f;
      denominator = row_l * out_factor + exp2f(sink - shift);
      if ((lane % 4) == 0)
        p.lse[size_t(token) * p.lse_stride + h0 + own_head] =
            (shift + log2f(denominator)) * p.lse_scale;
    } else if ((lane % 4) == 0) {
      p.lse[size_t(token) * p.lse_stride + h0 + own_head] =
          row_l > 0.f ? (row_m + log2f(row_l)) * p.lse_scale : -INFINITY;
    }
    // Mega=false writes BF16 context. Mega=true applies inverse RoPE to the
    // normalized BF16 context, then emits FP8 output and one scale per 32 features.
    // Whole inactive PV warps have exited; output stores need no head predicates.
    float norm = denominator > 0.f ? out_factor / denominator : 0.f;
    float norm0 = __shfl_sync(0xffffffff, norm, (lane % 4) * 8);
    float norm1 = __shfl_sync(0xffffffff, norm, (lane % 4) * 8 + 4);
#pragma unroll
    for (int group = 0; group < 16; ++group) {
      float vals[8];
#pragma unroll
      for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          auto coord = tOcO(v, group * 2 + m, 0);
          int d = get<0>(coord);
          float x = to_float(to_bf16(rO(v, group * 2 + m, 0) * (v % 2 == 0 ? norm0 : norm1)));
          if constexpr (Mega) {
            float y = __shfl_xor_sync(0xffffffff, x, 4);
            vals[m * 4 + v] = mega_rotate<false>(x, y, d, cs, true);
          } else {
            int h = h0 + get<1>(coord);
            p.bf16_output[(size_t(token) * p.heads + h) * 512 + d] = to_bf16(x);
          }
        }
      }
      if constexpr (Mega) {
#pragma unroll
        for (int head_col = 0; head_col < 2; ++head_col) {
          float amax = 1.e-4f;
#pragma unroll
          for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(vals[j * 2 + head_col]));
#pragma unroll
          for (int delta = 4; delta <= 16; delta *= 2)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, delta));
          uint32_t bits = (__float_as_uint(amax / 448.f) + 0x007fffff) & 0x7f800000;
          float inv = __uint_as_float(0x7f000000u - bits);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int m = j / 2, v = (j % 2) * 2 + head_col;
            auto coord = tOcO(v, group * 2 + m, 0);
            int d = get<0>(coord), h = h0 + get<1>(coord);
            size_t offset = (size_t(token) * p.heads + h) * 512 + d;
            p.output[offset] = quantize_e4m3_byte(vals[j * 2 + head_col] * inv);
            if ((d % 32) == 0) p.scales[offset / 32] = bits >> 23;
          }
        }
      }
    }
  } else {
    CUTE_INVALID_CONTROL_PATH("Unreachable prefill role");
  }
}
}  // namespace flashinfer::sparse_mla_sm120::cute_prefill::integrated
