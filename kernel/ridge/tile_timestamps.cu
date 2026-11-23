// tile_timestamps.cu: phase C experiment "ts" of results/ridge_below_ts.md. A copy of producer_variants.cu with one new config key:
//   ts=0 (default): the kernel is the same code as producer_variants.cu (template parameter TS = 0, the new code is compiled out).
//   ts=1: per-tile timestamps (clock64) on 1 tile in 2^tss (key tss, default 6 = 1 in 64; the first run used 1 in 16 and cost 6 %), after the window start (the first CAP = 4096 samples per block,
//         then stop). Only for pv = 0, naive (I >= 0) and opt (I = 128, 192). Per sampled tile t:
//           c1 = producer: start of the iteration (before the empty-slot wait)
//           c2 = producer: after the empty wait returned
//           c3 = producer: after the TMA issue (expect_tx + load) returned
//           c4 = consumer: after the full-barrier wait for tile t returned (MMA warp; for I = 0 the same loop thread)
//           inf = producer, after c3: bit d-1 set if tile t - d (d = 1..11) has not completed its load (test_wait on full[]);
//                 popcount + 1 (the tile t itself) = loads in flight at the issue of tile t.
//         The record (8 x u64) is written to a per-block device buffer (global); the host prints per-row summary fields
//         (ts_*) in the JSON and, if LM_OUT is set, writes the raw records of 2 blocks to $LM_OUT/ts_<LM_TAG>_<row>.bin.
// Original header of producer_variants.cu follows.
// producer_variants.cu: phase B of results/ridge_below.md (the loss below the ridge). A copy of ridge.cu (commit 014c66f) with:
//   - producer variants (template PV; P0 = the ridge.cu producer):
//       PV 1 = PT : the stop test (globaltimer read) once per 16 tiles, not on each tile
//       PV 2 = PH : two TMA boxes of 64 rows (8 KB each) per slot, the same 16 KB and the same smem layout
//       PV 3 = P1D: one 1-D cp.async.bulk of 16 KB contiguous bytes per slot (no tensor map; smem not swizzled,
//                   the MMA timing does not depend on the values)
//       PV 4, 5, 6 = D6, D3, D1: at most D = 6, 3, 1 loads in flight (before the load of tile t the producer waits for
//                   full[t - D]); the ring and the MMA side are unchanged. D1 = one load at a time (the load latency).
//   - heater blocks (config h=<int> hdata=zero|urand): blocks n <= b < n + h run the I = inf MMA loop (no HBM loads) on
//     their own SMs. They load the chip to set the power cap (the clock) without HBM traffic. Only blocks b < n count.
// Built only as build/ridge/producer_variants (arms naive and opt). ridge.cu is not changed.
// ridge.cu: the power cap at the ridge point, with a naive and an optimized MMA issue loop (B200, sm_100a, bf16).
// Results: results/ridge.md. Setup: kernel/README.md (section "Ridge-point kernel"). Main arm: opt.
//
// The kernel is a cut-down version of the first kernel of the study (see results/ridge_baseline.md).
// One persistent CTA per SM (224 KB smem), 2 warps:
//   thread 0  (producer): TMA ring of S = 12 slots of 16 KB A tiles (128 rows x 128 B, SW128) from a 4 GB HBM buffer
//              (each CTA walks its own region, no L2 reuse). full[s]: expect_tx; empty[s]: released by the MMA warp.
//              It reads the globaltimer on each tile for the stop test.
//   thread 1  (probe): clock64 vs globaltimer over the window (the SM clock of the row).
//   warp 1    (MMA): waits full[s], issues n tcgen05.mma (cta_group::1, M128 N256 K16, 128 cycles of tensor work each) with
//              the arrived tile as A and a resident 32 KB B tile, then tcgen05.commit -> empty[s].
//              n per tile follows a Bresenham sequence, so the mean MMAs per tile is I / 64 (I = FLOP per HBM byte).
//
// Arms (the MMA warp loop only; the producer and the probe are the same in all arms):
//   naive = the base loop shape: slot t % 12, n from the Bresenham counter, poll full[s] (try_wait in a loop),
//           n MMAs, one commit per tile. The window counter (globaltimer read + test) runs once per 16 tiles.
//   K     = n is a compile-time constant (NK) and the 12 slots are unrolled (no modulo, no Bresenham counter).
//   L     = after the MMAs of a tile, a non-blocking test of the next full[]; if it passed, the next wait is skipped.
//   C2    = one commit per 2 tiles (odd slots); the producer waits on empty[s | 1].
//   opt   = K + L + C2. All 8 combinations are built: naive, K, L, C2, KL, KC2, LC2, opt.
// Anchors: I = 0 (TMA only, the MMA warp releases each slot with a plain arrive), I = inf (MMA only on a resident tile).
// noload=1 (I > 0): the producer arrives on full[s] with no TMA (the loop alone, no HBM traffic).
//
// Work is counted by the MMA warp for ticks inside the window [t0 + win_a dur, t0 + win_b dur]; the host reads the NVML
// energy counter at the same edges. Configs on stdin, one per line:
//   I=<int|inf> data=zero|urand arm=<arm> [n=148] [dur_s=3.5] [win_a=0.4] [win_b=0.95] [pre_idle_ms=300] [noload=0] [name=..]
// One JSON line per config on stdout (the arm is in "xarm").
// Not checked: the numerical result (the accumulators are not read).
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <thread>
#include <vector>
#include "../ptx.cuh"   // kernel/ptx.cuh (mbarrier, TMA, tcgen05 wrappers)
#include "host.cuh"   // kernel/ridge/host.cuh (NVML sampler, device init, config parser)

constexpr int S = 12;                       // ring slots (12 x 16 KB + 32 KB B = 224 KB)
constexpr int TILE = 16384;                 // A tile bytes: 128 rows x 128 B
constexpr int BBYTES = 256 * 128;           // resident B tile: N = 256 rows x 128 B
constexpr int SMEM_BYTES = BBYTES + S * TILE + 1024;
constexpr int ROWS = 262144, COLS = 8192;   // 4 GB buffer viewed as bf16 [ROWS][COLS] (16 KB per row)
constexpr int NT = 64;                      // 2 warps: warp 0 = producer (thread 0) + probe (thread 1), warp 1 = MMA
constexpr int TICK = 16;                    // tiles per window-counter update (one timer read per 16 tiles)
constexpr int CAP = 4096;                   // ts: samples per block
constexpr int XK = 2, XL = 4, XC2 = 8;      // arm bits

struct Params {
  CUtensorMap tm;
  int n_active, data, I, noload;
  long long dur_ns, win_a_ns, win_b_ns;
  u64* t0; volatile int* h_flag;
  u64* blk;                                 // per block: [0] flop [1] bytes [2] mma cycles [3] mma ns [4] smid [5]/[6] probe cycles/ns
  CUtensorMap tm2;                          // PH: box of 64 rows
  const uint8_t* buf;                       // P1D: the HBM buffer
  int n_heat, hdata;                        // heater blocks and their smem data
  int ts_shift;                             // ts=1: one tile in 2^ts_shift is sampled (key tss, default 6 = 1 in 64)
  u64* ts;                                  // ts=1: per block CAP records of 8 u64 [t+1, c1, c2, c3, c4, tc+1, inf, packed(c2b-c2 | c2c-c2b<<24 | c3-c2c<<44)]
};
DEVI void bulk_load_1d(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ u64 gt() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI u64 gt_w() { return __shfl_sync(0xffffffffu, gt(), 0); }   // warp-uniform time
__host__ __device__ __forceinline__ unsigned hash32(unsigned x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
// urand word: a bf16 pair, each with a random sign and |v| in [0.5, 1) 
__host__ __device__ __forceinline__ unsigned rand_word(unsigned h) {
  unsigned h2 = hash32(h + 99);
  unsigned lo = ((h >> 31) << 15) | (126u << 7) | (h & 127u), hi = ((h2 >> 31) << 15) | (126u << 7) | (h2 & 127u);
  return lo | (hi << 16);
}
DEVI bool mbar_test_wait(uint32_t addr, uint32_t parity) {   // non-blocking test (arm L)
  uint32_t ok;
  asm volatile("{\n .reg .pred P;\n mbarrier.test_wait.parity.shared::cta.b64 P, [%1], %2;\n selp.u32 %0, 1, 0, P;\n}\n"
               : "=r"(ok) : "r"(addr), "r"(parity) : "memory");
  return ok != 0;
}

// ---------------- MMA warp (all 32 lanes run it; elect.sync inside the issue picks one lane)
template <int V, int NK, int TS>
__device__ __forceinline__ void mma_role(const Params& p, uint8_t* smem, uint32_t tm, uint64_t* full, uint64_t* empty, uint64_t* fin,
                                         volatile int* s_stop, volatile int* s_nissued, volatile int* s_ts0, u64 tend, u64 w0, u64 w1, bool heat) {
  uint8_t* Bs = smem; uint8_t* As = smem + BBYTES;
  const int b = blockIdx.x;
  constexpr uint32_t idesc = make_idesc_bf16(128, 256);
  constexpr int u = 64;                                           // FLOP/B of one MMA on one 16 KB tile
  constexpr u64 fl_mma = 2ull * 128 * 256 * 16;
  const uint64_t bd = make_sdesc_k_sw128(smem_u32(Bs));
  u64 cF = 0, cB = 0, c0 = 0, g0 = 0, c1 = 0, g1 = 0; bool in = false;
  auto tick = [&](u64 f, u64 by) {                                // window counter: one globaltimer read
    const u64 now = gt_w();
    if (now >= w0 && now < w1) { cF += f; cB += by; if (!in) { in = true; c0 = clock64(); g0 = now; } c1 = clock64(); g1 = now; }
  };
  uint32_t acc = 0;
  auto ts_c4 = [&](int t) {                                       // ts=1: the full wait of tile t returned (1 tile in 16)
    if constexpr (TS) {
      if ((t & ((1 << p.ts_shift) - 1)) == 0) {
        const int t0s = *s_ts0;
        if (t0s >= 0 && t >= t0s && ((t - t0s) >> p.ts_shift) < CAP && (threadIdx.x & 31) == 0) {
          u64* r = p.ts + ((size_t)b * CAP + ((t - t0s) >> p.ts_shift)) * 8; r[4] = (u64)clock64(); r[5] = (u64)t + 1;
        }
      }
    }
  };
  if (heat || p.I < 0) {
    // I = inf (also the heater blocks): batches of 64 MMAs on the resident A slot 0, two batches in flight (commit to empty[0] / empty[1])
    const uint64_t ad = make_sdesc_k_sw128(smem_u32(As));
    uint32_t ph[2] = {0, 0}; int it = 0;
    for (;;) {
      if (gt_w() >= tend) break;
      const int q = it & 1;
#pragma unroll 1
      for (int j = 0; j < 16; j++)
#pragma unroll
        for (int k = 0; k < 4; k++) { umma_bf16_ss_w(tm, ad + 2 * k, bd + 2 * k, idesc, acc); acc = 1; }
      umma_commit_w(&empty[q]);
      if (it > 0) { mbar_wait(&empty[q ^ 1], ph[q ^ 1]); ph[q ^ 1] ^= 1; }
      it++;
      tick(64 * fl_mma, 0);
    }
  } else if (p.I == 0) {
    // I = 0: TMA only; release each slot with a plain arrive (the naive loop shape, no MMA)
    int nt = 0;
    for (int t = 0;; t++) {
      const int s = t % S; const uint32_t fa = smem_u32(&full[s]), par = (t / S) & 1;
      bool got;
      for (;;) {
        got = __shfl_sync(0xffffffffu, (int)mbar_try_wait(fa, par), 0);
        if (got || __shfl_sync(0xffffffffu, (int)(*s_stop && t >= *s_nissued), 0)) break;
      }
      if (!got) break;
      ts_c4(t);
      mbar_arrive_w(&empty[s]);
      if (++nt == TICK) { tick(0, (u64)TICK * TILE); nt = 0; }
    }
  } else {
    // I > 0: the study loop. Without K: the naive shape (t % S, Bresenham n). With K: n = NK, unrolled slots.
    constexpr bool bK = V & XK, bL = V & XL, bC2 = V & XC2;
    const int nb = p.I / u, rem = p.I % u;
    bool pre = false; u64 pf = 0, pb = 0; int nt = 0;
    auto wait_full = [&](int s, uint32_t par, int t) -> bool {      // poll full[s]; L skips it when the look-ahead test passed
      if (bL && pre) return true;
      const uint32_t fa = smem_u32(&full[s]);
      bool got;
      for (;;) {
        got = __shfl_sync(0xffffffffu, (int)mbar_try_wait(fa, par), 0);
        if (got || __shfl_sync(0xffffffffu, (int)(*s_stop && t >= *s_nissued), 0)) break;
      }
      if (got) ts_c4(t);
      return got;
    };
    auto finish = [&](int s, int s2, uint32_t par2, int n, int tt) {        // after the MMAs of the tile in slot s
      if constexpr (bL) {
        pre = __shfl_sync(0xffffffffu, (int)mbar_test_wait(smem_u32(&full[s2]), par2), 0);
        if constexpr (TS) { if (pre) ts_c4(tt + 1); }                // ts: the look-ahead test passed for tile tt + 1 (its wait is skipped)
      }
      if constexpr (bC2) { if (s & 1) umma_commit_w(&empty[s]); }   // odd slot: one commit covers the pair (s - 1, s)
      else umma_commit_w(&empty[s]);
      pf += n * fl_mma; pb += TILE;                                  // count in registers, one timer read per 16 tiles
      if (++nt == TICK) { tick(pf, pb); pf = 0; pb = 0; nt = 0; }
    };
    if constexpr (!bK) {
      int qacc = 0;
      for (int t = 0;; t++) {
        const int s = t % S;
        const uint32_t par = (t / S) & 1;
        if (!wait_full(s, par, t)) break;
        int n = nb; qacc += rem; if (qacc >= u) { qacc -= u; n++; }
        const uint64_t ad = make_sdesc_k_sw128(smem_u32(As + s * TILE));
#pragma unroll 1
        for (int j = 0; j < n; j++) { const int k = j & 3; umma_bf16_ss_w(tm, ad + 2 * k, bd + 2 * k, idesc, acc); acc = 1; }
        finish(s, (t + 1) % S, ((t + 1) / S) & 1, n, t);
      }
    } else {
      const uint64_t ad0 = make_sdesc_k_sw128(smem_u32(As));
      uint32_t par = 0;
      for (int r = 0;; r++) {
#pragma unroll
        for (int s = 0; s < S; s++) {                                // compile-time slot
          if (!wait_full(s, par, r * S + s)) goto done;
          const uint64_t ad = ad0 + (uint64_t)(s * (TILE >> 4));
#pragma unroll
          for (int i = 0; i < NK; i++) { umma_bf16_ss_w(tm, ad + 2 * (i & 3), bd + 2 * (i & 3), idesc, acc); acc = 1; }
          finish(s, s + 1 < S ? s + 1 : 0, s + 1 < S ? par : par ^ 1, NK, r * S + s);
        }
        par ^= 1;
      }
    }
  done:;
  }
  umma_commit_w(fin);
  mbar_wait(fin, 0);                                               // all MMAs done before TMEM dealloc
  if ((threadIdx.x & 31) == 0) {
    p.blk[b * 16 + 0] = cF; p.blk[b * 16 + 1] = cB; p.blk[b * 16 + 2] = c1 - c0; p.blk[b * 16 + 3] = in ? g1 - g0 : 0;
    unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); p.blk[b * 16 + 4] = sm;
  }
}

template <int V, int NK = 0, int PV = 0, int TS = 0>
__global__ void __launch_bounds__(NT, 1) ridge_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* As = smem + BBYTES;                                     // slot s at As + s * TILE (1024-B aligned)
  __shared__ uint64_t full[S], empty[S], fin;
  __shared__ uint32_t s_tmem; __shared__ volatile int s_stop, s_nissued, s_ts0;
  const int b = blockIdx.x, tid = threadIdx.x;
  if (b >= p.n_active + p.n_heat) return;
  const bool heat = b >= p.n_active;
  const int dat = heat ? p.hdata : p.data;
  for (int i = tid; i < (BBYTES + S * TILE) / 4; i += NT)          // B and all A slots (A slot 0 is the operand for I = inf)
    ((unsigned*)smem)[i] = dat ? rand_word(hash32(b * 1000003u + i * 7u + 12345u)) : 0u;
  fence_proxy_async_smem();
  if (tid == 0) {
    for (int s = 0; s < S; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], 1); }
    mbar_init(&fin, 1); fence_mbar_init(); s_stop = 0; s_nissued = 0; s_ts0 = -1;
    u64 old = atomicCAS(p.t0, 0ull, gt() + 300000ull);              // common start time, 300 us ahead
    if (old == 0ull) { *p.h_flag = 1; __threadfence_system(); }
  }
  if (tid >= 32) { tmem_alloc(&s_tmem, 256); tmem_relinquish(); }
  tc_fence_before(); __syncthreads(); tc_fence_after();
  const u64 t0 = *(volatile u64*)p.t0, tend = t0 + p.dur_ns, w0 = t0 + p.win_a_ns, w1 = t0 + p.win_b_ns;
  while (gt() < t0) {}

  if (tid == 0 && p.I >= 0 && !heat) {
    // ---------------- producer: TMA ring
    const int r0 = (int)((long long)b * ROWS / p.n_active);
    int nrb = ROWS / p.n_active / 128; if (nrb < 1) nrb = 1;
    int nsamp = 0;
    for (int t = 0;; t++) {
      const int s = t % S;
      u64 c1 = 0, c2 = 0, c2b = 0, c2c = 0;
      const bool cand = TS && ((t & ((1 << p.ts_shift) - 1)) == 0 && nsamp < CAP);   // candidate tile: the clocks are read only here
      if constexpr (TS) { if (cand) c1 = clock64(); }
      mbar_wait(&empty[(V & XC2) ? (s | 1) : s], ((t / S) & 1) ^ 1);   // C2: slot pairs share empty[s | 1]
      if constexpr (TS) { if (cand) c2 = clock64(); }
      bool samp = false;
      if constexpr (TS) {                             // ts: the same stop test, the timer value also gates the sampling
        const u64 nw = gt();
        if (nw >= tend) { s_nissued = t; __threadfence_block(); s_stop = 1; break; }
        if (cand) c2b = clock64();                    // after the stop-test timer read
        if (cand && nw >= w0 && nw < w1) { samp = true; if (nsamp == 0) { s_ts0 = t; __threadfence_block(); } }
      } else
      if ((PV != 1 || (t & 15) == 0) && gt() >= tend) { s_nissued = t; __threadfence_block(); s_stop = 1; break; }
      const int col = (t & 127) * 64;                 // 128 boxes of 64 bf16 per 16 KB row, then the next 128-row block
      int row = r0 + ((t >> 7) % nrb) * 128; if (row > ROWS - 128) row = ROWS - 128;
      if (p.noload) { mbar_arrive(&full[s]); continue; }   // noload: slot handed over at once, no HBM traffic
      if constexpr (PV >= 4) {                        // D6 / D3 / D1: wait until tile t - D has arrived
        constexpr int D = PV == 4 ? 6 : PV == 5 ? 3 : 1;
        if (t >= D) { const int u = t - D; mbar_wait(&full[u % S], (u / S) & 1); }
      }
      mbar_arrive_expect_tx(&full[s], TILE);
      if constexpr (TS) { if (cand) c2c = clock64(); }                 // after expect_tx
      if constexpr (TS) {
        // ts: the issue is the plain P0 TMA load; c3 and inf are stored right after it
        tma_load_2d(As + s * TILE, &p.tm, &full[s], col, row);
        if (samp) {
          const u64 c3 = clock64();
          uint32_t m = 0;
#pragma unroll
          for (int d = 1; d < S; d++) {
            const int u = t - d;
            if (u >= 0 && !mbar_test_wait(smem_u32(&full[u % S]), (u / S) & 1)) m |= 1u << (d - 1);
          }
          u64* r = p.ts + ((size_t)b * CAP + nsamp) * 8; nsamp++;
          r[0] = (u64)t + 1; r[1] = c1; r[2] = c2; r[3] = c3; r[6] = m;
          r[7] = (c2b - c2) | ((c2c - c2b) << 24) | ((c3 - c2c) << 44);   // timer read | expect_tx | TMA issue (+ the c3 read)
        }
      } else
      if constexpr (PV == 2) {
        tma_load_2d(As + s * TILE, &p.tm2, &full[s], col, row);
        tma_load_2d(As + s * TILE + TILE / 2, &p.tm2, &full[s], col, row + 64);
      } else if constexpr (PV == 3) {
        bulk_load_1d(As + s * TILE, p.buf + (size_t)(row + (t & 127)) * TILE, TILE, &full[s]);
      } else {
        tma_load_2d(As + s * TILE, &p.tm, &full[s], col, row);
      }
    }
  } else if (tid == 1) {
    // ---------------- probe lane (warp 0 never issues tcgen05): clock64 vs globaltimer over the window
    u64 g = gt(); while (g < w0) { __nanosleep(500); g = gt(); }
    const u64 c0 = clock64(), g0 = gt(); u64 c1 = c0, g1 = g0;
    for (;;) { __nanosleep(1000); const u64 gg = gt(); if (gg >= w1) { c1 = clock64(); g1 = gt(); break; } }
    p.blk[b * 16 + 5] = c1 - c0; p.blk[b * 16 + 6] = g1 - g0;
  } else if (tid >= 32) {
    mma_role<V, NK, TS>(p, smem, s_tmem, full, empty, &fin, &s_stop, &s_nissued, &s_ts0, tend, w0, w1, heat);
  }
  __syncwarp();
  tc_fence_before(); __syncthreads(); tc_fence_after();
  if (tid >= 32) tmem_dealloc(s_tmem, 256);
}

__global__ void fill_kernel(unsigned* q, size_t n, int data) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    q[i] = data ? rand_word(hash32((unsigned)i ^ hash32((unsigned)(i >> 32) + 77u))) : 0u;
}

static void sleep_until_s(double t) { double d = t - cap::Nvml::now(); if (d > 0) std::this_thread::sleep_for(std::chrono::duration<double>(d)); }
static double median(std::vector<double> v) { if (v.empty()) return 0; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

typedef void (*KF)(const Params);
template <int V, int PV, int TS> static KF kern(int n) {   // naive: one kernel for all n; opt: one kernel per n (I = 128-512)
  if constexpr ((V & XK) == 0) return ridge_kernel<V, 0, PV, TS>;
  else switch (n) {
    case 2: return ridge_kernel<V, 2, PV, TS>; case 3: return ridge_kernel<V, 3, PV, TS>;
    case 4: if constexpr (TS == 0) return ridge_kernel<V, 4, PV, TS>; else return nullptr;
    case 8: if constexpr (TS == 0) return ridge_kernel<V, 8, PV, TS>; else return nullptr;
    default: return nullptr;
  }
}
template <int V> static KF kernp(int n, int pv, int ts) {
  if (ts) return pv == 0 ? kern<V, 0, 1>(n) : nullptr;   // ts=1: only the P0 producer
  switch (pv) { case 0: return kern<V, 0, 0>(n); case 1: return kern<V, 1, 0>(n); case 2: return kern<V, 2, 0>(n); case 3: return kern<V, 3, 0>(n);
    case 4: return kern<V, 4, 0>(n); case 5: return kern<V, 5, 0>(n); case 6: return kern<V, 6, 0>(n); default: return nullptr; }
}

int main() {
  cap::Dev D = cap::init_dev(); const int nsm = D.nsm;
  static Params p; memset(&p, 0, sizeof p);
  void* buf; const size_t nbytes = (size_t)ROWS * COLS * 2; CK(cudaMalloc(&buf, nbytes));
  CK(cudaMalloc(&p.t0, 8)); CK(cudaMalloc(&p.blk, nsm * 16 * 8));
  const size_t tsn = (size_t)nsm * CAP * 8; CK(cudaMalloc(&p.ts, tsn * 8));
  int* h_flag; CK(cudaHostAlloc(&h_flag, 64, cudaHostAllocMapped)); int* dh; CK(cudaHostGetDevicePointer(&dh, h_flag, 0)); p.h_flag = dh;
  { cuuint32_t box[2] = {64, 128}, es[2] = {1, 1}; cuuint64_t dim[2] = {COLS, ROWS}, st[1] = {COLS * 2};
    CUresult r = cuTensorMapEncodeTiled(&p.tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, buf, dim, st, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r) { fprintf(stderr, "cuTensorMapEncodeTiled %d\n", (int)r); return 1; }
    cuuint32_t box2[2] = {64, 64};
    r = cuTensorMapEncodeTiled(&p.tm2, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, buf, dim, st, box2, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r) { fprintf(stderr, "cuTensorMapEncodeTiled tm2 %d\n", (int)r); return 1; }
    p.buf = (const uint8_t*)buf; }
  const std::map<std::string, int> armv = {{"naive", 0}, {"K", XK}, {"L", XL}, {"C2", XC2},
                                           {"KL", XK | XL}, {"KC2", XK | XC2}, {"LC2", XL | XC2}, {"opt", XK | XL | XC2}};
  auto pick = [&](int v, int n, int pv, int ts) -> KF {
    switch (v) { case 0: return kernp<0>(n, pv, ts); case XK | XL | XC2: return kernp<XK | XL | XC2>(n, pv, ts); default: return nullptr; }
  };
  { int occ = 0; KF k0 = ridge_kernel<0>; CK(cudaFuncSetAttribute(k0, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k0, NT, SMEM_BYTES)); if (occ != 1) { fprintf(stderr, "occupancy %d\n", occ); return 1; } }
  cap::Nvml nv; nv.start(D.nd, 1000);
  int filled = -1;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty() || line[0] == '#') continue;
    cap::Cfg c(line);
    const std::string Is = c.s("I", "0"), ds = c.s("data", "urand"), arm = c.s("arm", "naive");
    p.I = Is == "inf" ? -1 : atoi(Is.c_str()); p.noload = (int)c.d("noload", 0);
    if (!armv.count(arm)) { fprintf(stderr, "unknown arm %s\n", arm.c_str()); return 1; }
    const int v = armv.at(arm);
    if (v && (p.I <= 0 || ((v & XK) && p.I % 64))) { fprintf(stderr, "arm %s: needs I > 0%s\n", arm.c_str(), (v & XK) ? ", I % 64 = 0" : ""); return 1; }
    if (p.noload && p.I <= 0) { fprintf(stderr, "noload needs I > 0\n"); return 1; }
    const int pv = (int)c.d("pv", 0);
    p.n_heat = (int)c.d("h", 0); p.hdata = c.s("hdata", "zero") == "urand";
    const int ts = (int)c.d("ts", 0); const int ts_shift = (int)c.d("tss", 6); p.ts_shift = ts_shift;
    if (ts_shift < 0 || ts_shift > 10) { fprintf(stderr, "tss 0..10\n"); return 1; }
    if (ts && (p.noload || p.I < 0)) { fprintf(stderr, "ts=1: needs I >= 0 and noload=0\n"); return 1; }
    KF kf = pick(v, p.I / 64, pv, ts);
    if (!kf) { fprintf(stderr, "arm %s pv %d: no kernel for n = %d\n", arm.c_str(), pv, p.I / 64); return 1; }
    static std::map<KF, bool> attr; if (!attr[kf]) { CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES)); attr[kf] = true; }
    p.data = ds == "zero" ? 0 : 1;
    if (ds != "zero" && ds != "urand") { fprintf(stderr, "data must be zero or urand\n"); return 1; }
    p.n_active = (int)c.d("n", nsm);
    if (p.n_active + p.n_heat > nsm) { fprintf(stderr, "n + h > %d\n", nsm); return 1; }
    const double dur = c.d("dur_s", 3.5), wa = c.d("win_a", 0.4), wb = c.d("win_b", 0.95), win = (wb - wa) * dur;
    p.dur_ns = (long long)(dur * 1e9); p.win_a_ns = (long long)(wa * dur * 1e9); p.win_b_ns = (long long)(wb * dur * 1e9);
    if (filled != p.data) { fill_kernel<<<4096, 256>>>((unsigned*)buf, nbytes / 4, p.data); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); filled = p.data; }
    std::this_thread::sleep_for(std::chrono::milliseconds((int)c.d("pre_idle_ms", 300)));
    CK(cudaMemset(p.t0, 0, 8)); CK(cudaMemset(p.blk, 0, nsm * 128)); if (ts) CK(cudaMemset(p.ts, 0, tsn * 8)); CK(cudaDeviceSynchronize()); *(volatile int*)h_flag = 0;
    kf<<<nsm, NT, SMEM_BYTES>>>(p); CK(cudaGetLastError());
    { double tw = cap::Nvml::now(); while (*(volatile int*)h_flag == 0) if (cap::Nvml::now() - tw > 10) { fprintf(stderr, "kernel did not start\n"); return 1; } }
    const double h0 = cap::Nvml::now() + 0.0003;
    double hA = h0 + wa * dur, hB = h0 + wb * dur;
    sleep_until_s(hA); const unsigned long long eA = nv.energy_mj(); hA = cap::Nvml::now();
    sleep_until_s(hB); const unsigned long long eB = nv.energy_mj(); hB = cap::Nvml::now();
    { cudaError_t q;   // watchdog: a launch that runs 15 s past its duration is a hang; report it and stop
      while ((q = cudaStreamQuery(0)) == cudaErrorNotReady) {
        if (cap::Nvml::now() - h0 > dur + 15) { fprintf(stderr, "HANG: %s\n", line.c_str()); printf("{\"hang\":1,\"cfg\":\"%s\"}\n", line.c_str()); fflush(stdout); exit(3); }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
      CK(q); }
    std::vector<u64> hb(nsm * 16); CK(cudaMemcpy(hb.data(), p.blk, hb.size() * 8, cudaMemcpyDeviceToHost));
    double F = 0, B = 0; std::vector<double> m1, m2;
    for (int i = 0; i < p.n_active; i++) { const u64* h = &hb[i * 16]; F += h[0]; B += h[1];
      if (h[3]) m2.push_back((double)h[2] / h[3] * 1e3);
      if (h[6]) m1.push_back((double)h[5] / h[6] * 1e3); }
    std::string tsj;
    if (ts) {
      std::vector<u64> rec(tsn); CK(cudaMemcpy(rec.data(), p.ts, tsn * 8, cudaMemcpyDeviceToHost));
      std::vector<double> ld, ldi, wt, is, inf, tmr, exq, tma; std::vector<double> dtb; long long neg = 0, bad = 0; double infh[S + 1] = {0};
      for (int bl = 0; bl < p.n_active; bl++) {
        const u64* R = &rec[(size_t)bl * CAP * 8]; int last = -1;
        for (int k = 0; k < CAP; k++) {
          const u64* r = R + k * 8;
          if (!r[0]) break;
          last = k;
          if (r[5] != r[0] || !r[4]) { bad++; continue; }           // no consumer stamp for this tile
          if (r[4] < r[3]) neg++;
          ld.push_back((double)(long long)(r[4] - r[2])); ldi.push_back((double)(long long)(r[4] - r[3]));
          wt.push_back((double)(r[2] - r[1])); is.push_back((double)(r[3] - r[2]));
          tmr.push_back((double)(r[7] & 0xffffff)); exq.push_back((double)((r[7] >> 24) & 0xfffff)); tma.push_back((double)(r[7] >> 44));
          const int c = __builtin_popcount((unsigned)r[6]) + 1; inf.push_back(c); infh[c]++;
        }
        if (last >= 1) dtb.push_back((double)(rec[(size_t)bl * CAP * 8 + last * 8 + 1] - R[1]) / ((double)(1 << ts_shift) * last));
      }
      auto mean = [](const std::vector<double>& v) { double a = 0; for (double x : v) a += x; return v.empty() ? 0 : a / v.size(); };
      auto q = [](std::vector<double> v, double f) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[(size_t)(f * (v.size() - 1))]; };
      const double dt = mean(dtb);
      char b[2048];
      snprintf(b, sizeof b, ",\"ts\":1,\"tss\":%d,\"ts_n\":%zu,\"ts_bad\":%lld,\"ts_neg\":%lld,\"ts_dt\":%.1f,"
        "\"ts_ld\":[%.0f,%.0f,%.0f,%.0f],\"ts_ldi\":[%.0f,%.0f,%.0f,%.0f],\"ts_wt\":[%.0f,%.0f,%.0f,%.0f],\"ts_is\":[%.0f,%.0f,%.0f,%.0f],"
        "\"ts_inf\":[%.3f,%.0f],\"ts_tm\":[%.0f,%.1f],\"ts_ex\":[%.0f,%.1f],\"ts_tma\":[%.0f,%.1f],\"ts_lit\":%.3f,\"ts_liti\":%.3f,\"ts_wfrac\":%.3f,\"ts_ifrac\":%.3f,\"ts_infh\":[",
        ts_shift, ld.size(), bad, neg, dt, q(ld, .1), q(ld, .5), q(ld, .9), mean(ld), q(ldi, .1), q(ldi, .5), q(ldi, .9), mean(ldi),
        q(wt, .1), q(wt, .5), q(wt, .9), mean(wt), q(is, .1), q(is, .5), q(is, .9), mean(is), mean(inf), q(inf, .5), q(tmr, .5), mean(tmr), q(exq, .5), mean(exq), q(tma, .5), mean(tma),
        dt > 0 ? mean(ld) / dt : 0, dt > 0 ? mean(ldi) / dt : 0, dt > 0 ? mean(wt) / dt : 0, dt > 0 ? mean(is) / dt : 0);
      tsj = b;
      for (int i = 0; i <= S; i++) { snprintf(b, sizeof b, "%s%.0f", i ? "," : "", infh[i]); tsj += b; }
      tsj += "]";
      static int rowno = 0; rowno++;
      if (const char* od = getenv("LM_OUT")) {                          // raw records of blocks 0 and n/2
        const char* tg = getenv("LM_TAG"); char fn[512];
        snprintf(fn, sizeof fn, "%s/ts_%s_row%03d.bin", od, tg ? tg : "x", rowno);
        if (FILE* f = fopen(fn, "wb")) { int bs[2] = {0, p.n_active / 2};
          for (int i = 0; i < 2; i++) fwrite(&rec[(size_t)bs[i] * CAP * 8], 8, CAP * 8, f); fclose(f); }
      }
    }
    const double A_F = F / win / 1e12, A_B = B / win / 1e12;
    const cap::Nvml::Sum sm = nv.summary(hA, hB); const double P = (eB - eA) / 1000.0 / (hB - hA);
    const bool vz = ds == "zero" && cap::valid_zero(sm) && P < 950.0;
    printf("{\"name\":\"%s\",\"round\":%d,\"I\":\"%s\",\"prec\":\"bf16\",\"data\":\"%s\",\"mode\":\"cont\",\"n\":%d,\"A_main\":%.4f,"
           "\"TFLOPS\":%.2f,\"TBs\":%.4f,\"P_W\":%.2f,\"w_max_nvml\":%.1f,\"mhz_true\":%.1f,\"mhz_true_mmawarp\":%.1f,\"mhz_nvml\":%.0f,"
           "\"temp\":%.1f,\"share4\":%.3f,\"reasons\":\"0x%llx\",\"nsamp\":%d,\"valid_zero\":%d,\"stages\":%d,\"noload\":%d,\"xarm\":\"%s\",\"bus\":\"%s\",\"pv\":%d,\"h\":%d,\"hdata\":\"%s\"%s}\n",
           c.s("name", "").c_str(), (int)c.d("round", 0), Is.c_str(), ds.c_str(), p.n_active, p.I == 0 ? A_B : A_F, A_F, A_B, P, sm.w_max,
           median(m1), median(m2), sm.mhz_avg, sm.temp, sm.share4, sm.rsn_or, sm.n, (int)vz, S, p.noload, arm.c_str(), D.bus, pv, p.n_heat, p.hdata ? "urand" : "zero", tsj.empty() ? ",\"ts\":0" : tsj.c_str());
    fflush(stdout);
  }
  nv.stop();
  return 0;
}
