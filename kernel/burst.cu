// burst.cu: pattern player for the B200 power-limit study. SYNTHETIC, kernel-level.
// One persistent launch per trial plays a schedule of contiguous phases (HEAVY or GAP) read with globaltimer.
// Base: an earlier microbenchmark lean burst path (bf16 tile-free tcgen05 loop, one CTA per SM, 200 KB smem, warp 0 issues
// batches of 64 MMAs M128 N256 K16 with two commits in flight). The MMA warp compares globaltimer with the next phase
// edge once per batch (register compare only; no modulo, no global RMW in the issue loop).
// Warp 1 = ruler on every SM: dependent FFMA chain when "on", else __nanosleep; it logs (globaltimer, clock64, fma count)
// to a per-SM ring every >= ring_us. clock64/globaltimer gives the true SM clock; d(fma)/dt gives the victim speed.
// hr=all (default): in HEAVY phases the ruler runs FFMA on every SM; hr=tracer: only on the 8 tracer SMs (ruler on/off check).
// Gap modes (what the ruler does in GAP phases):
//   dense  = FFMA on every SM;  sparse = FFMA on one SM per clock domain (tracers), others sleep;  quiet = all sleep.
// Config lines on stdin, key=val:
//   name= round= data=urand|zero n=148 gap=dense|sparse|quiet reset_s=2 ring_us=50 bin_us=100
//   pat=<tokens>  tokens comma-separated: H<ms> (heavy), G<ms> (gap), <k>xH<ms>:G<ms> (k periods)
//   L3 light phases (warps 2-7 of every CTA = workers; the ruler follows the gap mode in them):
//     C<ms> HBM copy (16 x 512 B per warp step, ld.cg/st.cs over 2 x 8 GB; DRAM-bound, checked with ncu), F<ms> FFMA (4 independent chains per lane),
//     V<ms> GEMV on an 8 GB bf16 W (HBM-resident, memory-bound), W<ms> GEMV on a 32 MB W (L2-resident): one 8 KB row per warp step, x in smem, fp32 FMA; units = bytes of W read.
//     Y<ms>, Z<ms>: the same GEMV (8 GB, 32 MB) fed by a TMA ring (2 producer threads, 8 x 16 KB slots, 4 consumer warps, x in registers); units = bytes of W read.
//     M<ms> medium MMA: the heavy loop on mk= SMs only (spread over the 8 clock domains), others idle.
//   The P1-P3 data came from an earlier build of this file with NT = 128 and no worker warps (same MMA and ruler loops).
// Output: one JSON row per trial on stdout; binned traces (float32, [9 series][2 quantities][nbins]: 8 domains + all SMs,
//   clock MHz and FFMA per us) to <outdir>/<tag>_<idx>.f32 (outdir/tag from env LM_OUT, LM_TAG).
#include <iostream>
#include <cstring>
#include <fstream>
#include "ptx.cuh"
#include "common.cuh"
using namespace cap;

constexpr int NT = 256, BBYTES = 32768, ABYTES = 16384, SMEM_BYTES = 200 * 1024;
constexpr int MAXPH = 4096, PHS = 5;          // per (SM, phase): batches, batches in first 2 ms, first batch gt, last batch gt, light work units
constexpr int REC = 3;                        // ring record: gt, clock64, fma count
enum { K_GAP = 0, K_HEAVY = 1, K_COPY = 2, K_FFMA = 3, K_MED = 4, K_SMEM = 5, K_TMEM = 6, K_L2 = 7, K_CHASE = 8, K_GEMV_L = 9, K_GEMV_S = 10, K_GEMV_TL = 11, K_GEMV_TS = 12, K_GEMV_LR = 13 };
constexpr size_t L2BYTES = 32ull << 20;   // L2-hit read set (first 32 MB of the copy source)
constexpr int GV_ROW = 8192;               // GEMV: one row of W = 4096 bf16 = 8 KB; x (4096 bf16) sits in shared memory at GV_XOFF (48-56 KB, above the MMA tiles)
constexpr uint32_t GV_XOFF = 49152;
// TMA-fed GEMV (Y, Z): the 2 producer threads (lane 0 of warps 2, 3) fill a ring of GV_S slots of GV_TILE bytes (2 rows of W) at
// GV_ROFF (64-192 KB, the S region and above) with cp.async.bulk; 4 consumer warps (4-7) take the rows from the ring (as in kernel/ridge).
constexpr int GV_S = 8, GV_TILE = 2 * GV_ROW, GV_NP = 2, GV_NC = 4;
constexpr uint32_t GV_ROFF = 65536;
static_assert(GV_ROFF + GV_S * GV_TILE + 1023 <= 200 * 1024, "GEMV ring must fit in the dynamic smem");
static_assert(GV_XOFF + GV_ROW <= GV_ROFF, "x must not overlap the ring");
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {   // 1D TMA: global -> shared, completes tx bytes on bar
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
constexpr u64 CH_LINES = 1ull << 24;       // pointer chase: 2^24 lines of 128 B = 2 GB, full-period LCG chain
constexpr size_t CBYTES = 8ull << 30;   // copy buffer bytes (each of src, dst); 8 GB so the copy is DRAM-bound (with 512 MB buffers ncu showed part of the traffic served from L2)
enum { G_DENSE = 0, G_SPARSE = 1, G_QUIET = 2 };

struct Params {
  int data, n, nph, gapmode, hruler, noprobe, tcols; float sd; long long total_ns, ring_ns; unsigned rcap;
  const long long* ph_end; const int* ph_kind; const unsigned char* tracer; const unsigned char* med; const uint4* csrc; uint4* cdst; const uint32_t* chase;   // ph_end: end of phase i relative to t0 (ns)
  u64* t0; volatile u64* h_t0; volatile int* h_flag;
  u64* phs; u64* ring; unsigned* rcount; int* smout; float* sink;
};
DEVI u64 gt_w() { return __shfl_sync(0xffffffffu, gt(), 0); }

__global__ void __launch_bounds__(NT, 1) burst_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* Bs = smem; uint8_t* As = smem + BBYTES;
  __shared__ uint64_t bar[2], fin, gfull[GV_S], gempty[GV_S]; __shared__ uint32_t s_tmem; __shared__ unsigned s_sm; __shared__ volatile u64 s_gend[GV_NP]; __shared__ volatile int s_gendph[GV_NP], s_gack[GV_NC];
  const int b = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  if (tid == 0) { s_sm = smid(); p.smout[b] = (int)s_sm; }
  const unsigned seed = hash32(b * 1000003u + 12345u);
  for (int i = tid; i < BBYTES; i += NT) { unsigned short v = bf16_bits(i >> 1, p.data, p.sd, seed); Bs[i] = (i & 1) ? (v >> 8) : (v & 0xff); }
  for (int i = tid; i < ABYTES; i += NT) { unsigned short v = bf16_bits(i >> 1, p.data, p.sd, seed ^ 0x5bd1e995u); As[i] = (i & 1) ? (v >> 8) : (v & 0xff); }
  for (int i = tid; i < GV_ROW / 2; i += NT) *(unsigned short*)(smem + GV_XOFF + 2 * i) = bf16_bits(i, D_URAND, 0.f, 0x2c1b3c6du);   // GEMV x vector (random nonzero bf16)
  fence_proxy_async_smem();
  if (tid == 0) {
    mbar_init(&bar[0], 1); mbar_init(&bar[1], 1); mbar_init(&fin, 1);
    for (int i = 0; i < GV_S; i++) { mbar_init(&gfull[i], 1); mbar_init(&gempty[i], 1); }
    for (int i = 0; i < GV_NP; i++) { s_gend[i] = 0; s_gendph[i] = -1; }
    for (int i = 0; i < GV_NC; i++) s_gack[i] = -1;
    fence_mbar_init();
    u64 tv = gt() + 400000ull; u64 old = atomicCAS(p.t0, 0ull, tv);
    if (old == 0ull) { *p.h_t0 = tv; __threadfence_system(); *p.h_flag = 1; __threadfence_system(); }
  }
  if (w == 0) { tmem_alloc(&s_tmem, p.tcols); tmem_relinquish(); }
  tc_fence_before(); __syncthreads(); tc_fence_after();
  const u64 t0 = *(volatile u64*)p.t0, tend = t0 + (u64)p.total_ns;
  while (gt() < t0) {}
  const bool is_med = p.med[s_sm] != 0;
  if (w == 0) {
    constexpr uint32_t idesc = make_idesc_bf16(128, 256);
    const uint32_t tm = s_tmem;
    const uint64_t ad = make_sdesc_k_sw128(smem_u32(As)), bd = make_sdesc_k_sw128(smem_u32(Bs));
    uint32_t ph2[2] = {0, 0}, acc = 0; int q = 0; bool pend[2] = {false, false};
    auto batch = [&]() {
#pragma unroll 1
      for (int j = 0; j < 16; j++)
#pragma unroll
        for (int k = 0; k < 4; k++) { umma_bf16_ss_w(tm, ad + 2 * k, bd + 2 * k, idesc, acc); acc = 1; }
      umma_commit_w(&bar[q]); pend[q] = true;
      if (pend[q ^ 1]) { mbar_wait(&bar[q ^ 1], ph2[q ^ 1]); ph2[q ^ 1] ^= 1; pend[q ^ 1] = false; }
      q ^= 1;
    };
    auto drain = [&]() { for (int k = 0; k < 2; k++) if (pend[k]) { mbar_wait(&bar[k], ph2[k]); ph2[k] ^= 1; pend[k] = false; } };
    int ph = 0; u64 pstart = t0, edge = t0 + (u64)p.ph_end[0]; int kind = p.ph_kind[0];
    u64 nb = 0, nb2 = 0, tf = 0, tl = 0; const u64 w2 = 2000000ull;
    auto mm = [&](int k) { return k == K_HEAVY || (k == K_MED && is_med); };
    auto flush = [&]() { if (lane == 0 && mm(kind)) { u64* s = p.phs + ((u64)b * MAXPH + ph) * PHS; s[0] = nb; s[1] = nb2; s[2] = tf; s[3] = tl; } nb = nb2 = tf = tl = 0; };
    for (;;) {
      const u64 now = gt_w();
      if (now >= edge) {
        drain(); flush();
        if (++ph >= p.nph) break;
        pstart = edge; edge = t0 + (u64)p.ph_end[ph]; kind = p.ph_kind[ph];
        continue;
      }
      if (mm(kind)) { batch(); if (!tf) tf = now; tl = now; nb++; if (now - pstart < w2) nb2++; }
      else { drain(); __nanosleep(2000); }
    }
    drain();
    umma_commit_w(&fin); mbar_wait(&fin, 0);
  } else if (w == 1) {   // ruler
    float x = 1.0f + lane * 1e-3f; const float a = 0.999999f, bb = 1e-6f;
    const bool tr = p.tracer[s_sm] != 0 && !p.noprobe;   // noprobe: no FFMA anywhere (clock still read from clock64 in the ring)
    u64* ring = p.ring + (u64)b * p.rcap * REC; unsigned nr = 0;
    u64 n = 0, nextw = t0; int ph = 0; u64 edge = t0 + (u64)p.ph_end[0]; int kind = p.ph_kind[0];
    for (;;) {
      const u64 now = gt();
      if (now >= tend) break;
      while (now >= edge && ph + 1 < p.nph) { ph++; edge = t0 + (u64)p.ph_end[ph]; kind = p.ph_kind[ph]; }
      const bool on = (kind == K_HEAVY && (p.hruler || tr)) || (kind == K_MED && p.med[s_sm]) || p.gapmode == G_DENSE || (p.gapmode == G_SPARSE && tr);
      if (on) {
#pragma unroll 1
        for (int s = 0; s < 4; s++) {
#pragma unroll
          for (int k = 0; k < 256; k++) asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x) : "f"(a), "f"(bb));
        }
        n += 4 * 256;
      } else __nanosleep(2000);
      const u64 c = clock64(); const u64 g = gt();
      if (g >= nextw && nr < p.rcap) {
        if (lane == 0) { u64* r = ring + (u64)nr * REC; r[0] = g; r[1] = c; r[2] = n; }
        nr++; nextw = g + (u64)p.ring_ns;
      }
    }
    if (x == 12345.f) p.sink[b] = x;
    if (lane == 0) p.rcount[b] = nr;
  }
  else {   // workers (warps 2-7): light work in C and F phases, sleep otherwise
    const int wt = tid - 64, nw = NT - 64; const size_t gid = (size_t)b * nw + wt, gstride = (size_t)p.n * nw, nv = CBYTES / 16;
    const int gw = b * (nw / 32) + (w - 2), gnw = p.n * (nw / 32); u64 it = 0; float gy = 0.f; (void)gid; (void)gstride; (void)nv; float f0 = 1.f + tid * 1e-3f, f1 = f0 + .1f, f2 = f0 + .2f, f3 = f0 + .3f; const float a = 0.999999f, bb = 1e-6f;
    int ph = 0; u64 edge = t0 + (u64)p.ph_end[0]; int kind = p.ph_kind[0]; u64 cnt = 0; uint32_t chi = 0;
    u64 gtile = (w < 2 + GV_NP) ? (u64)(w - 2) : (u64)(w - 2 - GV_NP);   // TMA GEMV: next tile of this producer (t = p mod 2) or consumer (t = c mod 4)
    for (;;) {
      const u64 now = gt_w();   // warp-uniform, so all lanes of a warp agree on the phase (the GEMV kinds use full-warp shuffles)
      if (now >= tend) break;
      if (now >= edge) {
        if (cnt && lane == 0) atomicAdd((unsigned long long*)(p.phs + ((u64)b * MAXPH + ph) * PHS + 4), (unsigned long long)cnt);
        cnt = 0;
        while (now >= edge && ph + 1 < p.nph) { ph++; edge = t0 + (u64)p.ph_end[ph]; kind = p.ph_kind[ph]; }
        if (now >= edge) break;
      }
      if (kind == K_COPY) {   // 16 x 512 B per warp per step, ld.cg / st.cs, 8 GB buffers; cnt = bytes read + written (= DRAM bytes by ncu)
        const u64 blk = ((u64)gw + it * (u64)gnw) * 16; uint4 v[16]; const uint8_t* src = (const uint8_t*)p.csrc; uint8_t* dst = (uint8_t*)p.cdst;
#pragma unroll
        for (int j = 0; j < 16; j++) { const u64 off = (((blk + j) * 512) & (CBYTES - 1)) + lane * 16;
          asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[j].x), "=r"(v[j].y), "=r"(v[j].z), "=r"(v[j].w) : "l"(src + off)); }
#pragma unroll
        for (int j = 0; j < 16; j++) { const u64 off = (((blk + j) * 512) & (CBYTES - 1)) + lane * 16;
          asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(dst + off), "r"(v[j].x), "r"(v[j].y), "r"(v[j].z), "r"(v[j].w) : "memory"); }
        it++; cnt += 16ull * 512 * 2;
      } else if (kind == K_SMEM) {   // ld.shared.v4, 8 in flight per lane over 64 KB above the MMA tiles; cnt = bytes read
        const uint32_t base = smem_u32(smem) + 65536u; uint32_t acc = 0;   // 8 rounds x 8 loads per step: amortizes the per-step timer read
#pragma unroll 1
        for (int r = 0; r < 8; r++) {
#pragma unroll
          for (int j = 0; j < 8; j++) { const uint32_t off = (uint32_t)(((it * 64 + r * 8 + j) * (u64)(nw * 16) + (u64)wt * 16) & 65535u); uint32_t x0, x1, x2, x3;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(base + off)); acc ^= x0 ^ x1 ^ x2 ^ x3; }
        }
        if (acc == 0x9e3779b9u) p.sink[b] = (float)acc;
        it++; cnt += 64ull * 16 * 32;
      } else if (kind == K_TMEM) {   // tcgen05.ld 32x32b.x32 x2 from columns 256..511 of this warp's lane quadrant; cnt = bytes
        const uint32_t ta = s_tmem + ((uint32_t)((w & 3) * 32) << 16) + 256u; uint32_t acc = 0;   // 4 rounds x 2 loads per step
#pragma unroll 1
        for (int r = 0; r < 4; r++) {
          uint32_t r0[32], r1[32]; const uint32_t c0 = (uint32_t)(r * 2) * 32;
          tmem_ld32(ta + c0, r0); tmem_ld32(ta + c0 + 32, r1); tmem_ld_wait();
#pragma unroll
          for (int j = 0; j < 32; j++) acc ^= r0[j] ^ r1[j];
        }
        if (acc == 0x9e3779b9u) p.sink[b] = (float)acc;
        it++; cnt += 8ull * 4096;
      } else if (kind == K_L2) {   // ld.global.cg over a 32 MB set (L2 hits), 16 x 512 B per warp step; cnt = bytes read
        const u64 blk = ((u64)gw + it * (u64)gnw) * 16; const uint8_t* src = (const uint8_t*)p.csrc; uint32_t acc = 0;
#pragma unroll
        for (int j = 0; j < 16; j++) { const u64 off = (((blk + j) * 512) & (L2BYTES - 1)) + lane * 16; uint32_t x0, x1, x2, x3;
          asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "l"(src + off)); acc ^= x0 ^ x1 ^ x2 ^ x3; }
        if (acc == 0x9e3779b9u) p.sink[b] = (float)acc;
        it++; cnt += 16ull * 512;
      } else if (kind == K_GEMV_L || kind == K_GEMV_S || kind == K_GEMV_LR) {   // y[row] = W[row,:] . x, one 8 KB row of bf16 W per warp step (16 x 512 B ld.global.cg.v4), x from smem, fp32 FMA, shuffle reduce; cnt = bytes of W read
        const u64 rmask = (kind == K_GEMV_L ? CBYTES : L2BYTES) / GV_ROW - 1;   // W = the copy source (8 GB) or its first 32 MB (L2-resident)
        // V, W: one global row order over all warps. U (K_GEMV_LR): the V loop, but CTA b owns rows b nr .. b nr + nr - 1 (nr = rows / n) and its
        // 6 light warps walk them in turn, so no CTA reads the rows of another (no L2 hits from convoys of CTAs, as in Y).
        const u64 nr = (CBYTES / GV_ROW) / (u64)p.n, row = kind == K_GEMV_LR ? (u64)b * nr + ((u64)(w - 2) + it * (u64)(nw / 32)) % nr : (((u64)gw + it * (u64)gnw) & rmask);
        const uint8_t* wrow = (const uint8_t*)p.csrc + row * GV_ROW + lane * 16; const uint32_t xb = smem_u32(smem) + GV_XOFF + lane * 16;
        uint4 v[16];
#pragma unroll
        for (int j = 0; j < 16; j++) asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[j].x), "=r"(v[j].y), "=r"(v[j].z), "=r"(v[j].w) : "l"(wrow + j * 512));
        float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
#pragma unroll
        for (int j = 0; j < 16; j++) { uint32_t x0, x1, x2, x3;
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(xb + j * 512));
          g0 = fmaf(__uint_as_float(v[j].x << 16), __uint_as_float(x0 << 16), g0); g0 = fmaf(__uint_as_float(v[j].x & 0xffff0000u), __uint_as_float(x0 & 0xffff0000u), g0);
          g1 = fmaf(__uint_as_float(v[j].y << 16), __uint_as_float(x1 << 16), g1); g1 = fmaf(__uint_as_float(v[j].y & 0xffff0000u), __uint_as_float(x1 & 0xffff0000u), g1);
          g2 = fmaf(__uint_as_float(v[j].z << 16), __uint_as_float(x2 << 16), g2); g2 = fmaf(__uint_as_float(v[j].z & 0xffff0000u), __uint_as_float(x2 & 0xffff0000u), g2);
          g3 = fmaf(__uint_as_float(v[j].w << 16), __uint_as_float(x3 << 16), g3); g3 = fmaf(__uint_as_float(v[j].w & 0xffff0000u), __uint_as_float(x3 & 0xffff0000u), g3); }
        float y = (g0 + g1) + (g2 + g3);
#pragma unroll
        for (int o = 16; o; o >>= 1) y += __shfl_xor_sync(0xffffffffu, y, o);
        gy += y;   // y of every row of this warp is summed into gy (a sink; checked after the loop)
        it++; cnt += GV_ROW;
      } else if (kind == K_GEMV_TL || kind == K_GEMV_TS) {   // TMA-fed GEMV, a whole phase per call. Each CTA owns 1/n of W (as in kernel/ridge) and walks it
        // in order: tile t of CTA b = tile b nt + (t mod nt), nt = tiles of W / n. No CTA reads the tiles of another, so the reads cannot hit
        // in L2 from other CTAs (with one global order the CTAs drift into convoys after a few 100 ms and part of the reads hit in L2).
        const u64 nt = (kind == K_GEMV_TL ? CBYTES : L2BYTES) / GV_TILE / (u64)p.n, tb = (u64)b * nt; const uint32_t ring = smem_u32(smem) + GV_ROFF;
        if (w < 2 + GV_NP) {   // producer warp: lane 0 issues tiles t = pi, pi + 2, ... until the phase edge, then publishes its next t
          const int pi = w - 2;
          if (lane == 0) {
            for (;;) {
              const int sl = (int)(gtile % GV_S);
              mbar_wait(&gempty[sl], (uint32_t)(((gtile / GV_S) & 1) ^ 1));
              if (gt() >= edge) break;
              mbar_arrive_expect_tx(&gfull[sl], GV_TILE);
              bulk_g2s(ring + sl * GV_TILE, (const uint8_t*)p.csrc + (tb + gtile % nt) * GV_TILE, GV_TILE, &gfull[sl]);
              gtile += GV_NP;
            }
            s_gend[pi] = gtile; __threadfence_block(); s_gendph[pi] = ph;
            for (int c = pi; c < GV_NC; c += GV_NP) while (s_gack[c] != ph) {}   // its consumers have left this phase: the record is not overwritten before they read it
          }
          __syncwarp();
          gtile = __shfl_sync(0xffffffffu, gtile, 0);
        } else {   // consumer warp c: tiles t = c, c + 4, ... (producer c & 1); x in registers; leaves when its next t was not issued in this phase
          const int pi = (w - 2 - GV_NP) & 1; uint4 xr[16]; const uint32_t xb = smem_u32(smem) + GV_XOFF + lane * 16;
#pragma unroll
          for (int j = 0; j < 16; j++) asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xr[j].x), "=r"(xr[j].y), "=r"(xr[j].z), "=r"(xr[j].w) : "r"(xb + j * 512));
          for (;;) {
            const int sl = (int)(gtile % GV_S); const uint32_t par = (uint32_t)((gtile / GV_S) & 1); bool done = false;
            for (;;) {
              if (__shfl_sync(0xffffffffu, (int)mbar_try_wait(smem_u32(&gfull[sl]), par), 0)) break;
              if (s_gendph[pi] == ph && gtile >= s_gend[pi]) { done = true; break; }
            }
            if (__shfl_sync(0xffffffffu, (int)done, 0)) { if (lane == 0) { __threadfence_block(); s_gack[w - 2 - GV_NP] = ph; } __syncwarp(); break; }
#pragma unroll 1
            for (int r = 0; r < 2; r++) {
              const uint32_t rb = ring + sl * GV_TILE + r * GV_ROW + lane * 16;
              float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
#pragma unroll
              for (int j = 0; j < 16; j++) { uint4 v;
                asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(rb + j * 512));
                g0 = fmaf(__uint_as_float(v.x << 16), __uint_as_float(xr[j].x << 16), g0); g0 = fmaf(__uint_as_float(v.x & 0xffff0000u), __uint_as_float(xr[j].x & 0xffff0000u), g0);
                g1 = fmaf(__uint_as_float(v.y << 16), __uint_as_float(xr[j].y << 16), g1); g1 = fmaf(__uint_as_float(v.y & 0xffff0000u), __uint_as_float(xr[j].y & 0xffff0000u), g1);
                g2 = fmaf(__uint_as_float(v.z << 16), __uint_as_float(xr[j].z << 16), g2); g2 = fmaf(__uint_as_float(v.z & 0xffff0000u), __uint_as_float(xr[j].z & 0xffff0000u), g2);
                g3 = fmaf(__uint_as_float(v.w << 16), __uint_as_float(xr[j].w << 16), g3); g3 = fmaf(__uint_as_float(v.w & 0xffff0000u), __uint_as_float(xr[j].w & 0xffff0000u), g3); }
              float y = (g0 + g1) + (g2 + g3);
#pragma unroll
              for (int o = 16; o; o >>= 1) y += __shfl_xor_sync(0xffffffffu, y, o);
              gy += y;
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(&gempty[sl]);
            gtile += GV_NC; cnt += GV_TILE;
          }
        }
      } else if (kind == K_CHASE) {   // one dependent HBM chain per warp (lane 0), 8 hops per step over 2 GB; cnt = hops
        if (it == 0) chi = (uint32_t)(hash32((unsigned)gw * 2654435761u + 99u) & (CH_LINES - 1));
        if (lane == 0) {
#pragma unroll
          for (int j = 0; j < 8; j++) asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(chi) : "l"(p.chase + (u64)chi * 32));
        }
        chi = __shfl_sync(0xffffffffu, chi, 0);   // keeps the warp converged on lane 0 (without it the step count ran ~28x ahead of the chain)
        it++; cnt += 8;
      } else if (kind == K_FFMA) {   // 4 chains x 256 FFMA per lane; cnt = FLOP of this warp
#pragma unroll 1
        for (int s = 0; s < 4; s++) {
#pragma unroll
          for (int k = 0; k < 64; k++) { asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f0) : "f"(a), "f"(bb)); asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f1) : "f"(a), "f"(bb));
            asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f2) : "f"(a), "f"(bb)); asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f3) : "f"(a), "f"(bb)); }
        }
        cnt += 4ull * 256 * 2 * 32;
      } else __nanosleep(2000);
    }
    if (cnt && lane == 0) atomicAdd((unsigned long long*)(p.phs + ((u64)b * MAXPH + ph) * PHS + 4), (unsigned long long)cnt);
    if (f0 + f1 + f2 + f3 == 12345.f) p.sink[b] = f0;
    if (lane == 0 && gy == 12345.f) p.sink[b] = gy;
  }
  __syncwarp();
  tc_fence_before(); __syncthreads(); tc_fence_after();
  if (w == 0) tmem_dealloc(s_tmem, p.tcols);
}

// pointer-chase chain: line i (128 B) holds the next line index of a full-period LCG mod 2^24 (one cycle over all lines)
__global__ void fill_chase(uint32_t* c) {
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < CH_LINES; i += (u64)gridDim.x * blockDim.x)
    c[i * 32] = (uint32_t)((1664525ull * i + 1013904223ull) & (CH_LINES - 1));
}

// ---------------- host
static double now_s() { return Nvml::now(); }
static double med(std::vector<double> v) { if (v.empty()) return -1; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
template <class T> static std::string jarr(const std::vector<T>& v, const char* f) { std::string s = "["; char b[64]; for (size_t i = 0; i < v.size(); i++) { snprintf(b, sizeof b, f, v[i]); s += (i ? "," : ""); s += b; } return s + "]"; }

// pattern: "G50,H100,G1000" or "G50,500xH1:G9,G100"; ms values may be fractional
static bool parse_pat(const std::string& s, std::vector<long long>& ends, std::vector<int>& kinds, bool merge = true) {
  ends.clear(); kinds.clear(); long long t = 0;
  auto add = [&](char k, double ms) { if (ms <= 0) return; t += (long long)(ms * 1e6 + 0.5); ends.push_back(t); kinds.push_back(k == 'H' ? K_HEAVY : k == 'C' ? K_COPY : k == 'F' ? K_FFMA : k == 'M' ? K_MED : k == 'S' ? K_SMEM : k == 'T' ? K_TMEM : k == 'L' ? K_L2 : k == 'P' ? K_CHASE : k == 'V' ? K_GEMV_L : k == 'W' ? K_GEMV_S : k == 'Y' ? K_GEMV_TL : k == 'Z' ? K_GEMV_TS : k == 'U' ? K_GEMV_LR : K_GAP); };
  std::stringstream ss(s); std::string tok;
  while (std::getline(ss, tok, ',')) {
    auto x = tok.find('x');
    if (x != std::string::npos) {
      const int k = atoi(tok.substr(0, x).c_str()); const std::string body = tok.substr(x + 1); auto c = body.find(':');
      if (c == std::string::npos) return false;
      const std::string A = body.substr(0, c), B = body.substr(c + 1);
      for (int i = 0; i < k; i++) { add(A[0], atof(A.c_str() + 1)); add(B[0], atof(B.c_str() + 1)); }
    } else if (!tok.empty() && strchr("HGCFMSTLPVWYZU", tok[0])) add(tok[0], atof(tok.c_str() + 1));
    else return false;
  }
  if (!merge) return !ends.empty() && (int)ends.size() <= MAXPH;
  // merge adjacent phases of the same kind (nomerge=1 keeps them, so MMA counts are recorded per window)
  std::vector<long long> e2; std::vector<int> k2;
  for (size_t i = 0; i < ends.size(); i++) { if (!k2.empty() && k2.back() == kinds[i]) e2.back() = ends[i]; else { e2.push_back(ends[i]); k2.push_back(kinds[i]); } }
  ends = e2; kinds = k2; return !ends.empty() && (int)ends.size() <= MAXPH;
}

int main() {
  Dev D = init_dev();
  CK(cudaFuncSetAttribute(burst_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
  const int nsm = D.nsm;
  const char* outdir = getenv("LM_OUT"); const char* tag = getenv("LM_TAG");
  const std::string od = outdir ? outdir : ".", tg = tag ? tag : "burst";
  const unsigned RCAP_MAX = 240000;   // 12 s at 50 us
  Params P0; memset(&P0, 0, sizeof P0);
  u64* d_t0; CK(cudaMalloc(&d_t0, 8)); P0.t0 = d_t0;
  long long* d_end; CK(cudaMalloc(&d_end, MAXPH * 8)); int* d_kind; CK(cudaMalloc(&d_kind, MAXPH * 4));
  unsigned char* d_tr; CK(cudaMalloc(&d_tr, 256)); unsigned char* d_med; CK(cudaMalloc(&d_med, 256));
  uint4 *d_cs, *d_cd; CK(cudaMalloc(&d_cs, CBYTES)); CK(cudaMalloc(&d_cd, CBYTES)); fill_bytes<<<1184, 256>>>((unsigned char*)d_cs, CBYTES, 0, D_URAND, 0.02f, 777u); CK(cudaDeviceSynchronize()); CK(cudaMemset(d_cd, 0, CBYTES));
  u64* d_phs; CK(cudaMalloc(&d_phs, (size_t)nsm * MAXPH * PHS * 8));
  u64* d_ring; CK(cudaMalloc(&d_ring, (size_t)nsm * RCAP_MAX * REC * 8));
  unsigned* d_rc; CK(cudaMalloc(&d_rc, nsm * 4)); int* d_sm; CK(cudaMalloc(&d_sm, nsm * 4));
  float* d_sink; CK(cudaMalloc(&d_sink, nsm * 4));
  P0.ph_end = d_end; P0.ph_kind = d_kind; P0.tracer = d_tr; P0.med = d_med; P0.csrc = d_cs; P0.cdst = d_cd; { uint32_t* d_ch; CK(cudaMalloc(&d_ch, CH_LINES * 128)); fill_chase<<<1184, 256>>>(d_ch); CK(cudaDeviceSynchronize()); P0.chase = d_ch; } P0.phs = d_phs; P0.ring = d_ring; P0.rcount = d_rc; P0.smout = d_sm; P0.sink = d_sink;
  volatile u64* h; CK(cudaHostAlloc((void**)&h, 256, cudaHostAllocMapped));
  u64* hd; CK(cudaHostGetDevicePointer((void**)&hd, (void*)h, 0));
  P0.h_t0 = hd; P0.h_flag = (volatile int*)(hd + 1); volatile int* h_flag = (volatile int*)(h + 1);
  { cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaMemcpy(d_cd, d_cs, CBYTES, cudaMemcpyDeviceToDevice));
    CK(cudaEventRecord(e0)); for (int i = 0; i < 10; i++) CK(cudaMemcpyAsync(d_cd, d_cs, CBYTES, cudaMemcpyDeviceToDevice)); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); fprintf(stderr, "# cudaMemcpy D2D 8 GB: %.3g B/s (read + write)\n", 10.0 * 2 * CBYTES / (ms * 1e-3)); }
  const double off = gt_offset(0);
  Nvml nv; nv.start(D.nd);
  std::map<int, Part> parts;
  fprintf(stderr, "# gt offset %.6f\n", off);
  std::string line; int idx = 0;
  while (std::getline(std::cin, line)) {
    if (line.empty() || line[0] == '#') continue;
    Cfg c(line);
    const std::string name = c.s("name", ""), dstr = c.s("data", "urand"), gstr = c.s("gap", "sparse"), pat = c.s("pat", "G50,H100,G1000");
    const int nreq = (int)c.d("n", nsm);
    std::vector<long long> ends; std::vector<int> kinds;
    if (!parse_pat(pat, ends, kinds, c.d("nomerge", 0) == 0)) { fprintf(stderr, "bad pat %s\n", pat.c_str()); return 1; }
    if (!parts.count(nreq)) parts[nreq] = make_part(D, nreq);
    Part& pp = parts[nreq]; const int nA = pp.nA;
    // tracers: the lowest SM id of partition A in each clock domain
    std::vector<unsigned char> tr(256, 0); std::vector<int> trsm;
    for (int d = 0; d < 8; d++) for (int s : pp.smA) if (D.dom_of[s] == d) { tr[s] = 1; trsm.push_back(s); break; }
    Params p = P0; p.data = data_kind(dstr); p.sd = (float)c.d("sd", 0.02); p.n = nA; p.nph = (int)ends.size();
    p.gapmode = gstr == "dense" ? G_DENSE : gstr == "quiet" ? G_QUIET : G_SPARSE;
    const std::string hrs = c.s("hr", "all"); p.hruler = hrs == "all"; p.noprobe = hrs == "none";
    p.tcols = std::count(kinds.begin(), kinds.end(), (int)K_TMEM) ? 512 : 256;   // TMEM readers need columns 256..511
    p.total_ns = ends.back(); p.ring_ns = (long long)(c.d("ring_us", 50) * 1e3);
    p.rcap = (unsigned)std::min<double>(RCAP_MAX, p.total_ns / (double)p.ring_ns * 1.2 + 1000);
    const double bin_us = c.d("bin_us", 100);
    CK(cudaMemcpy(d_end, ends.data(), ends.size() * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_kind, kinds.data(), kinds.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tr, tr.data(), 256, cudaMemcpyHostToDevice));
    // medium-MMA SMs: mk SMs of partition A, round-robin over the 8 clock domains;
    // or mdom=<d>.<d>... (set cdx): every SM of the listed clock domains (needs the full grid, n = nsm; not with mk)
    const int mk = (int)c.d("mk", 0); const std::string mdoms = c.s("mdom", ""); std::vector<unsigned char> mdm(256, 0); std::vector<int> mdsm, mdl;
    if (!mdoms.empty()) {
      if (mk) { fprintf(stderr, "mdom and mk together: %s\n", line.c_str()); return 1; }
      if (nA != nsm) { fprintf(stderr, "mdom needs n=%d (full grid), got nA=%d: %s\n", nsm, nA, line.c_str()); return 1; }
      std::stringstream ss(mdoms); std::string t;
      while (std::getline(ss, t, '.')) { char* e; const long d = strtol(t.c_str(), &e, 10);
        if (t.empty() || *e || d < 0 || d >= (long)D.doms.size() || std::count(mdl.begin(), mdl.end(), (int)d)) { fprintf(stderr, "bad mdom %s\n", mdoms.c_str()); return 1; }
        mdl.push_back((int)d); }
      for (int s : pp.smA) if (D.dom_of[s] >= 0 && std::count(mdl.begin(), mdl.end(), D.dom_of[s])) { mdm[s] = 1; mdsm.push_back(s); }
    } else { std::vector<std::vector<int>> bydom(8); for (int s : pp.smA) if (D.dom_of[s] >= 0) bydom[D.dom_of[s]].push_back(s);
      for (size_t i = 0; (int)mdsm.size() < mk; i++) { bool any = false; for (int d = 0; d < 8 && (int)mdsm.size() < mk; d++) if (i < bydom[d].size()) { mdm[bydom[d][i]] = 1; mdsm.push_back(bydom[d][i]); any = true; } if (!any) break; } }
    CK(cudaMemcpy(d_med, mdm.data(), 256, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_t0, 0, 8)); CK(cudaMemset(d_phs, 0, (size_t)nA * MAXPH * PHS * 8)); CK(cudaMemset(d_rc, 0, nsm * 4));
    CK(cudaDeviceSynchronize());
    // reset: idle, then check the last 100 ms of NVML
    const double reset_s = c.d("reset_s", 2.0);
    std::this_thread::sleep_for(std::chrono::duration<double>(reset_s));
    const double hr = now_s(); auto rs = nv.summary(hr - 0.1, hr);
    *h_flag = 0; nv.clear();
    const u64 e0 = nv.energy_mj(); const double he0 = now_s();
    burst_kernel<<<nA, NT, SMEM_BYTES, pp.sA>>>(p); CK(cudaGetLastError());
    double tw = now_s();
    while (*h_flag == 0) if (now_s() - tw > 10) { fprintf(stderr, "kernel did not start\n"); return 1; }
    const u64 t0g = *(volatile u64*)h; const double h0 = t0g * 1e-9 - off;
    const double t0_wall = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count() - (now_s() - h0);   // W: wall time of t0 (aligns external samplers)
    CK(cudaStreamSynchronize(pp.sA));
    const u64 e1 = nv.energy_mj(); const double he1 = now_s();
    const double h1 = h0 + p.total_ns * 1e-9;
    // NVML per sample inside [h0 - 50 ms, h1 + 50 ms], time relative to t0 in ms
    std::vector<double> nt; std::vector<unsigned> nmhz, nmw, ntemp, nrsn, nmem;
    { std::lock_guard<std::mutex> l(nv.mu); for (auto& x : nv.s) if (x.t >= h0 - 0.05 && x.t <= h1 + 0.05) { nt.push_back((x.t - h0) * 1e3); nmhz.push_back(x.mhz); nmw.push_back(x.mw / 1000); ntemp.push_back(x.temp); nrsn.push_back((unsigned)x.reasons); nmem.push_back(x.memmhz); } }
    auto sm = nv.summary(h0, h1);
    // device data
    std::vector<unsigned> rc(nA); CK(cudaMemcpy(rc.data(), d_rc, nA * 4, cudaMemcpyDeviceToHost));
    std::vector<int> smv(nA); CK(cudaMemcpy(smv.data(), d_sm, nA * 4, cudaMemcpyDeviceToHost));
    std::vector<u64> phs((size_t)nA * MAXPH * PHS); CK(cudaMemcpy(phs.data(), d_phs, phs.size() * 8, cudaMemcpyDeviceToHost));
    std::vector<u64> ring((size_t)nA * p.rcap * REC); CK(cudaMemcpy(ring.data(), d_ring, ring.size() * 8, cudaMemcpyDeviceToHost));
    // binned traces: per SM, segment (dclk, dgt, dfma) assigned to the bin of its midpoint
    const double bin_ns = bin_us * 1e3; const int nbin = (int)std::ceil(p.total_ns / bin_ns);
    std::vector<float> sc((size_t)nA * nbin, 0), sg((size_t)nA * nbin, 0), sf((size_t)nA * nbin, 0);
    double rsp = 0; long nrsp = 0; unsigned rmin = ~0u;
    for (int b = 0; b < nA; b++) {
      const u64* r = &ring[(size_t)b * p.rcap * REC]; rmin = std::min(rmin, rc[b]);
      for (unsigned i = 1; i < rc[b]; i++) {
        const double g0 = (double)(r[(i - 1) * REC] - t0g), g1 = (double)(r[i * REC] - t0g), dg = g1 - g0;
        if (dg <= 0) continue; rsp += dg; nrsp++;
        const int k = (int)((g0 + g1) * 0.5 / bin_ns); if (k < 0 || k >= nbin) continue;
        sc[(size_t)b * nbin + k] += (float)(r[i * REC + 1] - r[(i - 1) * REC + 1]); sg[(size_t)b * nbin + k] += (float)dg;
        sf[(size_t)b * nbin + k] += (float)(r[i * REC + 2] - r[(i - 1) * REC + 2]);
      }
    }
    std::vector<float> tr9((size_t)9 * 2 * nbin, -1.f);
    { std::vector<std::vector<double>> vc(9), vf(9);
      for (int k = 0; k < nbin; k++) {
        for (int d = 0; d < 9; d++) { vc[d].clear(); vf[d].clear(); }
        for (int b = 0; b < nA; b++) { const float g = sg[(size_t)b * nbin + k]; if (g <= 0) continue; const int d = D.dom_of[smv[b]];
          const double cm = sc[(size_t)b * nbin + k] / g * 1e3, fr = sf[(size_t)b * nbin + k] / g * 1e3;   // MHz, FFMA per us (per lane)
          if (d >= 0) { vc[d].push_back(cm); if (fr > 0) vf[d].push_back(fr); } vc[8].push_back(cm); if (fr > 0) vf[8].push_back(fr); }
        for (int d = 0; d < 9; d++) { tr9[((size_t)d * 2 + 0) * nbin + k] = (float)med(vc[d]); tr9[((size_t)d * 2 + 1) * nbin + k] = (float)med(vf[d]); }
      } }
    char fn[512]; snprintf(fn, sizeof fn, "%s/%s_%04d.f32", od.c_str(), tg.c_str(), idx);
    { std::ofstream f(fn, std::ios::binary); f.write((const char*)tr9.data(), tr9.size() * 4); }
    // per-phase stats over SMs (HEAVY phases): batches, first-2ms batches, edge errors
    std::vector<double> pb, pb2, pe0, pe1, plt;   // pe0: max(first batch - phase start) us, pe1: max(phase end - last batch) us
    for (int i = 0; i < p.nph; i++) {
      { double lt = 0; for (int b = 0; b < nA; b++) lt += phs[((size_t)b * MAXPH + i) * PHS + 4]; plt.push_back(lt); }
      if (kinds[i] != K_HEAVY && kinds[i] != K_MED) { pb.push_back(-1); pb2.push_back(-1); pe0.push_back(-1); pe1.push_back(-1); continue; }
      const double st = (i ? ends[i - 1] : 0), en = ends[i]; double s0 = 0, s2 = 0, m0 = 0, m1 = 0;
      for (int b = 0; b < nA; b++) { const u64* s = &phs[((size_t)b * MAXPH + i) * PHS]; s0 += s[0]; s2 += s[1];
        if (s[0]) { m0 = std::max(m0, ((double)(s[2] - t0g) - st) * 1e-3); m1 = std::max(m1, (en - (double)(s[3] - t0g)) * 1e-3); } }
      pb.push_back(s0); pb2.push_back(s2); pe0.push_back(m0); pe1.push_back(m1);
    }
    // per-SM MMA batches summed over the M phases, as [sm, batches] sorted by SM id (cdx: light-domain SMs must be 0)
    std::vector<std::pair<int, double>> smb;
    if (std::count(kinds.begin(), kinds.end(), (int)K_MED))
      for (int b = 0; b < nA; b++) { double x = 0; for (int i = 0; i < p.nph; i++) if (kinds[i] == K_MED) x += phs[((size_t)b * MAXPH + i) * PHS]; smb.push_back({smv[b], x}); }
    std::sort(smb.begin(), smb.end());
    const double Pj = (e1 - e0) / 1000.0 / (he1 - he0);
    std::string out; char b[1024];
    snprintf(b, sizeof b, "{\"bus\":\"%s\",\"idx\":%d,\"name\":\"%s\",\"hr\":\"%s\",\"round\":%d,\"ev\":%d,\"data\":\"%s\",\"gap\":\"%s\",\"pat\":\"%s\",\"n_req\":%d,\"nA\":%d,"
             "\"reset_s\":%.2f,\"reset_rsn\":\"0x%llx\",\"reset_mhz\":%.0f,\"reset_temp\":%.1f,\"reset_w\":%.1f,\"reset_ok\":%s,"
             "\"total_ms\":%.3f,\"ring_us\":%.1f,\"ring_dt_us\":%.2f,\"ring_min\":%u,\"rcap\":%u,\"bin_us\":%.1f,\"nbin\":%d,\"trace\":\"%s\",",
             D.bus, idx, name.c_str(), hrs.c_str(), (int)c.d("round", -1), (int)c.d("ev", -1), dstr.c_str(), gstr.c_str(), pat.c_str(), nreq, nA,
             reset_s, rs.rsn_or, rs.mhz_avg, rs.temp, rs.w_avg, (rs.rsn_or & 4) ? "false" : "true",
             p.total_ns * 1e-6, p.ring_ns * 1e-3, nrsp ? rsp / nrsp * 1e-3 : -1, rmin, p.rcap, bin_us, nbin, fn);
    out = b;
    snprintf(b, sizeof b, "\"t0_wall\":%.6f,", t0_wall); out += b;
    snprintf(b, sizeof b, "\"P_W_counter\":%.2f,\"nvml_mhz\":%.1f,\"w_avg\":%.2f,\"w_max\":%.2f,\"share4\":%.4f,\"reasons\":\"0x%llx\",\"temp\":%.1f,\"nsamp\":%d,\"valid_zero\":%s,",
             Pj, sm.mhz_avg, sm.w_avg, sm.w_max, sm.share4, sm.rsn_or, sm.temp, sm.n, valid_zero(sm, Pj) ? "true" : "false");
    out += b;
    std::vector<double> pst; for (int i = 0; i < p.nph; i++) pst.push_back((i ? ends[i - 1] : 0) * 1e-6);
    out += "\"ph_kind\":" + jarr(kinds, "%d") + ",\"ph_start_ms\":" + jarr(pst, "%.3f") + ",\"ph_batches\":" + jarr(pb, "%.0f") + ",\"ph_batches_2ms\":" + jarr(pb2, "%.0f") + ",\"ph_light\":" + jarr(plt, "%.0f") + ",\"mk\":" + std::to_string(mk) + ",\"med_sm\":" + jarr(mdsm, "%d");
    out += ",\"mdom\":" + jarr(mdl, "%d") + ",\"n_mma_sm\":" + std::to_string(mdsm.size()) + ",\"dom_variant\":\"" + std::string(1, D.variant) + "\"";
    { std::string ds = ",\"doms\":["; for (size_t d = 0; d < D.doms.size(); d++) ds += (d ? "," : "") + jarr(D.doms[d], "%d"); out += ds + "]"; }
    { std::string ms = ",\"m_batches_sm\":["; for (size_t i = 0; i < smb.size(); i++) { char q[48]; snprintf(q, sizeof q, "%s[%d,%.0f]", i ? "," : "", smb[i].first, smb[i].second); ms += q; } out += ms + "]"; }
    out += ",\"ph_edge0_us\":" + jarr(pe0, "%.1f") + ",\"ph_edge1_us\":" + jarr(pe1, "%.1f");
    out += ",\"tracer_sm\":" + jarr(trsm, "%d") + ",\"sm_a\":" + jarr(pp.smA, "%d") + ",\"nomerge\":" + std::to_string((int)c.d("nomerge", 0)) + ",\"tcols\":" + std::to_string(p.tcols);
    out += ",\"nv_t_ms\":" + jarr(nt, "%.2f") + ",\"nv_mhz\":" + jarr(nmhz, "%u") + ",\"nv_w\":" + jarr(nmw, "%u") + ",\"nv_temp\":" + jarr(ntemp, "%u") + ",\"nv_rsn\":" + jarr(nrsn, "%u") + ",\"nv_memmhz\":" + jarr(nmem, "%u");
    out += "}";
    puts(out.c_str()); fflush(stdout); idx++;
  }
  nv.stop(); return 0;
}
