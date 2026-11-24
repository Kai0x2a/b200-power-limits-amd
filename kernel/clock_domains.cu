// clock_domains.cu: do different SMs of one B200 run at different clocks at the same moment? (sm_100a)
// The repo uses it for the clock-domain map (config set dom2, analysis/clock_domains.py), which gives DOMS_A / DOMS_B in common.cuh.
//
// One persistent CTA per SM (200 KB smem forces 1 CTA/SM). The SM's role comes from a table indexed by %smid:
//   role 0 = idle: only the ruler warp runs.
//   role 1 = MMA: warp 0 issues back-to-back bf16 tcgen05.mma (M128 N256 K16, batches of 64, two in flight) on resident
//            smem tiles, during a duty fraction d of each period (d=1: always). data=rand -> high power; zero -> low.
//   role 2 = control: warp 0 allocates TMEM like role 1 but issues no MMA (it only polls globaltimer).
// Every SM: warp 1 = ruler. A dependent FFMA chain (x = fma(x,a,b)), 256 per step, with a globaltimer + clock64 read
//   every 16 steps. In the steady window it records FFMA count, clock64 delta and globaltimer delta. So per SM:
//     clock rate  = d(clock64)/d(globaltimer)
//     ruler speed = FFMAs / ns of wall time         [work done per wall time, independent of clock64]
//     cyc/FFMA    = d(clock64)/FFMAs                [constant if clock64 counts the cycles the SM really runs]
//   H1 (clock64 under-counts on MMA SMs): ruler speed equal on all SMs, cyc/FFMA lower on MMA SMs.
//   H2 (real local clock): ruler speed lower on MMA SMs by the clock ratio, cyc/FFMA equal.
// Startup: a cluster-launch kernel records which SMs share a cluster (clusters never span a GPC), so union-find over
//   many launches gives the GPC groups. Printed as a "#gpc" JSON line.
// Configs on stdin: pat=none|all|first:K|even|pairs|gpchalf|gpcpart|gpcq|one:S [role=1|2] data=rand|zero [d=1]
//   [per_us=100] [dur_s=3] [win_a=0.3] [win_b=0.95] [name=..]; pat=idle measures idle power.
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvml.h>
#include <stdint.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "ptx.cuh"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); exit(1);} } while (0)
#define NK(x) do { nvmlReturn_t e = (x); if (e != NVML_SUCCESS) { fprintf(stderr, "NVML %s @%d: %s\n", #x, __LINE__, nvmlErrorString(e)); exit(1);} } while (0)
typedef unsigned long long u64;

constexpr int ABYTES = 16384, BBYTES = 32768;
constexpr int SMEM_BYTES = 200 * 1024;
constexpr int REC = 10;   // per CTA: smid, role, r_ffma, r_dc, r_dg, m_dc, m_dg, m_flops, nsmid, spare

struct Params {
  const int* roles; int data; double d; long long per_ns;
  long long dur_ns, win_a_ns, win_b_ns;
  u64* t0; volatile int* h_flag; u64* rec; float* sink;
};

__device__ __forceinline__ u64 gt() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned smid() { unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
__device__ __forceinline__ unsigned nsmid() { unsigned s; asm volatile("mov.u32 %0, %%nsmid;" : "=r"(s)); return s; }
__host__ __device__ __forceinline__ unsigned hash32(unsigned x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
__host__ __device__ __forceinline__ unsigned rand_bf16x2(unsigned h) {
  unsigned h2 = hash32(h + 99);
  unsigned lo = ((h >> 31) << 15) | (126u << 7) | (h & 127u), hi = ((h2 >> 31) << 15) | (126u << 7) | (h2 & 127u);
  return lo | (hi << 16);
}
DEVI u64 gt_w() { return __shfl_sync(0xffffffffu, gt(), 0); }

__global__ void __launch_bounds__(64, 1) smk(const __grid_constant__ Params p) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* Bs = smem; uint8_t* As = smem + BBYTES;
  __shared__ uint64_t bar[2], fin; __shared__ uint32_t s_tmem; __shared__ int s_role; __shared__ unsigned s_sm;
  const int b = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  if (tid == 0) { s_sm = smid(); s_role = p.roles[s_sm]; }
  __syncthreads();
  const int role = s_role;
  for (int i = tid; i < (BBYTES + ABYTES) / 4; i += blockDim.x)
    ((unsigned*)smem)[i] = p.data ? rand_bf16x2(hash32(b * 1000003u + i * 7u + 12345u)) : 0u;
  fence_proxy_async_smem();
  if (tid == 0) {
    mbar_init(&bar[0], 1); mbar_init(&bar[1], 1); mbar_init(&fin, 1); fence_mbar_init();
    u64 old = atomicCAS(p.t0, 0ull, gt() + 300000ull);
    if (old == 0ull) { *p.h_flag = 1; __threadfence_system(); }
  }
  if (w == 0 && role >= 1) { tmem_alloc(&s_tmem, 256); tmem_relinquish(); }
  tc_fence_before(); __syncthreads(); tc_fence_after();
  const u64 t0 = *(volatile u64*)p.t0, tend = t0 + p.dur_ns, w0 = t0 + p.win_a_ns, w1 = t0 + p.win_b_ns;
  while (gt() < t0) {}
  u64* r = p.rec + (u64)b * REC;
  if (w == 0) {
    u64 c0 = 0, c1 = 0, g0 = 0, g1 = 0, fl = 0; bool in = false;
    if (role == 1) {
      const uint32_t tm = s_tmem, idesc = make_idesc_bf16(128, 256);
      const uint64_t ad = make_sdesc_k_sw128(smem_u32(As)), bd = make_sdesc_k_sw128(smem_u32(Bs));
      constexpr u64 fl_b = 64ull * 2 * 128 * 256 * 16;
      uint32_t ph[2] = {0, 0}, acc = 0; int q = 0; bool pend[2] = {false, false};
      const u64 act_ns = (u64)(p.d * p.per_ns);
      for (;;) {
        const u64 now = gt_w();
        if (now >= w0 && now < w1) { if (!in) { in = true; c0 = clock64(); g0 = now; } c1 = clock64(); g1 = now; }
        if (now >= tend) break;
        const bool act = p.d >= 1.0 || ((now - t0) % (u64)p.per_ns) < act_ns;
        if (act) {
#pragma unroll 1
          for (int j = 0; j < 16; j++)
#pragma unroll
            for (int k = 0; k < 4; k++) { umma_bf16_ss_w(tm, ad + 2 * k, bd + 2 * k, idesc, acc); acc = 1; }
          umma_commit_w(&bar[q]); pend[q] = true;
          if (now >= w0 && now < w1) fl += fl_b;
          if (pend[q ^ 1]) { mbar_wait(&bar[q ^ 1], ph[q ^ 1]); ph[q ^ 1] ^= 1; pend[q ^ 1] = false; }
          q ^= 1;
        } else {
          for (int k = 0; k < 2; k++) if (pend[k]) { mbar_wait(&bar[k], ph[k]); ph[k] ^= 1; pend[k] = false; }
          __nanosleep(200);
        }
      }
      for (int k = 0; k < 2; k++) if (pend[k]) { mbar_wait(&bar[k], ph[k]); ph[k] ^= 1; pend[k] = false; }
      umma_commit_w(&fin); mbar_wait(&fin, 0);
    } else {
      for (;;) {   // role 0 / 2: poll globaltimer only, so the warp also records the SM clock
        const u64 now = gt_w();
        if (now >= w0 && now < w1) { if (!in) { in = true; c0 = clock64(); g0 = now; } c1 = clock64(); g1 = now; }
        if (now >= tend) break;
        __nanosleep(1000);
      }
    }
    if (lane == 0) { r[5] = c1 - c0; r[6] = g1 - g0; r[7] = fl; }
  } else {
    // ruler warp
    float x = 1.0f + lane * 1e-3f; const float a = 0.999999f, bb = 1e-6f;
    u64 n = 0, n0 = 0, n1 = 0, c0 = 0, c1 = 0, g0 = 0, g1 = 0; bool in = false;
    for (;;) {
#pragma unroll 1
      for (int s = 0; s < 16; s++) {
#pragma unroll
        for (int k = 0; k < 256; k++) asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x) : "f"(a), "f"(bb));
      }
      n += 16 * 256;
      const u64 c = clock64(); const u64 now = gt();
      if (now >= w0 && now < w1) { if (!in) { in = true; c0 = c; g0 = now; n0 = n; } c1 = c; g1 = now; n1 = n; }
      if (now >= tend) break;
    }
    if (x == 12345.f) p.sink[b] = x;
    if (lane == 0) { r[0] = s_sm; r[1] = role; r[2] = n1 - n0; r[3] = c1 - c0; r[4] = g1 - g0; r[8] = nsmid(); }
  }
  __syncwarp();
  tc_fence_before(); __syncthreads(); tc_fence_after();
  if (w == 0 && role >= 1) tmem_dealloc(s_tmem, 256);
}

// cluster map kernel: record %smid per CTA; the CTAs of one cluster are consecutive blockIdx.x
__global__ void mapk(int* out) {
  extern __shared__ uint8_t sm[];
  if (threadIdx.x == 0) { out[blockIdx.x] = smid(); sm[0] = 1; u64 t = gt(); while (gt() < t + 30000) {} }
}

struct Sample { double t; unsigned sm_mhz, temp; unsigned long long reasons; };
static std::vector<Sample> g_s; static std::mutex g_mu; static std::atomic<bool> g_run{true};
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void sampler(nvmlDevice_t d) {
  while (g_run) {
    Sample s{}; s.t = now_s();
    nvmlDeviceGetClockInfo(d, NVML_CLOCK_SM, &s.sm_mhz); nvmlDeviceGetTemperature(d, NVML_TEMPERATURE_GPU, &s.temp);
    nvmlDeviceGetCurrentClocksEventReasons(d, &s.reasons);
    { std::lock_guard<std::mutex> l(g_mu); g_s.push_back(s); if (g_s.size() > 100000) g_s.erase(g_s.begin(), g_s.begin() + 50000); }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
}
static void sleep_until_s(double t) { double d = t - now_s(); if (d > 0) std::this_thread::sleep_for(std::chrono::duration<double>(d)); }

static std::vector<int> uf;
static int fnd(int x) { while (uf[x] != x) x = uf[x] = uf[uf[x]]; return x; }

int main() {
  CK(cudaSetDevice(0)); cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  char bus[64]; CK(cudaDeviceGetPCIBusId(bus, sizeof bus, 0));
  NK(nvmlInit_v2()); nvmlDevice_t nd; NK(nvmlDeviceGetHandleByPciBusId_v2(bus, &nd));
  const int nsm = prop.multiProcessorCount;
  fprintf(stderr, "# %s SMs=%d bus=%s\n", prop.name, nsm, bus);

  // ---- GPC map via cluster launches
  const int MAXSM = 256;
  uf.resize(MAXSM); std::iota(uf.begin(), uf.end(), 0);
  int* d_out; CK(cudaMalloc(&d_out, 4096 * 4));
  CK(cudaFuncSetAttribute(mapk, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  CK(cudaFuncSetAttribute(mapk, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
  int pair_tpc = 0, pair_tot = 0; std::set<int> seen;
  std::map<int, int> maxcl;
  for (int cs : {2, 4, 8, 16}) {
    cudaLaunchConfig_t cfg = {}; cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.blockDim = dim3(32); cfg.dynamicSmemBytes = SMEM_BYTES; cfg.attrs = at; cfg.numAttrs = 1;
    int ncl = 0; cfg.gridDim = dim3(cs);
    if (cudaOccupancyMaxActiveClusters(&ncl, mapk, &cfg) != cudaSuccess || ncl == 0) { cudaGetLastError(); fprintf(stderr, "# cluster %d: not launchable\n", cs); continue; }
    maxcl[cs] = ncl;
    const int grid = cs * ncl; cfg.gridDim = dim3(grid);
    for (int rep = 0; rep < 30; rep++) {
      CK(cudaMemset(d_out, 0xff, grid * 4));
      CK(cudaLaunchKernelEx(&cfg, mapk, d_out)); CK(cudaDeviceSynchronize());
      std::vector<int> o(grid); CK(cudaMemcpy(o.data(), d_out, grid * 4, cudaMemcpyDeviceToHost));
      for (int c = 0; c < ncl; c++) {
        for (int i = 0; i < cs; i++) { seen.insert(o[c * cs + i]); uf[fnd(o[c * cs + i])] = fnd(o[c * cs]); }
        if (cs == 2) { pair_tot++; if ((o[c * 2] >> 1) == (o[c * 2 + 1] >> 1)) pair_tpc++; }
      }
    }
  }
  std::map<int, std::vector<int>> grp;
  for (int s : seen) grp[fnd(s)].push_back(s);
  std::vector<std::vector<int>> gpcs; for (auto& kv : grp) gpcs.push_back(kv.second);
  std::sort(gpcs.begin(), gpcs.end(), [](auto& a, auto& b) { return a[0] < b[0]; });
  std::vector<int> gpc_of(MAXSM, -1);
  for (size_t g = 0; g < gpcs.size(); g++) for (int s : gpcs[g]) gpc_of[s] = (int)g;
  printf("{\"gpc_map\":[");
  for (size_t g = 0; g < gpcs.size(); g++) { printf("%s[", g ? "," : ""); for (size_t i = 0; i < gpcs[g].size(); i++) printf("%s%d", i ? "," : "", gpcs[g][i]); printf("]"); }
  printf("],\"seen\":%zu,\"cluster2_same_tpc_frac\":%.3f,\"max_active_clusters\":{", seen.size(), pair_tot ? (double)pair_tpc / pair_tot : -1.0);
  { bool f = true; for (auto& kv : maxcl) { printf("%s\"%d\":%d", f ? "" : ",", kv.first, kv.second); f = false; } }
  printf("}}\n"); fflush(stdout);

  // ---- main runs
  CK(cudaSetDeviceFlags(cudaDeviceMapHost));
  static Params p; memset(&p, 0, sizeof p);
  int* d_roles; CK(cudaMalloc(&d_roles, MAXSM * 4)); p.roles = d_roles;
  CK(cudaMalloc(&p.t0, 8)); CK(cudaMalloc(&p.rec, (size_t)nsm * REC * 8)); CK(cudaMalloc(&p.sink, nsm * 4));
  int* h_flag; CK(cudaHostAlloc(&h_flag, 64, cudaHostAllocMapped)); int* dh; CK(cudaHostGetDevicePointer(&dh, h_flag, 0)); p.h_flag = dh;
  CK(cudaFuncSetAttribute(smk, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
  std::thread th(sampler, nd);
  double idle_P = -1;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::map<std::string, std::string> m; { std::istringstream is(line); std::string tok;
      while (is >> tok) { auto e = tok.find('='); if (e != std::string::npos) m[tok.substr(0, e)] = tok.substr(e + 1); } }
    auto gd = [&](const char* k, double d) { return m.count(k) ? atof(m[k].c_str()) : d; };
    const std::string pat = m.count("pat") ? m["pat"] : "none";
    const bool idle = pat == "idle";
    const int rv = (int)gd("role", 1);
    std::vector<int> roles(MAXSM, 0);
    const int ng = (int)gpcs.size();
    for (int s = 0; s < MAXSM; s++) {
      bool on = false; const int g = gpc_of[s];
      if (pat == "all") on = true;
      else if (pat.rfind("first:", 0) == 0) on = s < atoi(pat.c_str() + 6);
      else if (pat == "even") on = (s % 2) == 0;
      else if (pat == "pairs") on = (s % 4) < 2;
      else if (pat == "gpchalf") on = g >= 0 && (g % 2) == 0;
      else if (pat == "gpcq") on = g >= 0 && (g % 4) == 0;
      else if (pat == "gpcpart") {           // even GPCs: alternate TPCs (both SMs) by rank inside the GPC; odd GPCs: idle
        if (g >= 0 && (g % 2) == 0) { auto& v = gpcs[g]; int rk = (int)(std::find(v.begin(), v.end(), s) - v.begin()); on = ((rk / 2) % 2) == 0; }
      }
      else if (pat.rfind("one:", 0) == 0) on = s == atoi(pat.c_str() + 4);
      roles[s] = on ? rv : 0;
    }
    CK(cudaMemcpy(d_roles, roles.data(), MAXSM * 4, cudaMemcpyHostToDevice));
    p.data = m["data"] != "zero"; p.d = gd("d", 1.0); p.per_ns = (long long)(gd("per_us", 100) * 1000);
    const double dur = gd("dur_s", 3.0), wa = gd("win_a", 0.3), wb = gd("win_b", 0.95);
    p.dur_ns = (long long)(dur * 1e9); p.win_a_ns = (long long)(wa * dur * 1e9); p.win_b_ns = (long long)(wb * dur * 1e9);
    std::this_thread::sleep_for(std::chrono::milliseconds((int)gd("pre_idle_ms", 500)));
    CK(cudaMemset(p.t0, 0, 8)); CK(cudaMemset(p.rec, 0, (size_t)nsm * REC * 8)); CK(cudaDeviceSynchronize()); *(volatile int*)h_flag = 0;
    double h0;
    if (!idle) {
      smk<<<nsm, 64, SMEM_BYTES>>>(p); CK(cudaGetLastError());
      double tw = now_s();
      while (*(volatile int*)h_flag == 0) if (now_s() - tw > 10) { fprintf(stderr, "kernel did not start\n"); return 1; }
      h0 = now_s() + 0.0003;
    } else h0 = now_s();
    double hA = h0 + wa * dur, hB = h0 + wb * dur; unsigned long long eA, eB;
    sleep_until_s(hA); NK(nvmlDeviceGetTotalEnergyConsumption(nd, &eA)); hA = now_s();
    sleep_until_s(hB); NK(nvmlDeviceGetTotalEnergyConsumption(nd, &eB)); hB = now_s();
    if (!idle) CK(cudaDeviceSynchronize()); else sleep_until_s(h0 + dur);
    std::vector<u64> r((size_t)nsm * REC); CK(cudaMemcpy(r.data(), p.rec, r.size() * 8, cudaMemcpyDeviceToHost));
    double smhz = 0, stemp = 0; unsigned long long rs = 0; int ns = 0; unsigned mn = 99999, mx = 0;
    { std::lock_guard<std::mutex> l(g_mu); for (auto& s : g_s) if (s.t >= hA && s.t <= hB) { smhz += s.sm_mhz; stemp += s.temp; rs |= s.reasons; ns++; mn = std::min(mn, s.sm_mhz); mx = std::max(mx, s.sm_mhz); } }
    const double P = (eB - eA) / 1000.0 / (hB - hA);
    if (idle) idle_P = P;
    printf("{\"name\":\"%s\",\"pat\":\"%s\",\"role\":%d,\"data\":\"%s\",\"d\":%.3f,\"per_us\":%.0f,\"P_W\":%.2f,\"idle_P_W\":%.2f,\"mhz_nvml\":%.1f,\"mhz_nvml_min\":%u,\"mhz_nvml_max\":%u,\"temp\":%.1f,\"reasons\":\"0x%llx\",\"nsamp\":%d,\"sm\":[",
           m.count("name") ? m["name"].c_str() : "", pat.c_str(), rv, p.data ? "rand" : "zero", p.d, p.per_ns / 1000.0, P, idle_P,
           ns ? smhz / ns : -1, mn, mx, ns ? stemp / ns : -1, rs, ns);
    if (!idle) for (int b = 0; b < nsm; b++) {
      const u64* q = &r[(size_t)b * REC];
      printf("%s[%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%d]", b ? "," : "", q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8], gpc_of[q[0] % MAXSM]);
    }
    printf("]}\n"); fflush(stdout);
  }
  g_run = false; th.join();
  return 0;
}
