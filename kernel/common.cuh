// common.cuh: shared host/device helpers for the power-limit microbenchmarks (header only).
// Used by kernel/burst.cu and kernel/schedule.cu: green contexts, GPC map, DOMS_A / DOMS_B, clock probe,
// normal fill, NVML power, host<->globaltimer offset. Build: nvcc -gencode arch=compute_100a,code=sm_100a -O3 -std=c++17 ... -lnvidia-ml -lcuda
#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <nvml.h>
#include <stdint.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s @%s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1);} } while (0)
#define CU(x) do { CUresult e_ = (x); if (e_ != CUDA_SUCCESS) { const char* s_; cuGetErrorString(e_, &s_); fprintf(stderr, "CU %s @%s:%d: %s\n", #x, __FILE__, __LINE__, s_); exit(1);} } while (0)
#define NK(x) do { nvmlReturn_t e_ = (x); if (e_ != NVML_SUCCESS) { fprintf(stderr, "NVML %s @%s:%d: %s\n", #x, __FILE__, __LINE__, nvmlErrorString(e_)); exit(1);} } while (0)
typedef unsigned long long u64;

namespace cap {

// ---------------- device basics
__device__ __forceinline__ u64 gt() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned smid() { unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
__host__ __device__ __forceinline__ unsigned hash32(unsigned x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }

// ---------------- data fills. kind: 0 zero, 1 urand (random sign, |v| in [0.5,1)), 2 normal(0, sd)
enum { D_ZERO = 0, D_URAND = 1, D_NORMAL = 2 };
inline int data_kind(const std::string& s) { return s == "zero" ? D_ZERO : s == "normal" ? D_NORMAL : D_URAND; }
__host__ __device__ inline float gauss(size_t i, unsigned seed) {
  unsigned h = hash32((unsigned)i ^ seed ^ (unsigned)(i >> 32) * 0x9e3779b9U), h2 = hash32(h + 0x51ed27u);
  float u1 = ((h >> 8) + 1) * (1.f / 16777217.f), u2 = (h2 >> 8) * (1.f / 16777216.f);
  return sqrtf(-2.f * logf(u1)) * cosf(6.2831853f * u2);
}
__host__ __device__ inline unsigned short bf16_bits(size_t i, int kind, float sd, unsigned seed) {
  if (kind == D_ZERO) return 0;
  unsigned h = hash32((unsigned)i ^ seed ^ (unsigned)(i >> 32) * 0x9e3779b9U);
  if (kind == D_URAND) return (unsigned short)(((h >> 31) << 15) | (126u << 7) | (h & 127u));
  float f = sd * gauss(i, seed); unsigned u; memcpy(&u, &f, 4); return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
}
// fp8 e4m3: normal data is scaled per tensor so that ~4.5 sd maps to 448 (amax-style quantization, like real fp8 weights)
__host__ __device__ inline unsigned char fp8_bits(size_t i, int kind, float sd, unsigned seed) {
  if (kind == D_ZERO) return 0;
  unsigned h = hash32((unsigned)i ^ seed ^ (unsigned)(i >> 32) * 0x9e3779b9U);
  if (kind == D_URAND) return (unsigned char)(((h >> 31) << 7) | (6u << 3) | (h & 7u));   // |v| in [0.5,1)
  float f = gauss(i, seed) * (448.f / 4.5f); (void)sd;
  __nv_fp8_e4m3 q(f); return *(unsigned char*)&q;
}
// e2m1 nibble: urand = random sign, magnitude code in {1..7}; normal = gauss scaled so 4.5 sd -> 6.0
__host__ __device__ inline unsigned char fp4_nib(size_t i, int kind, unsigned seed) {
  if (kind == D_ZERO) return 0;
  unsigned h = hash32((unsigned)i ^ seed ^ 0x2545F491u);
  if (kind == D_URAND) return (unsigned char)(((h >> 31) << 3) | (1 + (h % 7)));
  float a = fabsf(gauss(i, seed) * (6.f / 4.5f));
  const float lv[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6}; int b = 0; for (int k = 1; k < 8; k++) if (fabsf(a - lv[k]) < fabsf(a - lv[b])) b = k;
  return (unsigned char)(((h >> 31) << 3) | b);
}
// fill a global byte buffer. prec: 0 bf16, 1 fp8, 2 fp4 (packed 2 per byte)
__global__ void fill_bytes(unsigned char* q, size_t nbytes, int prec, int kind, float sd, unsigned seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < nbytes; i += (size_t)gridDim.x * blockDim.x) {
    if (prec == 0) { unsigned short b = bf16_bits(i >> 1, kind, sd, seed); q[i] = (i & 1) ? (b >> 8) : (b & 0xff); }
    else if (prec == 1) q[i] = fp8_bits(i, kind, sd, seed);
    else q[i] = fp4_nib(2 * i, kind, seed) | (fp4_nib(2 * i + 1, kind, seed) << 4);
  }
}

// ---------------- small kernels
__global__ void mark_k(u64* m, int i, volatile int* busy, int v) { m[i] = gt(); if (busy) *busy = v; __threadfence_system(); }
__global__ void sleep_k(long long ns) { u64 t = gt(); while ((long long)(gt() - t) < ns) __nanosleep(5000); }
__global__ void smid_k(int* out, long long spin) { extern __shared__ unsigned char s_[]; if (threadIdx.x == 0) { s_[0] = 0; out[blockIdx.x] = smid(); u64 t = gt(); while ((long long)(gt() - t) < spin) {} } }
__global__ void mapk(int* out) { extern __shared__ unsigned char s_[]; if (threadIdx.x == 0) { out[blockIdx.x] = smid(); s_[0] = 1; u64 t = gt(); while (gt() < t + 30000) {} } }

// side probe: one CTA per SM (200 KB smem -> 1 CTA/SM) on the spare partition. Splits busy/idle by a flag that
// mark_k sets. rec per CTA: smid, busy_dc, busy_dg, idle_dc, idle_dg, ntrace. Optional trace of (gt|busy<<63, clock64).
constexpr int PREC = 6;
constexpr int PROBE_SMEM = 200 * 1024;  // probe_k writes s_[0]: ALWAYS launch it with >= 1 byte of dynamic smem (K2: 0 bytes -> illegal address)
__global__ void probe_k(volatile int* busy, volatile int* stop, volatile u64* wstart, u64* rec, u64* tr, int trn, int* trclaim) {
  extern __shared__ unsigned char s_[];
  if (threadIdx.x) return;
  s_[0] = 0;
  const bool dotr = trn > 0 && atomicCAS(trclaim, 0, 1) == 0;
  u64 bdc = 0, bdg = 0, idc = 0, idg = 0, pc = 0, pg = 0, last = 0; int pb = -1, nt = 0;
  while (!*stop) {
    const u64 g = gt(), c = clock64(); const int b = *busy;
    if (g - last >= 2000) {
      const u64 w = *wstart;
      if (w && g >= w && pb == b) { if (b) { bdc += c - pc; bdg += g - pg; } else { idc += c - pc; idg += g - pg; } }
      if (dotr && w && g >= w && nt < trn) { tr[2 * nt] = g | ((u64)b << 63); tr[2 * nt + 1] = c; nt++; }
      pc = c; pg = g; pb = b; last = g;
    }
  }
  u64* r = rec + (u64)blockIdx.x * PREC;
  r[0] = smid(); r[1] = bdc; r[2] = bdg; r[3] = idc; r[4] = idg; r[5] = dotr ? (u64)nt : 0;
}

// ---------------- NVML sampler (1 ms): power, SM clock, reasons, temperature
struct Sample { double t; unsigned mhz, mw, temp; unsigned long long reasons; unsigned memmhz; };   // memmhz: NVML_CLOCK_MEM (HBM clock)
struct Nvml {
  nvmlDevice_t d{}; std::vector<Sample> s; std::mutex mu; std::atomic<bool> run{true}; std::thread th;
  static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
  void start(nvmlDevice_t dev, int period_us = 1000) {
    d = dev; th = std::thread([this, period_us] {
      while (run) { Sample x{}; x.t = now();
        nvmlDeviceGetClockInfo(d, NVML_CLOCK_SM, &x.mhz); nvmlDeviceGetClockInfo(d, NVML_CLOCK_MEM, &x.memmhz); nvmlDeviceGetCurrentClocksEventReasons(d, &x.reasons);
        nvmlDeviceGetPowerUsage(d, &x.mw); nvmlDeviceGetTemperature(d, NVML_TEMPERATURE_GPU, &x.temp);
        { std::lock_guard<std::mutex> l(mu); s.push_back(x); if (s.size() > 400000) s.erase(s.begin(), s.begin() + 200000); }
        std::this_thread::sleep_for(std::chrono::microseconds(period_us)); } });
  }
  void stop() { run = false; if (th.joinable()) th.join(); }
  void clear() { std::lock_guard<std::mutex> l(mu); s.clear(); }
  u64 energy_mj() { unsigned long long e = 0; nvmlDeviceGetTotalEnergyConsumption(d, &e); return e; }
  // summary over host time [a,b]
  struct Sum { double mhz_avg = 0, mhz_min = 0, mhz_max = 0, w_avg = 0, w_max = 0, temp = 0, share4 = 0; unsigned long long rsn_or = 0; int n = 0; };
  Sum summary(double a, double b) {
    std::lock_guard<std::mutex> l(mu); Sum r; r.mhz_min = 1e9; int n4 = 0;
    for (auto& x : s) if (x.t >= a && x.t <= b) { r.n++; r.mhz_avg += x.mhz; r.mhz_min = std::min(r.mhz_min, (double)x.mhz); r.mhz_max = std::max(r.mhz_max, (double)x.mhz);
      r.w_avg += x.mw * 1e-3; r.w_max = std::max(r.w_max, x.mw * 1e-3); r.temp += x.temp; r.rsn_or |= x.reasons; n4 += (x.reasons & 0x4) ? 1 : 0; }
    if (r.n) { r.mhz_avg /= r.n; r.w_avg /= r.n; r.temp /= r.n; r.share4 = (double)n4 / r.n; } else r.mhz_min = 0;
    return r;
  }
};

// ---------------- device / domains / green contexts
struct Dev { int nsm = 0; char bus[64]; nvmlDevice_t nd; CUdevice cu; CUdevResource full; std::vector<int> dom_of; std::vector<std::vector<int>> doms; char variant = 0; };
inline Dev init_dev() {
  Dev D; CK(cudaSetDevice(0)); CK(cudaSetDeviceFlags(cudaDeviceMapHost)); CK(cudaFree(0));
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0)); D.nsm = p.multiProcessorCount;
  CK(cudaDeviceGetPCIBusId(D.bus, sizeof D.bus, 0)); NK(nvmlInit_v2()); NK(nvmlDeviceGetHandleByPciBusId_v2(D.bus, &D.nd));
  CU(cuDeviceGet(&D.cu, 0)); CU(cuDeviceGetDevResource(D.cu, &D.full, CU_DEV_RESOURCE_TYPE_SM));
  fprintf(stderr, "# %s SMs=%d bus=%s\n", p.name, D.nsm, D.bus);
  // 8 clock domains (MMA SMs slow their whole domain). Two map variants, measured per board in job 24646 (analysis/clock_domains.py):
  //   A (boards 9D, C3).  B (boards 1B, 52, 61, D1, DF): SMs 144-145 in D3, 146-147 in D4.
  // The table is chosen by PCI bus; an unknown bus is an error (no default). Jobs before set cdx used A on every board.
  static const std::vector<std::vector<int>> DOMS_A = {
    {0, 1, 16, 17, 32, 33, 48, 49, 64, 65, 142, 143, 144, 145, 146, 147},
    {2, 3, 18, 19, 34, 35, 50, 51, 66, 67, 80, 81, 94, 95, 108, 109, 122, 123},
    {4, 5, 20, 21, 36, 37, 52, 53, 68, 69, 82, 83, 96, 97, 110, 111, 124, 125},
    {6, 7, 22, 23, 38, 39, 54, 55, 70, 71, 84, 85, 98, 99, 112, 113, 126, 127},
    {8, 9, 24, 25, 40, 41, 56, 57, 72, 73, 86, 87, 100, 101, 114, 115, 128, 129},
    {10, 11, 26, 27, 42, 43, 58, 59, 74, 75, 88, 89, 102, 103, 116, 117, 130, 131, 136, 137},
    {12, 13, 28, 29, 44, 45, 60, 61, 76, 77, 90, 91, 104, 105, 118, 119, 132, 133, 138, 139},
    {14, 15, 30, 31, 46, 47, 62, 63, 78, 79, 92, 93, 106, 107, 120, 121, 134, 135, 140, 141}};
  static const std::vector<std::vector<int>> DOMS_B = {
    {0, 1, 16, 17, 32, 33, 48, 49, 64, 65, 142, 143},
    {2, 3, 18, 19, 34, 35, 50, 51, 66, 67, 80, 81, 94, 95, 108, 109, 122, 123},
    {4, 5, 20, 21, 36, 37, 52, 53, 68, 69, 82, 83, 96, 97, 110, 111, 124, 125},
    {6, 7, 22, 23, 38, 39, 54, 55, 70, 71, 84, 85, 98, 99, 112, 113, 126, 127, 144, 145},
    {8, 9, 24, 25, 40, 41, 56, 57, 72, 73, 86, 87, 100, 101, 114, 115, 128, 129, 146, 147},
    {10, 11, 26, 27, 42, 43, 58, 59, 74, 75, 88, 89, 102, 103, 116, 117, 130, 131, 136, 137},
    {12, 13, 28, 29, 44, 45, 60, 61, 76, 77, 90, 91, 104, 105, 118, 119, 132, 133, 138, 139},
    {14, 15, 30, 31, 46, 47, 62, 63, 78, 79, 92, 93, 106, 107, 120, 121, 134, 135, 140, 141}};
  {
    // bus string looks like 0000:1B:00.0; the board id is the 2 hex digits after the first ':'
    std::string b(D.bus); const size_t c = b.find(':'); std::string id = c == std::string::npos ? "" : b.substr(c + 1, 2);
    for (auto& ch : id) ch = (char)toupper(ch);
    static const std::set<std::string> VA = {"9D", "C3"}, VB = {"1B", "52", "61", "D1", "DF"};
    // LM_DOMS=A|B selects the table for a board that is not in VA/VB (host only; set it only after a dom2 run on that board).
    const char* ov = getenv("LM_DOMS");
    if (VA.count(id)) D.variant = 'A'; else if (VB.count(id)) D.variant = 'B';
    else if (ov && (ov[0] == 'A' || ov[0] == 'B') && !ov[1]) { D.variant = ov[0]; fprintf(stderr, "# bus=%s not in the table: LM_DOMS=%s\n", D.bus, ov); }
    else { fprintf(stderr, "unknown board bus=%s: no clock-domain map (add it to DOMS_A/DOMS_B in common.cuh, or set LM_DOMS=A|B)\n", D.bus); exit(1); }
  }
  D.doms = D.variant == 'A' ? DOMS_A : DOMS_B;
  D.dom_of.assign(256, -1); for (size_t d = 0; d < D.doms.size(); d++) for (int x : D.doms[d]) D.dom_of[x] = (int)d;
  fprintf(stderr, "# clock-domain map variant %c\n", D.variant);
  return D;
}
// Partition A = `want` SMs (rounded by the driver to its granularity), B = the rest. nA==nsm -> no B.
struct Part { int nA = 0, nB = 0; cudaStream_t sA = nullptr, sA2 = nullptr, sB = nullptr; std::vector<int> smA, smB; };
inline Part make_part(Dev& D, int want) {
  Part P; static int* d_out = nullptr; if (!d_out) CK(cudaMalloc(&d_out, 4096 * 4));
  CK(cudaFuncSetAttribute(smid_k, cudaFuncAttributeMaxDynamicSharedMemorySize, PROBE_SMEM));
  auto mk = [&](CUdevResource* r, cudaStream_t* s, cudaStream_t* s2) {
    CUdevResourceDesc dd; CU(cuDevResourceGenerateDesc(&dd, r, 1)); CUgreenCtx g; CU(cuGreenCtxCreate(&g, dd, D.cu, CU_GREEN_CTX_DEFAULT_STREAM));
    CUstream a; CU(cuGreenCtxStreamCreate(&a, g, CU_STREAM_NON_BLOCKING, 0)); *s = (cudaStream_t)a;
    if (s2) { CUstream b; CU(cuGreenCtxStreamCreate(&b, g, CU_STREAM_NON_BLOCKING, 0)); *s2 = (cudaStream_t)b; } };
  if (want >= D.nsm) { CUdevResource a = D.full; mk(&a, &P.sA, &P.sA2); P.nA = D.nsm; }
  else { CUdevResource a, rem; unsigned nb = 1; CU(cuDevSmResourceSplitByCount(&a, &nb, &D.full, &rem, 0, want));
    mk(&a, &P.sA, &P.sA2); mk(&rem, &P.sB, nullptr); P.nA = a.sm.smCount; P.nB = rem.sm.smCount; }
  for (int pass = 0; pass < 2; pass++) {
    cudaStream_t s = pass ? P.sB : P.sA; const int n = pass ? P.nB : P.nA; if (!n) continue; const int g = 4 * n;
    smid_k<<<g, 32, PROBE_SMEM, s>>>(d_out, 200000); CK(cudaGetLastError()); CK(cudaStreamSynchronize(s));
    std::vector<int> o(g); CK(cudaMemcpy(o.data(), d_out, g * 4, cudaMemcpyDeviceToHost));
    std::set<int> u(o.begin(), o.end()); (pass ? P.smB : P.smA).assign(u.begin(), u.end());
  }
  return P;
}

// host time <-> globaltimer offset: gt_s = host_s + off
inline double gt_offset(cudaStream_t s) {
  static u64* c = nullptr; if (!c) CK(cudaMalloc(&c, 8)); std::vector<double> o;
  for (int i = 0; i < 5; i++) { double h0 = Nvml::now(); mark_k<<<1, 1, 0, s>>>(c, 0, nullptr, 0); CK(cudaStreamSynchronize(s)); double h1 = Nvml::now();
    u64 g; CK(cudaMemcpy(&g, c, 8, cudaMemcpyDeviceToHost)); o.push_back(g * 1e-9 - 0.5 * (h0 + h1)); }
  std::sort(o.begin(), o.end()); return o[2];
}

// ---------------- config line parsing: key=val tokens
struct Cfg {
  std::map<std::string, std::string> m;
  explicit Cfg(const std::string& line) { std::istringstream is(line); std::string t; while (is >> t) { auto e = t.find('='); if (e != std::string::npos) m[t.substr(0, e)] = t.substr(e + 1); } }
  double d(const char* k, double def) const { auto i = m.find(k); return i == m.end() ? def : atof(i->second.c_str()); }
  std::string s(const char* k, const char* def) const { auto i = m.find(k); return i == m.end() ? def : i->second; }
};

// zero-reference validity: never 0x4, power below 950 W
inline bool valid_zero(const Nvml::Sum& z) { return z.share4 == 0 && z.w_max < 950.0; }
// Stronger form (K3 finding 2026-11-19): NVML 1 ms samples can read < 950 W while the energy-counter mean is > 950 W
// (fp8 I=256 zero: max 925-930 W, energy mean 954-959 W). Use this one whenever a window energy mean exists.
inline bool valid_zero(const Nvml::Sum& z, double energy_mean_w) { return valid_zero(z) && energy_mean_w < 950.0; }

}  // namespace cap
