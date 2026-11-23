// host.cuh: host helpers of the ridge-point kernel (ridge.cu): the NVML sampler, device init, the config line parser and
// the zero-reference validity test. Taken from kernel/common.cuh; the device init has no clock-domain map, so the kernel runs
// on any B200. Build: make ridge.
#pragma once
#include <cuda_runtime.h>
#include <nvml.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s @%s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1);} } while (0)
#define NK(x) do { nvmlReturn_t e_ = (x); if (e_ != NVML_SUCCESS) { fprintf(stderr, "NVML %s @%s:%d: %s\n", #x, __FILE__, __LINE__, nvmlErrorString(e_)); exit(1);} } while (0)
typedef unsigned long long u64;

namespace cap {

// ---------------- NVML sampler (1 ms): power, SM clock, reasons, temperature
struct Sample { double t; unsigned mhz, mw, temp; unsigned long long reasons; };
struct Nvml {
  nvmlDevice_t d{}; std::vector<Sample> s; std::mutex mu; std::atomic<bool> run{true}; std::thread th;
  static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
  void start(nvmlDevice_t dev, int period_us = 1000) {
    d = dev; th = std::thread([this, period_us] {
      while (run) { Sample x{}; x.t = now();
        nvmlDeviceGetClockInfo(d, NVML_CLOCK_SM, &x.mhz); nvmlDeviceGetCurrentClocksEventReasons(d, &x.reasons);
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

// ---------------- device
struct Dev { int nsm = 0; char bus[64]; nvmlDevice_t nd; };
inline Dev init_dev() {
  Dev D; CK(cudaSetDevice(0)); CK(cudaSetDeviceFlags(cudaDeviceMapHost)); CK(cudaFree(0));
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0)); D.nsm = p.multiProcessorCount;
  CK(cudaDeviceGetPCIBusId(D.bus, sizeof D.bus, 0)); NK(nvmlInit_v2()); NK(nvmlDeviceGetHandleByPciBusId_v2(D.bus, &D.nd));
  fprintf(stderr, "# %s SMs=%d bus=%s\n", p.name, D.nsm, D.bus);
  return D;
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

}  // namespace cap
