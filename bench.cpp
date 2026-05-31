// AVX2 + FMA peak-FLOPS benchmark for Intel Core i7-8565U (Whiskey Lake).
//
// Strategy:
//   - 256-bit AVX2 (8 fp32 lanes) FMA instructions: each FMA = 2 FLOPs.
//   - kAccs independent accumulator chains per thread to hide FMA latency.
//     Skylake/Whiskey Lake: FMA latency = 4 cycles, throughput = 2/cycle
//     across ports 0 and 1. Need >= 2*4 = 8 independent chains; using 12
//     gives headroom and still fits in 16 YMM registers (2 used for the
//     mul/add constants).
//   - OpenMP across all hardware threads.
//   - Input comes from argv (seed + iteration count) so the compiler cannot
//     fold the loop. Sum is printed at the end so the loop cannot be DCE'd.

#include <immintrin.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <omp.h>

static constexpr int kAccs = 12;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <iters_per_thread> <seed>\n", argv[0]);
        return 1;
    }
    const long long iters = std::atoll(argv[1]);
    const float      seed = std::atof(argv[2]);

    const int nthreads = omp_get_max_threads();

    // 64-byte stride per thread to avoid false sharing on the result sinks.
    alignas(64) double sinks[64 * 8] = {0};

    auto t0 = std::chrono::steady_clock::now();

    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();

        __m256 a[kAccs];
        for (int i = 0; i < kAccs; ++i) {
            a[i] = _mm256_set1_ps(seed + 1e-3f * tid + 1e-4f * i);
        }
        const __m256 m = _mm256_set1_ps(1.0000001f);
        const __m256 c = _mm256_set1_ps(1e-7f);

        for (long long it = 0; it < iters; ++it) {
            a[0]  = _mm256_fmadd_ps(a[0],  m, c);
            a[1]  = _mm256_fmadd_ps(a[1],  m, c);
            a[2]  = _mm256_fmadd_ps(a[2],  m, c);
            a[3]  = _mm256_fmadd_ps(a[3],  m, c);
            a[4]  = _mm256_fmadd_ps(a[4],  m, c);
            a[5]  = _mm256_fmadd_ps(a[5],  m, c);
            a[6]  = _mm256_fmadd_ps(a[6],  m, c);
            a[7]  = _mm256_fmadd_ps(a[7],  m, c);
            a[8]  = _mm256_fmadd_ps(a[8],  m, c);
            a[9]  = _mm256_fmadd_ps(a[9],  m, c);
            a[10] = _mm256_fmadd_ps(a[10], m, c);
            a[11] = _mm256_fmadd_ps(a[11], m, c);
        }

        __m256 s = a[0];
        for (int i = 1; i < kAccs; ++i) s = _mm256_add_ps(s, a[i]);
        alignas(32) float buf[8];
        _mm256_store_ps(buf, s);
        double t = 0;
        for (int i = 0; i < 8; ++i) t += buf[i];
        sinks[tid * 8] = t;
    }

    auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();

    double agg = 0;
    for (int t = 0; t < nthreads; ++t) agg += sinks[t * 8];

    // FLOPs = threads * iters * kAccs FMAs * 8 lanes * 2 (mul + add)
    const double flops = (double)nthreads * (double)iters * kAccs * 8.0 * 2.0;

    std::printf("threads      : %d\n", nthreads);
    std::printf("iters/thread : %lld\n", iters);
    std::printf("FMAs/iter    : %d  (256-bit fp32)\n", kAccs);
    std::printf("FLOPs total  : %.4e\n", flops);
    std::printf("wall time    : %.6f s\n", secs);
    std::printf("GFLOP/s      : %.2f\n", flops / secs / 1e9);
    std::printf("sink         : %g\n", agg);
    return 0;
}
