// Standalone driver/timing harness for the AVX2 cp solution.
// Allocates a deterministic random input of size (ny, nx), calls correlate(),
// measures wall time, computes the FLOP count for the main kernel, and prints
// GFLOP/s and a result checksum (so the compiler cannot optimize the call away).

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

void correlate(int ny, int nx, const float *data, float *result);

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s ny nx\n", argv[0]);
        return 1;
    }
    const int ny = std::atoi(argv[1]);
    const int nx = std::atoi(argv[2]);

    std::vector<float> data(static_cast<size_t>(ny) * nx);
    std::vector<float> result(static_cast<size_t>(ny) * ny, 0.0f);

    // Deterministic LCG fill — input depends on argv via ny/nx, so the
    // compiler cannot precompute the result.
    std::uint64_t s = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(ny) * 1315423911u + nx);
    for (size_t i = 0; i < data.size(); ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        data[i] = static_cast<float>((s >> 40) & 0xFFFF) / 65535.0f;
    }

    auto t0 = std::chrono::steady_clock::now();
    correlate(ny, nx, data.data(), result.data());
    auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();

    // FLOPs in the main 8x8 blocked kernel:
    // For ii in {npad-8, npad-16, ..., 0}, for jj in [0, ii+7] step 8.
    // Per (ii, jj) block: nxv inner iters x (64 fma ops) x (8 lanes) x 2 (mul+add).
    const int nxv  = (nx + 7) / 8;
    const int npad = ((ny + 7) / 8) * 8;
    const long long nblocks_i = npad / 8;
    long long nblocks = 0;
    for (long long bi = 0; bi < nblocks_i; ++bi) {
        long long ii = (nblocks_i - 1 - bi) * 8;
        long long jj_max = std::min<long long>(ii + 7, npad - 1);
        nblocks += (jj_max / 8) + 1;
    }
    const long long flops_per_block =
        static_cast<long long>(nxv) * 64 * 8 * 2;
    const long long flops_main = nblocks * flops_per_block;

    // Tiny extra work in the first two loops: ny*nx mul/adds for mean, plus
    // ~3*ny*nx for normalization. Negligible vs. the main O(ny^2*nx) kernel.
    const long long flops_pre = 4LL * ny * nx;
    const long long flops_total = flops_main + flops_pre;

    // Checksum so the call can't be DCE'd.
    double checksum = 0.0;
    for (int j = 0; j < ny; ++j)
        for (int i = j; i < ny; ++i)
            checksum += result[i + j * ny];

    std::printf("ny x nx       : %d x %d\n", ny, nx);
    std::printf("npad, nxv     : %d, %d\n", npad, nxv);
    std::printf("FLOPs (main)  : %.4e\n", static_cast<double>(flops_main));
    std::printf("FLOPs (total) : %.4e\n", static_cast<double>(flops_total));
    std::printf("wall time     : %.6f s\n", secs);
    std::printf("GFLOP/s       : %.2f  (main kernel only)\n",
                static_cast<double>(flops_main) / secs / 1e9);
    std::printf("checksum      : %.6f\n", checksum);
    return 0;
}
