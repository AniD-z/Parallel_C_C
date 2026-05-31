// AVX2 (256-bit) port of the cp3b solution.
//
// Original (CP/cp3b/cp.cc) used 512-bit GCC vector types, which require
// AVX-512. The i7-8565U does not have AVX-512, so we change to 256-bit
// (8×fp32) vectors and update the loop bounds and final reduction
// accordingly.
//
// Diff vs cp3b:
//   - vector_size: 16*sizeof(float)  ->  8*sizeof(float)
//   - nxv:         (nx + 15) / 16    ->  (nx + 7) / 8
//   - reduction:   s[0..15]          ->  s[0..7]
// The 8x8 blocking with 64 accumulators is left unchanged. With only
// 16 YMM registers (vs. 32 ZMM on AVX-512) the compiler will spill some
// accumulators to the stack, but they stay hot in L1d.

#include <cmath>
#include <vector>

typedef float f32_t __attribute__ ((vector_size (8 * sizeof(float))));

void correlate(int ny, int nx, const float *data, float *result) {
    std::vector<float> mean(ny);
    #pragma omp parallel for
    for (int y = 0; y < ny; y++) {
        float sum = 0;
        for (int x = 0; x < nx; x++) sum += data[x + y * nx];
        mean[y] = sum / nx;
    }

    const int nxv  = (nx + 7) / 8;
    const int npad = ((ny + 7) / 8) * 8;
    std::vector<f32_t> normalized(npad * nxv, f32_t{});
    std::vector<float> norms(npad, 0.0);

    #pragma omp parallel for
    for (int y = 0; y < ny; y++) {
        float squared_sum = 0;
        for (int x = 0; x < nx; x++) {
            float v = data[x + y * nx] - mean[y];
            ((float *)&normalized[y * nxv])[x] = v;
            squared_sum += v * v;
        }
        norms[y] = std::sqrt(squared_sum);
    }

    #pragma omp parallel for schedule(dynamic)
    for (int ii = npad - 8; ii >= 0; ii -= 8) {
        for (int jj = 0; jj <= ii + 7 && jj < npad; jj += 8) {
            f32_t s00={}, s01={}, s02={}, s03={}, s04={}, s05={}, s06={}, s07={};
            f32_t s10={}, s11={}, s12={}, s13={}, s14={}, s15={}, s16={}, s17={};
            f32_t s20={}, s21={}, s22={}, s23={}, s24={}, s25={}, s26={}, s27={};
            f32_t s30={}, s31={}, s32={}, s33={}, s34={}, s35={}, s36={}, s37={};
            f32_t s40={}, s41={}, s42={}, s43={}, s44={}, s45={}, s46={}, s47={};
            f32_t s50={}, s51={}, s52={}, s53={}, s54={}, s55={}, s56={}, s57={};
            f32_t s60={}, s61={}, s62={}, s63={}, s64={}, s65={}, s66={}, s67={};
            f32_t s70={}, s71={}, s72={}, s73={}, s74={}, s75={}, s76={}, s77={};

            for (int kv = 0; kv < nxv; kv++) {
                auto a0 = normalized[(ii+0)*nxv + kv];
                auto a1 = normalized[(ii+1)*nxv + kv];
                auto a2 = normalized[(ii+2)*nxv + kv];
                auto a3 = normalized[(ii+3)*nxv + kv];
                auto a4 = normalized[(ii+4)*nxv + kv];
                auto a5 = normalized[(ii+5)*nxv + kv];
                auto a6 = normalized[(ii+6)*nxv + kv];
                auto a7 = normalized[(ii+7)*nxv + kv];

                auto b0 = normalized[(jj+0)*nxv + kv];
                auto b1 = normalized[(jj+1)*nxv + kv];
                auto b2 = normalized[(jj+2)*nxv + kv];
                auto b3 = normalized[(jj+3)*nxv + kv];
                auto b4 = normalized[(jj+4)*nxv + kv];
                auto b5 = normalized[(jj+5)*nxv + kv];
                auto b6 = normalized[(jj+6)*nxv + kv];
                auto b7 = normalized[(jj+7)*nxv + kv];

                s00 += a0*b0; s01 += a0*b1; s02 += a0*b2; s03 += a0*b3; s04 += a0*b4; s05 += a0*b5; s06 += a0*b6; s07 += a0*b7;
                s10 += a1*b0; s11 += a1*b1; s12 += a1*b2; s13 += a1*b3; s14 += a1*b4; s15 += a1*b5; s16 += a1*b6; s17 += a1*b7;
                s20 += a2*b0; s21 += a2*b1; s22 += a2*b2; s23 += a2*b3; s24 += a2*b4; s25 += a2*b5; s26 += a2*b6; s27 += a2*b7;
                s30 += a3*b0; s31 += a3*b1; s32 += a3*b2; s33 += a3*b3; s34 += a3*b4; s35 += a3*b5; s36 += a3*b6; s37 += a3*b7;
                s40 += a4*b0; s41 += a4*b1; s42 += a4*b2; s43 += a4*b3; s44 += a4*b4; s45 += a4*b5; s46 += a4*b6; s47 += a4*b7;
                s50 += a5*b0; s51 += a5*b1; s52 += a5*b2; s53 += a5*b3; s54 += a5*b4; s55 += a5*b5; s56 += a5*b6; s57 += a5*b7;
                s60 += a6*b0; s61 += a6*b1; s62 += a6*b2; s63 += a6*b3; s64 += a6*b4; s65 += a6*b5; s66 += a6*b6; s67 += a6*b7;
                s70 += a7*b0; s71 += a7*b1; s72 += a7*b2; s73 += a7*b3; s74 += a7*b4; s75 += a7*b5; s76 += a7*b6; s77 += a7*b7;
            }

            auto store = [&](int i, int j, f32_t s) {
                if (j <= i && i < ny && j < ny)
                    result[i + j*ny] =
                        (s[0]+s[1]+s[2]+s[3]+s[4]+s[5]+s[6]+s[7]) / (norms[i]*norms[j]);
            };

            store(ii+0, jj+0, s00); store(ii+0, jj+1, s01); store(ii+0, jj+2, s02); store(ii+0, jj+3, s03); store(ii+0, jj+4, s04); store(ii+0, jj+5, s05); store(ii+0, jj+6, s06); store(ii+0, jj+7, s07);
            store(ii+1, jj+0, s10); store(ii+1, jj+1, s11); store(ii+1, jj+2, s12); store(ii+1, jj+3, s13); store(ii+1, jj+4, s14); store(ii+1, jj+5, s15); store(ii+1, jj+6, s16); store(ii+1, jj+7, s17);
            store(ii+2, jj+0, s20); store(ii+2, jj+1, s21); store(ii+2, jj+2, s22); store(ii+2, jj+3, s23); store(ii+2, jj+4, s24); store(ii+2, jj+5, s25); store(ii+2, jj+6, s26); store(ii+2, jj+7, s27);
            store(ii+3, jj+0, s30); store(ii+3, jj+1, s31); store(ii+3, jj+2, s32); store(ii+3, jj+3, s33); store(ii+3, jj+4, s34); store(ii+3, jj+5, s35); store(ii+3, jj+6, s36); store(ii+3, jj+7, s37);
            store(ii+4, jj+0, s40); store(ii+4, jj+1, s41); store(ii+4, jj+2, s42); store(ii+4, jj+3, s43); store(ii+4, jj+4, s44); store(ii+4, jj+5, s45); store(ii+4, jj+6, s46); store(ii+4, jj+7, s47);
            store(ii+5, jj+0, s50); store(ii+5, jj+1, s51); store(ii+5, jj+2, s52); store(ii+5, jj+3, s53); store(ii+5, jj+4, s54); store(ii+5, jj+5, s55); store(ii+5, jj+6, s56); store(ii+5, jj+7, s57);
            store(ii+6, jj+0, s60); store(ii+6, jj+1, s61); store(ii+6, jj+2, s62); store(ii+6, jj+3, s63); store(ii+6, jj+4, s64); store(ii+6, jj+5, s65); store(ii+6, jj+6, s66); store(ii+6, jj+7, s67);
            store(ii+7, jj+0, s70); store(ii+7, jj+1, s71); store(ii+7, jj+2, s72); store(ii+7, jj+3, s73); store(ii+7, jj+4, s74); store(ii+7, jj+5, s75); store(ii+7, jj+6, s76); store(ii+7, jj+7, s77);
        }
    }
}
