// flint_quant_decode.hpp - cleanroom scalar decoders for the quantized GGUF formats Flint reads.
//
// One definition of each block's bits -> float32 layout, compiled both for the CPU reference lane
// and for the CUDA / host-emulation GPU kernels (FLINT_HD). The codebooks live in
// flint_quant_tables.hpp, generated from terminal/tools/format_tables/ (format data, not code).
// Decoding writes `block` floats from one packed block; the caller checks the row width, the byte
// bounds and the tensor metadata before calling. All arithmetic is plain float32 in the order of
// the format's scalar definition so both lanes agree to within a few ULP.

#pragma once

#include <cstdint>
#include <cstring>

#include "flint_math.hpp"          // FLINT_HD
#include "flint_quant_tables.hpp"  // flint::tables::*

namespace flint {
namespace quant {

// The table-reading decoders are needed on the host in the C++ reference build and on the device
// in the CUDA build; in a CUDA translation unit they are device-only so that __device__ codebooks
// are never referenced from a host function.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define FLINT_QUANT_DEV __device__
#else
#define FLINT_QUANT_DEV
#endif

FLINT_HD inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t man = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            int e = -1;
            uint32_t m = man;
            do {
                ++e;
                m <<= 1;
            } while ((m & 0x400u) == 0);
            bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 0x1f) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    FLINT_MEMCPY(&f, &bits, sizeof(f));
    return f;
}

FLINT_HD inline float bf16_to_fp32(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f;
    FLINT_MEMCPY(&f, &bits, sizeof(f));
    return f;
}

FLINT_HD inline uint16_t u16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

FLINT_HD inline uint32_t u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

FLINT_HD inline float f16(const uint8_t* p) { return fp16_to_fp32(u16(p)); }

FLINT_QUANT_DEV inline int8_t grid_iq1s(uint32_t entry, uint32_t j) {
    return static_cast<int8_t>((tables::iq1s_grid[entry] >> (8 * j)) & 0xffu);
}
FLINT_QUANT_DEV inline float grid_u8(const uint64_t* table, uint32_t entry, uint32_t j) {
    return static_cast<float>((table[entry] >> (8 * j)) & 0xffu);
}
FLINT_QUANT_DEV inline float grid_u8_4(const uint32_t* table, uint32_t entry, uint32_t j) {
    return static_cast<float>((table[entry] >> (8 * j)) & 0xffu);
}
// 7-bit sign index: bit 7 of ksigns_iq2xs[v] is the parity of v; bit j is the sign of value j.
FLINT_QUANT_DEV inline float sign_iq(uint32_t idx7, uint32_t j) {
    return ((tables::ksigns_iq2xs[idx7] >> j) & 1u) ? -1.0f : 1.0f;
}
FLINT_QUANT_DEV inline float sign_bit(uint8_t byte, uint32_t j) {
    return ((byte >> j) & 1u) ? -1.0f : 1.0f;
}

// 6-bit scale and min of one of the 8 sub-blocks of Q4_K / Q5_K.
FLINT_QUANT_DEV inline void scale_min_k4(int j, const uint8_t* q, uint32_t& d, uint32_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 15u) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// ---- one block per format --------------------------------------------------------------------------

FLINT_QUANT_DEV inline void decode_q8_0(const uint8_t* b, float* out) {
    const float d = f16(b);
    const int8_t* q = reinterpret_cast<const int8_t*>(b + 2);
    for (uint32_t i = 0; i < 32; ++i) out[i] = static_cast<float>(q[i]) * d;
}

FLINT_QUANT_DEV inline void decode_q4_0(const uint8_t* b, float* out) {
    const float d = f16(b);
    for (uint32_t i = 0; i < 16; ++i) {
        out[i] = (static_cast<float>(b[2 + i] & 0x0fu) - 8.0f) * d;
        out[i + 16] = (static_cast<float>(b[2 + i] >> 4) - 8.0f) * d;
    }
}

FLINT_QUANT_DEV inline void decode_q4_1(const uint8_t* b, float* out) {
    const float d = f16(b);
    const float mn = f16(b + 2);
    for (uint32_t i = 0; i < 16; ++i) {
        out[i] = static_cast<float>(b[4 + i] & 0x0fu) * d + mn;
        out[i + 16] = static_cast<float>(b[4 + i] >> 4) * d + mn;
    }
}

// Q5_0: fp16 scale, uint32 high bits, 16 bytes of nibbles, value = (nibble | highbit<<4) - 16 times d.
FLINT_QUANT_DEV inline void decode_q5_0(const uint8_t* b, float* out) {
    const float d = f16(b);
    const uint32_t qh = u32(b + 2);
    for (uint32_t i = 0; i < 16; ++i) {
        const uint32_t q0 = (b[6 + i] & 0x0fu) | (((qh >> i) & 1u) << 4);
        const uint32_t q1 = (b[6 + i] >> 4) | (((qh >> (16 + i)) & 1u) << 4);
        out[i] = (static_cast<float>(q0) - 16.0f) * d;
        out[i + 16] = (static_cast<float>(q1) - 16.0f) * d;
    }
}

// Q5_1: fp16 scale, fp16 min, uint32 high bits, 16 bytes of nibbles, value = (nibble | highbit<<4) * d + min.
FLINT_QUANT_DEV inline void decode_q5_1(const uint8_t* b, float* out) {
    const float d = f16(b);
    const float mn = f16(b + 2);
    const uint32_t qh = u32(b + 4);
    for (uint32_t i = 0; i < 16; ++i) {
        const uint32_t q0 = (b[8 + i] & 0x0fu) | (((qh >> i) & 1u) << 4);
        const uint32_t q1 = (b[8 + i] >> 4) | (((qh >> (16 + i)) & 1u) << 4);
        out[i] = static_cast<float>(q0) * d + mn;
        out[i + 16] = static_cast<float>(q1) * d + mn;
    }
}

// Q8_K: fp32 scale, 256 int8 values, 16 uint16 block sums (used only by callers that need partial dots).
FLINT_QUANT_DEV inline void decode_q8_k(const uint8_t* b, float* out) {
    float d;
    FLINT_MEMCPY(&d, b, sizeof(d));
    const int8_t* q = reinterpret_cast<const int8_t*>(b + 4);
    for (uint32_t i = 0; i < 256; ++i) out[i] = static_cast<float>(q[i]) * d;
}

// Q2_K: 16 sub-blocks of 16 values, scale/min nibbles in bytes 0..15, 2-bit codes in bytes 16..79.
FLINT_QUANT_DEV inline void decode_q2_k(const uint8_t* b, float* out) {
    const float d = f16(b + 80);
    const float dmin = f16(b + 82);
    const uint8_t* qs = b + 16;
    for (uint32_t t = 0; t < 16; ++t) {
        const float dl = d * static_cast<float>(b[t] & 0x0fu);
        const float ml = dmin * static_cast<float>(b[t] >> 4);
        const uint32_t shift = 2u * ((t & 7u) >> 1);
        const uint32_t base = 32u * (t >> 3) + 16u * (t & 1u);
        for (uint32_t i = 0; i < 16; ++i) {
            out[16 * t + i] = dl * static_cast<float>((qs[base + i] >> shift) & 3u) - ml;
        }
    }
}

// Q3_K: hmask[32], qs[64], scales[12], fp16 d at 108; 16 groups of 16 values.
FLINT_QUANT_DEV inline void decode_q3_k(const uint8_t* b, float* out) {
    const uint8_t* hmask = b;
    const uint8_t* qs = b + 32;
    const uint8_t* sc = b + 96;
    const float d = f16(b + 108);
    int u[16];
    for (int t = 0; t < 16; ++t) {
        const int low4 = (t < 8) ? (sc[t] & 15) : (sc[t - 8] >> 4);
        const int high2 = (sc[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
        u[t] = low4 + 16 * high2;
    }
    for (int h = 0; h < 2; ++h) {
        for (int s = 0; s < 4; ++s) {
            for (int l = 0; l < 32; ++l) {
                const int e = 128 * h + 32 * s + l;
                const int lo = (qs[32 * h + l] >> (2 * s)) & 3;
                const int hb = (hmask[l] >> (4 * h + s)) & 1;
                const int q = hb ? lo : lo - 4;
                const float dl = d * static_cast<float>(u[e >> 4] - 32);
                out[e] = dl * static_cast<float>(q);
            }
        }
    }
}

// Q4_K: d, dmin, scales[12], qs[128]; 8 sub-blocks of 32 values.
FLINT_QUANT_DEV inline void decode_q4_k(const uint8_t* b, float* out) {
    const float d = f16(b);
    const float dmin = f16(b + 2);
    const uint8_t* sc = b + 4;
    const uint8_t* qs = b + 16;
    for (int g = 0; g < 4; ++g) {
        uint32_t s0, m0, s1, m1;
        scale_min_k4(2 * g, sc, s0, m0);
        scale_min_k4(2 * g + 1, sc, s1, m1);
        const float d0 = d * static_cast<float>(s0), n0 = dmin * static_cast<float>(m0);
        const float d1 = d * static_cast<float>(s1), n1 = dmin * static_cast<float>(m1);
        for (int l = 0; l < 32; ++l) {
            const uint8_t byte = qs[32 * g + l];
            out[64 * g + l] = d0 * static_cast<float>(byte & 15u) - n0;
            out[64 * g + 32 + l] = d1 * static_cast<float>(byte >> 4) - n1;
        }
    }
}

// Q5_K: d, dmin, scales[12], qh[32], qs[128]; 8 sub-blocks of 32 values.
FLINT_QUANT_DEV inline void decode_q5_k(const uint8_t* b, float* out) {
    const float d = f16(b);
    const float dmin = f16(b + 2);
    const uint8_t* sc = b + 4;
    const uint8_t* qh = b + 16;
    const uint8_t* qs = b + 48;
    for (int g = 0; g < 4; ++g) {
        uint32_t s0, m0, s1, m1;
        scale_min_k4(2 * g, sc, s0, m0);
        scale_min_k4(2 * g + 1, sc, s1, m1);
        const float d0 = d * static_cast<float>(s0), n0 = dmin * static_cast<float>(m0);
        const float d1 = d * static_cast<float>(s1), n1 = dmin * static_cast<float>(m1);
        for (int l = 0; l < 32; ++l) {
            const uint8_t byte = qs[32 * g + l];
            const int q0 = (byte & 15u) | (((qh[l] >> (2 * g)) & 1u) << 4);
            const int q1 = (byte >> 4) | (((qh[l] >> (2 * g + 1)) & 1u) << 4);
            out[64 * g + l] = d0 * static_cast<float>(q0) - n0;
            out[64 * g + 32 + l] = d1 * static_cast<float>(q1) - n1;
        }
    }
}

// Q6_K: ql[128], qh[64], int8 scales[16], fp16 d at 208; 16 sub-blocks of 16 values.
FLINT_QUANT_DEV inline void decode_q6_k(const uint8_t* b, float* out) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
    const float d = f16(b + 208);
    for (int n = 0; n < 2; ++n) {
        for (int l = 0; l < 32; ++l) {
            const int a = ql[64 * n + l];
            const int c = ql[64 * n + 32 + l];
            const int h = qh[32 * n + l];
            const int s = 8 * n + (l >> 4);
            out[128 * n + l] = d * static_cast<float>(sc[s]) * static_cast<float>(((a & 15) | ((h & 3) << 4)) - 32);
            out[128 * n + 32 + l] = d * static_cast<float>(sc[s + 2]) * static_cast<float>(((c & 15) | (((h >> 2) & 3) << 4)) - 32);
            out[128 * n + 64 + l] = d * static_cast<float>(sc[s + 4]) * static_cast<float>(((a >> 4) | (((h >> 4) & 3) << 4)) - 32);
            out[128 * n + 96 + l] = d * static_cast<float>(sc[s + 6]) * static_cast<float>(((c >> 4) | (((h >> 6) & 3) << 4)) - 32);
        }
    }
}

// IQ2_XXS: fp16 d; 8 groups of 32 values, each with two u32 words (4 grid indices and 4 sign indices).
FLINT_QUANT_DEV inline void decode_iq2_xxs(const uint8_t* b, float* out) {
    const float d = f16(b);
    for (uint32_t g = 0; g < 8; ++g) {
        const uint32_t w0 = u32(b + 2 + 8 * g);
        const uint32_t w1 = u32(b + 6 + 8 * g);
        const float db = d * (0.5f + static_cast<float>(w1 >> 28)) * 0.25f;
        for (uint32_t c = 0; c < 4; ++c) {
            const uint32_t gi = (w0 >> (8 * c)) & 0xffu;
            const uint32_t si = (w1 >> (7 * c)) & 0x7fu;
            for (uint32_t j = 0; j < 8; ++j) {
                out[32 * g + 8 * c + j] = db * grid_u8(tables::iq2xxs_grid, gi, j) * sign_iq(si, j);
            }
        }
    }
}

// IQ2_XS: fp16 d; 32 u16 codes (grid index in 9 bits, sign index in 7 bits), 8 scale nibbles.
FLINT_QUANT_DEV inline void decode_iq2_xs(const uint8_t* b, float* out) {
    const float d = f16(b);
    for (uint32_t g = 0; g < 16; ++g) {
        const uint32_t s = (b[66 + (g >> 1)] >> (4 * (g & 1u))) & 0x0fu;
        const float db = d * (0.5f + static_cast<float>(s)) * 0.25f;
        for (uint32_t c = 0; c < 2; ++c) {
            const uint32_t q = u16(b + 2 + 2 * (2 * g + c));
            const uint32_t gi = q & 0x1ffu;
            const uint32_t si = q >> 9;
            for (uint32_t j = 0; j < 8; ++j) {
                out[16 * g + 8 * c + j] = db * grid_u8(tables::iq2xs_grid, gi, j) * sign_iq(si, j);
            }
        }
    }
}

// IQ2_S: fp16 d; 32 grid indices with 2 extra high bits, 32 sign bytes, 8 scale nibbles.
FLINT_QUANT_DEV inline void decode_iq2_s(const uint8_t* b, float* out) {
    const float d = f16(b);
    for (uint32_t g = 0; g < 16; ++g) {
        const uint32_t s = (b[74 + (g >> 1)] >> (4 * (g & 1u))) & 0x0fu;
        const float db = d * (0.5f + static_cast<float>(s)) * 0.25f;
        for (uint32_t c = 0; c < 2; ++c) {
            const uint32_t idx = 2 * g + c;
            const uint32_t gi = static_cast<uint32_t>(b[2 + idx]) |
                                (((b[66 + (idx >> 2)] >> (2 * (idx & 3u))) & 3u) << 8);
            const uint8_t sg = b[34 + idx];
            for (uint32_t j = 0; j < 8; ++j) {
                out[16 * g + 8 * c + j] = db * grid_u8(tables::iq2s_grid, gi, j) * sign_bit(sg, j);
            }
        }
    }
}

// IQ3_XXS: fp16 d; 64 grid indices (4 values each), 8 u32 words with scale and 4 sign indices.
FLINT_QUANT_DEV inline void decode_iq3_xxs(const uint8_t* b, float* out) {
    const float d = f16(b);
    for (uint32_t g = 0; g < 8; ++g) {
        const uint32_t w = u32(b + 66 + 4 * g);
        const float db = d * (0.5f + static_cast<float>(w >> 28)) * 0.5f;
        for (uint32_t c = 0; c < 4; ++c) {
            const uint32_t si = (w >> (7 * c)) & 0x7fu;
            for (uint32_t jj = 0; jj < 2; ++jj) {
                const uint32_t gi = b[2 + 8 * g + 2 * c + jj];
                for (uint32_t k = 0; k < 4; ++k) {
                    out[32 * g + 8 * c + 4 * jj + k] =
                        db * grid_u8_4(tables::iq3xxs_grid, gi, k) * sign_iq(si, 4 * jj + k);
                }
            }
        }
    }
}

// IQ3_S: fp16 d; 64 grid indices with 1 high bit, 32 sign bytes, 4 scale nibbles.
FLINT_QUANT_DEV inline void decode_iq3_s(const uint8_t* b, float* out) {
    const float d = f16(b);
    for (uint32_t g = 0; g < 8; ++g) {
        const uint32_t s = (b[106 + (g >> 1)] >> (4 * (g & 1u))) & 0x0fu;
        const float db = d * (1.0f + 2.0f * static_cast<float>(s));
        for (uint32_t c = 0; c < 4; ++c) {
            const uint8_t sg = b[74 + 4 * g + c];
            for (uint32_t jj = 0; jj < 2; ++jj) {
                const uint32_t gi = static_cast<uint32_t>(b[2 + 8 * g + 2 * c + jj]) |
                                    (((b[66 + g] >> (2 * c + jj)) & 1u) << 8);
                for (uint32_t k = 0; k < 4; ++k) {
                    out[32 * g + 8 * c + 4 * jj + k] =
                        db * grid_u8_4(tables::iq3s_grid, gi, k) * sign_bit(sg, 4 * jj + k);
                }
            }
        }
    }
}

// IQ1_S: fp16 d; 8 u16 headers (3-bit scale, 1-bit delta sign, 4x3-bit grid high bits), 32 low bytes.
FLINT_QUANT_DEV inline void decode_iq1_s(const uint8_t* b, float* out) {
    const float d = f16(b);
    for (uint32_t g = 0; g < 8; ++g) {
        const uint32_t qh = u16(b + 34 + 2 * g);
        const float dl = d * (2.0f * static_cast<float>((qh >> 12) & 7u) + 1.0f);
        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        for (uint32_t c = 0; c < 4; ++c) {
            const uint32_t gi = static_cast<uint32_t>(b[2 + 4 * g + c]) | (((qh >> (3 * c)) & 7u) << 8);
            for (uint32_t j = 0; j < 8; ++j) {
                out[32 * g + 8 * c + j] = dl * (static_cast<float>(grid_iq1s(gi, j)) + delta);
            }
        }
    }
}

// IQ1_M: 4 u16 words carry the fp16 d in their high nibbles and 4x3-bit scales each; 16 qh bytes, 32 low bytes.
FLINT_QUANT_DEV inline void decode_iq1_m(const uint8_t* b, float* out) {
    uint32_t dbits = 0;
    uint16_t sc[4];
    for (uint32_t i = 0; i < 4; ++i) {
        sc[i] = u16(b + 48 + 2 * i);
        dbits |= (sc[i] & 0xf000u) >> (12u - 4u * i);
    }
    const float d = fp16_to_fp32(static_cast<uint16_t>(dbits));
    for (uint32_t g = 0; g < 8; ++g) {
        for (uint32_t c = 0; c < 2; ++c) {
            const uint32_t s = (sc[g >> 1] >> (3 * ((g & 1u) * 2 + c))) & 7u;
            const float dl = d * (2.0f * static_cast<float>(s) + 1.0f);
            for (uint32_t jj = 0; jj < 2; ++jj) {
                const uint32_t k = 4 * g + 2 * c + jj;
                const uint32_t nib = (b[32 + (k >> 1)] >> (4 * (k & 1u))) & 0xfu;
                const uint32_t gi = static_cast<uint32_t>(b[4 * g + 2 * c + jj]) | ((nib & 7u) << 8);
                const float delta = (nib & 8u) ? -0.125f : 0.125f;
                for (uint32_t j = 0; j < 8; ++j) {
                    out[32 * g + 16 * c + 8 * jj + j] = dl * (static_cast<float>(grid_iq1s(gi, j)) + delta);
                }
            }
        }
    }
}

// IQ4_NL: fp16 d and 16 4-bit indices from the non-linear 16-value table.
FLINT_QUANT_DEV inline void decode_iq4_nl(const uint8_t* b, float* out) {
    const float d = f16(b);
    for (uint32_t i = 0; i < 16; ++i) {
        out[i] = d * static_cast<float>(tables::kvalues_iq4nl[b[2 + i] & 0x0fu]);
        out[i + 16] = d * static_cast<float>(tables::kvalues_iq4nl[b[2 + i] >> 4]);
    }
}

// IQ4_XS: fp16 d, 8 sub-block scales (6 bits each), 128 4-bit indices from the non-linear table.
FLINT_QUANT_DEV inline void decode_iq4_xs(const uint8_t* b, float* out) {
    const float d = f16(b);
    const uint16_t sh = u16(b + 2);
    const uint8_t* sl = b + 4;
    for (uint32_t ib = 0; ib < 8; ++ib) {
        const uint32_t ls = ((sl[ib >> 1] >> (4 * (ib & 1u))) & 0x0fu) | (((sh >> (2 * ib)) & 3u) << 4);
        const float dl = d * static_cast<float>(static_cast<int32_t>(ls) - 32);
        for (uint32_t j = 0; j < 16; ++j) {
            const uint8_t byte = b[8 + 16 * ib + j];
            out[32 * ib + j] = dl * static_cast<float>(tables::kvalues_iq4nl[byte & 0x0fu]);
            out[32 * ib + 16 + j] = dl * static_cast<float>(tables::kvalues_iq4nl[byte >> 4]);
        }
    }
}

// ---- generic dispatch ------------------------------------------------------------------------------

// Returns the number of floats in one block of `type`, or 0 when Flint does not decode this type.
FLINT_HD inline uint32_t block_elements(uint32_t type) {
    switch (type) {
    case 0: case 1: case 30: return 1;                                  // F32, F16, BF16
    case 2: case 3: case 6: case 7: case 8: case 20: return 32;         // Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL
    case 10: case 11: case 12: case 13: case 14:                        // Q2_K .. Q6_K
    case 15:                                                            // Q8_K
    case 16: case 17: case 18: case 19: case 21: case 22: case 23:      // IQ1_S .. IQ4_XS
    case 29: return 256;
    default: return 0;
    }
}

// Returns the number of bytes in one block of `type`, or 0 when Flint does not decode this type.
FLINT_HD inline uint32_t block_bytes(uint32_t type) {
    switch (type) {
    case 0: return 4;
    case 1:
    case 30: return 2;
    case 2:
    case 20: return 18;
    case 3: return 20;
    case 6: return 22;
    case 7: return 24;
    case 8: return 34;
    case 10: return 84;
    case 11:
    case 21: return 110;
    case 12: return 144;
    case 13: return 176;
    case 14: return 210;
    case 15: return 292;
    case 16: return 66;
    case 17: return 74;
    case 18: return 98;
    case 19: return 50;
    case 22: return 82;
    case 23: return 136;
    case 29: return 56;
    default: return 0;
    }
}

// Decodes one block of `type` (b points to block_bytes(type) bytes, out has block_elements(type) floats).
FLINT_QUANT_DEV inline bool decode_block(uint32_t type, const uint8_t* b, float* out) {
    switch (type) {
    case 0: {
        float f;
        FLINT_MEMCPY(&f, b, sizeof(f));
        out[0] = f;
        return true;
    }
    case 1: out[0] = fp16_to_fp32(u16(b)); return true;
    case 30: out[0] = bf16_to_fp32(u16(b)); return true;
    case 2: decode_q4_0(b, out); return true;
    case 3: decode_q4_1(b, out); return true;
    case 6: decode_q5_0(b, out); return true;
    case 7: decode_q5_1(b, out); return true;
    case 8: decode_q8_0(b, out); return true;
    case 10: decode_q2_k(b, out); return true;
    case 11: decode_q3_k(b, out); return true;
    case 12: decode_q4_k(b, out); return true;
    case 13: decode_q5_k(b, out); return true;
    case 14: decode_q6_k(b, out); return true;
    case 15: decode_q8_k(b, out); return true;
    case 16: decode_iq2_xxs(b, out); return true;
    case 17: decode_iq2_xs(b, out); return true;
    case 18: decode_iq3_xxs(b, out); return true;
    case 19: decode_iq1_s(b, out); return true;
    case 20: decode_iq4_nl(b, out); return true;
    case 21: decode_iq3_s(b, out); return true;
    case 22: decode_iq2_s(b, out); return true;
    case 23: decode_iq4_xs(b, out); return true;
    case 29: decode_iq1_m(b, out); return true;
    default: return false;
    }
}

// Decodes `width` elements of one row (width must be a multiple of block_elements(type)).
FLINT_QUANT_DEV inline bool decode_row(uint32_t type, const uint8_t* src, uint32_t width, float* dst) {
    const uint32_t els = block_elements(type);
    const uint32_t bytes = block_bytes(type);
    if (els == 0 || bytes == 0 || width == 0 || width % els != 0) return false;
    const uint32_t blocks = width / els;
    for (uint32_t k = 0; k < blocks; ++k) {
        if (!decode_block(type, src + k * bytes, dst + k * els)) return false;
    }
    return true;
}

}  // namespace quant
}  // namespace flint
