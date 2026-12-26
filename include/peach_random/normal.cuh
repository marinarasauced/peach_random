// =================================================================================================
// normal.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains standard normal samples for CUDA device code, made from Philox4x32-10
// words with the Box-Muller transform.
//
// =================================================================================================

#pragma once

#include <cmath>
#include <cstdint>

#include <cuda/std/array>

#include "peach_random/philox.cuh"


namespace peach::random {

    /**
     * @brief Converts two uniformly distributed pseudorandom 32-bit words into two standard normal samples using the Box-Muller transform.
     * 
     * @param r0 First pseudorandom 32-bit word.
     * @param r1 Second pseudorandom 32-bit word.
     * @param[out] z0_out First standard normal sample.
     * @param[out] z1_out Second standard normal sample.
     */
    __device__ __forceinline__ void boxmuller(
        std::uint32_t r0,
        std::uint32_t r1,
        float& z0_out,
        float& z1_out
    )
    {
        constexpr float SCALE = 1.0f / 16777216.0f;
        const float u1 = static_cast<float>((r0 >> 8) + 1) * SCALE;
        const float u2 = static_cast<float>(r1 >> 8) * SCALE;
        const float radius = sqrtf(-2.0f * logf(u1));
        float s = 0.0f;
        float c = 0.0f;
        sincospif(2.0f * u2, &s, &c);

        z0_out = radius * c;
        z1_out = radius * s;
    }


    /**
     * @brief Generates four standard normal samples using Philox4x32-10.
     * 
     * @details
     * Generates four pseudorandom 32-bit words using Philox4x32-10 and converts them into four standard normal samples using two independent Box-Muller transforms.
     * 
     * @param counter 4-word Philox counter.
     * @param key 2-word Philox key.
     * 
     * @return Four approximately independent standard normal samples.
     * 
     * @see philox4x32_10
     * @see boxmuller
     */
    __device__ __forceinline__ ::cuda::std::array<float, 4> normal4f(
        ::cuda::std::array<std::uint32_t, 4> counter,
        ::cuda::std::array<std::uint32_t, 2> key
    )
    {
        const ::cuda::std::array<std::uint32_t, 4> r = philox4x32_10(counter, key);
        ::cuda::std::array<float, 4> z;

        boxmuller(r[0], r[1], z[0], z[1]);
        boxmuller(r[2], r[3], z[2], z[3]);

        return z;
    }

} // namespace peach::random
