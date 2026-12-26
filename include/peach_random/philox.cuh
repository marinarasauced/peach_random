// =================================================================================================
// philox.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the Philox4x32-10 counter-based pseudorandom number generator for CUDA
// device code.
//
// References :
// - Salmon et al., Parallel Random Numbers: As Easy as 1, 2, 3 (2011).
//
// =================================================================================================

#pragma once

#include <cstdint>

#include <cuda/std/array>


namespace peach::random {

    inline constexpr std::uint32_t M0 = 0xD2511F53u;    ///< Multiplier for counter word 0.
    inline constexpr std::uint32_t M1 = 0xCD9E8D57u;    ///< Multiplier for counter word 1.
    inline constexpr std::uint32_t W0 = 0x9E3779B9u;    ///< Weyl increment for key word 0.
    inline constexpr std::uint32_t W1 = 0xBB67AE85u;    ///< Weyl increment for key word 1.


    /**
     * @brief Generates four pseudorandom 32-bit words using Philox4x32-10.
     * 
     * @details
     * Implements the Philox4x32 pseudorandom number generator with 10 rounds.
     * 
     * Philox derives its output entirely from the input counter and key, ensuring deterministic results without requiring each thread to store its own random number generator state.
     * This makes Philox ideal for massively parallel GPU workloads like MPPI.
     * 
     * @param counter 4-word Philox counter.
     * @param key 2-word Philox key.
     * 
     * @return Four pseudorandom 32-bit words.
     * 
     * @note This function is deterministic.
     * @see https://github.com/DEShawResearch/random123
     */
    __device__ __forceinline__ ::cuda::std::array<std::uint32_t, 4> philox4x32_10(
        ::cuda::std::array<std::uint32_t, 4> counter,
        ::cuda::std::array<std::uint32_t, 2> key
    )
    {
        ::cuda::std::array<std::uint32_t, 4> c = counter;
        ::cuda::std::array<std::uint32_t, 2> k = key;

        #pragma unroll
        for (int i = 0; i < 10; ++i) {
            const std::uint64_t p0 = static_cast<std::uint64_t>(M0) * c[0];
            const std::uint64_t p1 = static_cast<std::uint64_t>(M1) * c[2];
            c = {{
                static_cast<std::uint32_t>(p1 >> 32) ^ c[1] ^ k[0],
                static_cast<std::uint32_t>(p1),
                static_cast<std::uint32_t>(p0 >> 32) ^ c[3] ^ k[1],
                static_cast<std::uint32_t>(p0)
            }};
            k = {{
                k[0] + W0,
                k[1] + W1
            }};
        }
        
        return c;
    }

} // namespace peach::random
