
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda/std/array>

#include "peach_random/normal.cuh"
#include "peach_random/philox.cuh"
#include "support/device.cuh"


namespace {

using Counter = ::cuda::std::array<std::uint32_t, 4>;
using Key = ::cuda::std::array<std::uint32_t, 2>;

constexpr std::uint32_t SAMPLES = 100000;


struct Input {
    Counter counter;
    Key key;
};


struct PhiloxFn {
    __device__ Counter operator()(const Input& in) const { return peach::random::philox4x32_10(in.counter, in.key); }
};


struct NormalFn {
    __device__ ::cuda::std::array<float, 4> operator()(const Input& in) const { return peach::random::normal4f(in.counter, in.key); }
};

} // namespace


TEST(Random, Philox4x32_10MatchesTheKnownAnswerVectors)
{
    const std::vector<Input> inputs = {
        {{{0, 0, 0, 0}}, {{0, 0}}},
        {{{~0u, ~0u, ~0u, ~0u}}, {{~0u, ~0u}}},
        {{{0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u}}, {{0xa4093822u, 0x299f31d0u}}}
    };
    support::Device device;

    const auto result = device.map(PhiloxFn{}, inputs);

    ASSERT_DEVICE_OK(device);
    EXPECT_EQ(result[0], (Counter{{0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u}}));
    EXPECT_EQ(result[1], (Counter{{0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu}}));
    EXPECT_EQ(result[2], (Counter{{0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u}}));
}

TEST(Random, Normal4fHasZeroMeanAndUnitVariance)
{
    std::vector<Input> inputs(SAMPLES);
    for (std::uint32_t i = 0; i < SAMPLES; ++i) {
        inputs[i] = {{{i, 0, 0, 0}}, {{7, 11}}};
    }
    support::Device device;

    const auto samples = device.map(NormalFn{}, inputs);

    ASSERT_DEVICE_OK(device);
    double sum = 0.0;
    double sum_sq = 0.0;
    for (const auto& v : samples) {
        for (int i = 0; i < 4; ++i) {
            ASSERT_TRUE(std::isfinite(v[i]));
            sum += v[i];
            sum_sq += static_cast<double>(v[i]) * v[i];
        }
    }
    const double n = 4.0 * SAMPLES;
    const double mean = sum / n;
    const double variance = sum_sq / n - mean * mean;
    EXPECT_LT(std::abs(mean), 8e-3);
    EXPECT_LT(std::abs(variance - 1.0), 1.2e-2);
}
