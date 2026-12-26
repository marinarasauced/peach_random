#pragma once

#include <cstddef>
#include <memory>
#include <type_traits>
#include <vector>

#include <cuda_runtime_api.h>

#include <gtest/gtest.h>


#define ASSERT_DEVICE_OK(device) ASSERT_EQ((device).error(), cudaSuccess) << cudaGetErrorString((device).error())


namespace support {

    namespace impl {

        template <typename F, typename I, typename R>
        __global__ void map_kernel(
            F f,
            const I* in,
            R* out,
            std::size_t n
        )
        {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < n) {
                out[i] = f(in[i]);
            }
        }


        struct Free {
            void operator()(void* p) const { cudaFree(p); }
        };

    } // namespace impl


    /**
     * @brief Runs a device function on each input and keeps the first CUDA error.
     */
    class Device {
    public:

        /**
         * @brief Returns `f(input)` for each input, computed on the device.
         * 
         * @tparam F Functor with `__device__ R operator()(const I&) const`.
         * @tparam I Input type.
         */
        template <typename F, typename I>
        auto map(
            F f,
            const std::vector<I>& inputs
        )
        {
            using R = std::invoke_result_t<F, const I&>;
            const std::size_t n = inputs.size();
            std::vector<R> out(n);
            I* raw_in = nullptr;
            R* raw_out = nullptr;

            if (!keep(cudaMalloc(&raw_in, n * sizeof(I)))) { return out; }
            const std::unique_ptr<I, impl::Free> in(raw_in);
            if (!keep(cudaMalloc(&raw_out, n * sizeof(R)))) { return out; }
            const std::unique_ptr<R, impl::Free> dev(raw_out);
            if (!keep(cudaMemcpy(in.get(), inputs.data(), n * sizeof(I), cudaMemcpyHostToDevice))) { return out; }

            constexpr unsigned int BLOCK = 256;
            impl::map_kernel<<<static_cast<unsigned int>((n + BLOCK - 1) / BLOCK), BLOCK>>>(f, in.get(), dev.get(), n);
            if (!keep(cudaGetLastError())) { return out; }
            keep(cudaMemcpy(out.data(), dev.get(), n * sizeof(R), cudaMemcpyDeviceToHost));

            return out;
        }


        cudaError_t error() const { return error_; }

    private:

        bool keep(
            cudaError_t e
        )
        {
            if (error_ == cudaSuccess) {
                error_ = e;
            }

            return e == cudaSuccess;
        }

        cudaError_t error_ = cudaSuccess;
    };

} // namespace support
