# peach_random

![Ubuntu](https://img.shields.io/badge/Ubuntu-26.04-E95420?logo=ubuntu&logoColor=white)
![C++](https://img.shields.io/badge/C++-20-00599C?logo=cplusplus&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-13-76B900?logo=nvidia&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow)

Zero-dependency header-only C++20 / CUDA device library for pseudorandom number generation
(`peach::random`).
Provides stateless counter-based `Philox4x32-10` word generation and Box–Muller standard normal
sampling for massively parallel GPU workloads.

| Header       | Contents                                                                           |
| ------------ | ---------------------------------------------------------------------------------- |
| `philox.cuh` | Stateless `Philox4x32-10` counter-based PRNG (`philox4x32_10`)                     |
| `normal.cuh` | Box–Muller transform (`boxmuller`) and four-wide standard normal sampling (`normal4f`) |

## License

This library is released under an [MIT license](LICENSE).

Authors : [Marina Nelson](https://github.com/marinarasauced) 
Maintainer : Marina Nelson, marinarasauced@outlook.com

Parts of this library were developed with the assistance of AI coding models.
All AI contributions were reviewed, tested, and applied by the author.

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [References](#references)

## Requirements

| Component                    | Version tested |
| ---------------------------- | -------------- |
| CMake                        | >= 3.28        |
| C++                          | C++20          |
| CUDA                         | 13             |
| GoogleTest (optional, tests) | GTest          |

GoogleTest is only required when `BUILD_TESTING=ON`.

## Installation

Clone, configure, and install with CMake:

```zsh
git clone https://github.com/marinarasauced/peach_random.git
cd peach_random
cmake -B build -G Ninja -DBUILD_TESTING=OFF
cmake --install build --prefix ~/.local
```

To build and run the device test suite:

```zsh
cmake -B build -G Ninja -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

## Usage

Link against the exported CMake target:

```cmake
find_package(peach_random REQUIRED)
target_link_libraries(my_target PRIVATE peach_random::peach_random)
```

Include either header as needed:

```cpp
#include <peach_random/normal.cuh>
```

## References

- Salmon et al., *Parallel Random Numbers: As Easy as 1, 2, 3*, SC '11, 2011.
[doi:10.1145/2063384.2063405](https://doi.org/10.1145/2063384.2063405) — `Philox4x32-10`
counter-based PRNG (`philox.cuh`).
- Box and Muller, *A Note on the Generation of Random Normal Deviates*, The Annals of Mathematical
Statistics 29(2):610–611, 1958. [doi:10.1214/aoms/1177706645](https://doi.org/10.1214/aoms/1177706645)
— Box–Muller transform (`normal.cuh`).
