/*
 * Copyright (c) 2025 Materials Modelling Lab, The University of Tokyo
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ARBOL_KD_PARALIB_HH
#define ARBOL_KD_PARALIB_HH

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <tuple>

#ifdef ARBOL_KD_TBB_INTERFACE
#include <atomic>
#endif

namespace arbol_kd {
using BatchBody = void (*)(const void *, std::size_t, std::size_t);
using BatchExecutor = void (*)(std::size_t, BatchBody, const void *);
inline constexpr char batch_executor_capsule[] = "arbol_kd.batch_executor.v1";

#ifdef ARBOL_KD_TBB_INTERFACE
inline std::atomic<BatchExecutor> batch_executor{nullptr};
#endif

template <class Input, class Output, class Operation>
void batch_transform(Input first, Input last, Output output, Operation operation) {
#ifdef ARBOL_KD_TBB_INTERFACE
  const auto executor = batch_executor.load();
  const auto count = last - first;
  if (executor && count > 1) {
    const auto context = std::tie(first, output, operation);
    executor(
        static_cast<std::size_t>(count),
        [](const void *raw, std::size_t begin, std::size_t end) {
          const auto &[input, destination, op] = *static_cast<const decltype(context) *>(raw);
          using Offset = typename std::iterator_traits<Input>::difference_type;
          using OutputOffset = typename std::iterator_traits<Output>::difference_type;
          std::transform(input + static_cast<Offset>(begin), input + static_cast<Offset>(end),
                         destination + static_cast<OutputOffset>(begin), op);
        },
        &context);
    return;
  }
#endif
  std::transform(first, last, output, operation);
}
} // namespace arbol_kd

#endif // ARBOL_KD_PARALIB_HH
