/*
 * Copyright (c) 2025 Materials Modelling Lab, The University of Tokyo
 * SPDX-License-Identifier: Apache-2.0
 */

#include "paralib.hh"

#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>
#include <pybind11/pybind11.h>

namespace {
void parallel_batch(std::size_t count, arbol_kd::BatchBody body, const void *context) {
  oneapi::tbb::parallel_for(oneapi::tbb::blocked_range<std::size_t>(0, count),
                            [=](const auto &range) {
                              body(context, range.begin(), range.end());
                            });
}
} // namespace

PYBIND11_MODULE(_tbb_backend, module) {
  static arbol_kd::BatchExecutor executor = parallel_batch;
  module.attr("executor") = pybind11::capsule(&executor, arbol_kd::batch_executor_capsule);
}
