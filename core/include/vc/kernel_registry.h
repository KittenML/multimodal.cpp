// vc/kernel_registry.h: kernel registration without a central switch.
//
// Each family directory kernels/<hw>/<family>/ owns one X-macro file, kernels.def, with one line per kernel:
//   MM_KERNEL(family, name, hw, launcher, dtypes, determinism)
//     family       decode_step | attention | gemm | conv | rnn | norm | sampler | signal | x86 | arm
//     name         unique within the family (C identifier)
//     hw           cuda | hip | cpu
//     launcher     extern "C" launcher symbol (declared by the family header)
//     dtypes       string literal, e.g. "f32" or "bf16,f32acc"
//     determinism  BitExactVsRef | BatchInvariant | Tolerance
// The family's CMakeLists adds its .def to MM_KERNEL_DEFS; core/src/registry/kernels_index.cc includes every .def
// to build the table below. A lint (tools/lint_xmacro.py) checks one writer per family and unique names.
#pragma once

#include <cstddef>

namespace vc {

struct KernelEntry {
  const char* family;
  const char* name;
  const char* hw;
  const void* launcher;
  const char* dtypes;
  const char* determinism;
};

// Every kernel compiled into this library (empty until the families register).
const KernelEntry* kernel_table(size_t* count);
const KernelEntry* find_kernel(const char* family, const char* name, const char* hw);

}  // namespace vc
