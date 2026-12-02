// Copyright (c) Sleipnir contributors

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/stl/complex.h>

#include <complex>
#include <utility>

#include <sleipnir/autodiff/complex.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>

#include "docstrings.hpp"

namespace nb = nanobind;

namespace slp {

/// Binds cwise_map() for a complex autodiff matrix type.
///
/// The result is a RealMatrix if the callable returns a Real for every
/// element, and a ComplexMatrix otherwise.
///
/// @tparam T The complex autodiff matrix type.
/// @tparam Options nanobind class options.
/// @param cls The class.
/// @param doc The docstring.
template <typename T, typename... Options>
void def_complex_cwise_map(nb::class_<T, Options...>& cls, const char* doc) {
  using namespace nb::literals;

  using C = Complex<double>;
  using V = Real<double>;

  auto cwise_map = [](const T& self, const nb::callable& unary_op) {
    // Python callables have no declared return type, so the result type is
    // determined from the values the callable returns
    bool is_real = true;
    ComplexMatrix<double> result = self.cwise_transform([&](const C& x) -> C {
      nb::object y = unary_op(x);
      if (nb::isinstance<V>(y)) {
        return C{nb::cast<V>(y)};
      }
      is_real = false;
      if (nb::isinstance<C>(y)) {
        return nb::cast<C>(y);
      }
      return C{nb::cast<std::complex<double>>(y)};
    });
    if (is_real && result.rows() * result.cols() > 0) {
      return nb::cast(result.real());
    }
    return nb::cast(std::move(result));
  };

  // The callable's return type selects the stub's overload, and the values it
  // returns select the result type at runtime
  cls.def("cwise_map", cwise_map,
          nb::sig("def cwise_map(self, unary_op: "
                  "collections.abc.Callable[[Complex], Real]) -> RealMatrix"),
          "unary_op"_a, doc);
  cls.def("cwise_map", cwise_map,
          nb::sig("def cwise_map(self, unary_op: "
                  "collections.abc.Callable[[Complex], Complex]) -> "
                  "ComplexMatrix"),
          "unary_op"_a, doc);
}

}  // namespace slp
