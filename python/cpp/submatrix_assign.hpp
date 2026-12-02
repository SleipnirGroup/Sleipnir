// Copyright (c) Sleipnir contributors

#pragma once

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/complex.h>

#include <stdint.h>

#include <complex>
#include <format>
#include <string_view>

#include <sleipnir/autodiff/complex.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/submatrix.hpp>
#include <sleipnir/util/concepts.hpp>

#include "try_cast.hpp"

namespace nb = nanobind;

namespace slp {

/// Assigns a Python value to a submatrix.
///
/// Matrices must match the submatrix's shape, and scalars require a 1x1
/// submatrix. Values that aren't a matrix or scalar raise ValueError. Complex
/// submatrices also accept real matrices and scalars.
///
/// @tparam Mat The type of the matrix the submatrix points to.
/// @param lhs The submatrix.
/// @param value The value.
/// @param type_name The name of the Python type being assigned to, for error
///     messages.
template <typename Mat>
void assign(Submatrix<Mat> lhs, const nb::object& value,
            std::string_view type_name) {
  using Element = typename Mat::Element;
  constexpr bool is_complex = ComplexLike<Element>;

  auto assign_scalar = [&](const Element& rhs) {
    if (lhs.rows() != 1 || lhs.cols() != 1) {
      throw nb::value_error("Scalars can only be assigned to 1x1 slices");
    }
    lhs = rhs;
  };

  // Matrix operands are copied first because they may alias lhs
  if (auto rhs = try_cast<Mat>(value)) {
    lhs = rhs.value();
  } else if (auto rhs = try_cast<Submatrix<Mat>>(value)) {
    lhs = Mat{rhs.value()};
  } else if (auto rhs = try_cast<RealMatrix<double>>(value);
             is_complex && rhs) {
    lhs = Mat{rhs.value()};
  } else if (auto rhs = try_cast<Submatrix<RealMatrix<double>>>(value);
             is_complex && rhs) {
    lhs = Mat{RealMatrix<double>{rhs.value()}};
  } else if (auto rhs = try_cast_to_eigen<std::complex<double>>(value);
             is_complex && rhs) {
    if constexpr (is_complex) {
      lhs = rhs.value();
    }
  } else if (auto rhs = try_cast_to_eigen<std::complex<float>>(value);
             is_complex && rhs) {
    if constexpr (is_complex) {
      lhs = rhs.value().template cast<std::complex<double>>();
    }
  } else if (auto rhs = try_cast_to_eigen<double>(value)) {
    lhs = rhs.value();
  } else if (auto rhs = try_cast_to_eigen<float>(value)) {
    lhs = rhs.value().template cast<double>();
  } else if (auto rhs = try_cast_to_eigen<int64_t>(value)) {
    lhs = rhs.value().template cast<double>();
  } else if (auto rhs = try_cast_to_eigen<int32_t>(value)) {
    lhs = rhs.value().template cast<double>();
  } else if (auto rhs = try_cast<Element>(value)) {
    assign_scalar(rhs.value());
  } else if (auto rhs = try_cast<Real<double>>(value); is_complex && rhs) {
    assign_scalar(Element{rhs.value()});
  } else if (auto rhs = try_cast<double>(value)) {
    assign_scalar(Element{rhs.value()});
  } else if (auto rhs = try_cast<int>(value)) {
    assign_scalar(Element{static_cast<double>(rhs.value())});
  } else if (auto rhs = try_cast<std::complex<double>>(value);
             is_complex && rhs) {
    if constexpr (is_complex) {
      assign_scalar(Element{rhs.value()});
    }
  } else {
    throw nb::value_error(
        std::format("{}.__setitem__ not implemented for value", type_name)
            .c_str());
  }
}

}  // namespace slp
