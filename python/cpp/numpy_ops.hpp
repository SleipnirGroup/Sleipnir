// Copyright (c) Sleipnir contributors

#pragma once

#include <nanobind/nanobind.h>

#include <stdint.h>

#include <algorithm>
#include <array>
#include <optional>
#include <string_view>
#include <utility>

#include "try_cast.hpp"

namespace nb = nanobind;

namespace slp {

/// Evaluates a binary NumPy ufunc that has a NumPy scalar or 0D array operand
/// by calling the equivalent Python operator instead.
///
/// @param ufunc_name The ufunc's repr (e.g., "<ufunc 'multiply'>").
/// @param inputs The ufunc's operands.
/// @return The operator's result, or std::nullopt if the ufunc has no
///     equivalent Python operator or neither operand is a scalar.
inline std::optional<nb::object> apply_numpy_scalar_op(
    std::string_view ufunc_name, const nb::args& inputs) {
  // Map NumPy ufunc reprs to the equivalent function names in Python's
  // operator module
  static constexpr std::array scalar_operators{
      std::pair{"<ufunc 'add'>", "add"},
      std::pair{"<ufunc 'subtract'>", "sub"},
      std::pair{"<ufunc 'multiply'>", "mul"},
      std::pair{"<ufunc 'divide'>", "truediv"},
      std::pair{"<ufunc 'equal'>", "eq"},
      std::pair{"<ufunc 'less'>", "lt"},
      std::pair{"<ufunc 'less_equal'>", "le"},
      std::pair{"<ufunc 'greater'>", "gt"},
      std::pair{"<ufunc 'greater_equal'>", "ge"}};

  if (inputs.size() != 2) {
    return std::nullopt;
  }

  auto op = std::ranges::find(scalar_operators, ufunc_name,
                              [](const auto& pair) { return pair.first; });
  if (op == scalar_operators.end()) {
    return std::nullopt;
  }

  auto np = nb::module_::import_("numpy");

  // Converts NumPy scalars and 0D arrays to the equivalent Python scalar (e.g.,
  // np.float64 to float), returns Python scalars unchanged, and returns
  // std::nullopt for other objects
  auto to_python_scalar =
      [&](const nb::handle& obj) -> std::optional<nb::object> {
    if (nb::isinstance(obj, np.attr("generic")) ||
        (nb::isinstance(obj, np.attr("ndarray")) &&
         nb::cast<int>(obj.attr("ndim")) == 0)) {
      return obj.attr("item")();
    } else if (PyFloat_Check(obj.ptr()) || PyLong_Check(obj.ptr())) {
      return nb::borrow(obj);
    } else {
      return std::nullopt;
    }
  };

  // Calling the operator on the scalar operand's Python scalar dispatches to
  // the Sleipnir type's scalar overloads
  auto python_op = nb::module_::import_("operator").attr(op->second);
  if (auto lhs = to_python_scalar(inputs[0])) {
    return python_op(lhs.value(), inputs[1]);
  } else if (auto rhs = to_python_scalar(inputs[1])) {
    return python_op(inputs[0], rhs.value());
  } else {
    return std::nullopt;
  }
}

namespace detail {

/// Converts the given nb::ndarray to an Eigen type with the first scalar type
/// that works, then calls a function on it and returns the result.
///
/// @tparam Scalar Scalar type to try.
/// @tparam Scalars Rest of Scalar types to try.
/// @tparam F Type of function to apply.
/// @param f Function to apply.
/// @param obj The nb::ndarray.
template <typename Scalar, typename... Scalars, typename F>
std::optional<nb::object> apply_eigen_op(F&& f, const nb::object& obj) {
  if (auto mat = try_cast_to_eigen<Scalar>(obj)) {
    return nb::cast(f(mat.value()));
  } else if constexpr (sizeof...(Scalars) > 0) {
    return apply_eigen_op<Scalars...>(f, obj);
  } else {
    return std::nullopt;
  }
}

}  // namespace detail

/// Converts the given nb::ndarray to an Eigen type, then calls a function on it
/// and returns the result.
///
/// @tparam F Type of function to apply.
/// @param f Function to apply.
/// @param obj The nb::ndarray.
template <typename F>
std::optional<nb::object> apply_eigen_op(F&& f, const nb::object& obj) {
  return detail::apply_eigen_op<double, float, int64_t, int32_t>(
      std::forward<F>(f), obj);
}

}  // namespace slp
