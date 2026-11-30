// Copyright (c) Sleipnir contributors

#pragma once

#include <nanobind/nanobind.h>

#include <stdint.h>

#include <optional>
#include <utility>

#include "try_cast.hpp"

namespace nb = nanobind;

namespace slp {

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
