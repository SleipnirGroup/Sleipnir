// Copyright (c) Sleipnir contributors

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <stdint.h>

#include <optional>

#include <Eigen/Core>
#include <sleipnir/util/assert.hpp>

namespace nb = nanobind;

namespace slp {

/// Converts the given nb::object to a C++ type.
template <typename T>
std::optional<T> try_cast(const nb::object& obj) {
  if (nb::isinstance<T>(obj)) {
    return nb::cast<T>(obj);
  } else {
    return std::nullopt;
  }
}

/// Converts the given nb::ndarray to an Eigen matrix.
///
/// @tparam Scalar The Eigen matrix's scalar type.
/// @param obj The nb::ndarray.
template <typename Scalar>
std::optional<Eigen::MatrixX<Scalar>> try_cast_to_eigen(const nb::object& obj) {
  if (nb::isinstance<nb::ndarray<Scalar>>(obj)) {
    auto arr = nb::cast<nb::ndarray<Scalar>>(obj);
    slp_assert(arr.ndim() == 2);

    using Stride = Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>;
    return Eigen::Map<const Eigen::Matrix<Scalar, Eigen::Dynamic,
                                          Eigen::Dynamic, Eigen::RowMajor>,
                      alignof(Scalar), Stride>{
        arr.data(), static_cast<Eigen::Index>(arr.shape(0)),
        static_cast<Eigen::Index>(arr.shape(1)),
        Stride{static_cast<Eigen::Index>(arr.stride(0)),
               static_cast<Eigen::Index>(arr.stride(1))}};
  } else {
    return std::nullopt;
  }
}

}  // namespace slp
