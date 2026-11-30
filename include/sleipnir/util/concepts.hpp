// Copyright (c) Sleipnir contributors

#pragma once

#include <concepts>
#include <type_traits>

#include <Eigen/Core>

#include "sleipnir/autodiff/sleipnir_base.hpp"

namespace slp {

/// Whether T is a Sleipnir autodiff type: one derived from SleipnirBase.
///
/// @tparam T The type.
template <typename T>
concept SleipnirType = std::derived_from<std::decay_t<T>, SleipnirBase>;

/// Whether T is a matrix: a type with rows() and cols() member functions.
///
/// @tparam T The type.
template <typename T>
concept MatrixLike = requires(std::decay_t<T> t) {
  t.rows();
  t.cols();
};

/// Whether T is a scalar: a non-matrix type constructible from an int.
///
/// @tparam T The type.
template <typename T>
concept ScalarLike =
    !MatrixLike<T> && std::constructible_from<std::decay_t<T>, int>;

/// Whether T is an Eigen dense matrix.
///
/// @tparam T The type.
template <typename T>
concept EigenMatrixLike =
    std::derived_from<std::decay_t<T>, Eigen::MatrixBase<std::decay_t<T>>> &&
    MatrixLike<T>;

/// Whether T is an Eigen sparse matrix.
///
/// @tparam T The type.
template <typename T>
concept EigenSparseMatrixLike =
    std::derived_from<std::decay_t<T>,
                      Eigen::SparseMatrixBase<std::decay_t<T>>> &&
    MatrixLike<T>;

/// Whether T is a matrix of autodiff expressions with the given scalar type.
///
/// @tparam T The type.
/// @tparam Scalar Scalar type.
template <typename T, typename Scalar>
concept SleipnirMatrixLike =
    SleipnirType<T> && MatrixLike<T> &&
    std::same_as<typename std::decay_t<T>::Scalar, Scalar>;

/// Whether T is a scalar autodiff expression with the given scalar type.
///
/// @tparam T The type.
/// @tparam Scalar Scalar type.
template <typename T, typename Scalar>
concept SleipnirScalarLike =
    SleipnirType<T> && ScalarLike<T> &&
    std::same_as<typename std::decay_t<T>::Scalar, Scalar>;

}  // namespace slp
