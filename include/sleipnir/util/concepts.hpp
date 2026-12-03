// Copyright (c) Sleipnir contributors

#pragma once

#include <concepts>
#include <type_traits>

#include <Eigen/Core>

#include "sleipnir/autodiff/sleipnir_base.hpp"

namespace slp {

template <typename Scalar>
class Real;

namespace detail {

/// Whether T is an Eigen sparse matrix.
///
/// @tparam T The type.
template <typename T>
concept EigenSparseMatrix =
    std::derived_from<std::decay_t<T>,
                      Eigen::SparseMatrixBase<std::decay_t<T>>>;

}  // namespace detail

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

namespace detail {

/// The scalar type of a pair of operands: that of the first operand if it's a
/// Sleipnir type, and that of the second operand otherwise.
///
/// @tparam T1 First operand type.
/// @tparam T2 Second operand type.
template <typename T1, typename T2>
using operand_scalar_t =
    typename std::decay_t<std::conditional_t<SleipnirType<T1>, T1, T2>>::Scalar;

/// Whether T is an Eigen sparse matrix with the given scalar type.
///
/// @tparam T The operand type.
/// @tparam Scalar Scalar type.
template <typename T, typename Scalar>
concept EigenSparseMatrixOf =
    EigenSparseMatrix<T> &&
    std::same_as<typename std::decay_t<T>::Scalar, Scalar>;

/// Whether T is a scalar operand of real arithmetic with the given scalar type:
/// a real constant or a Real.
///
/// Real's binary operators take a Real on one side and a RealOperand on the
/// other. The overload with the RealOperand on the left-hand side excludes a
/// Real there, so Real-Real operands select the overload with the Real on the
/// left-hand side.
///
/// @tparam T The operand type.
/// @tparam Scalar Scalar type.
template <typename T, typename Scalar>
concept RealOperand =
    ScalarLike<T> && (!SleipnirType<T> || SleipnirScalarLike<T, Scalar>);

/// Whether T is a dense matrix operand of real matrix arithmetic with the given
/// scalar type: a matrix of autodiff expressions, or an Eigen matrix of
/// constants or Reals.
///
/// @tparam T The operand type.
/// @tparam Scalar Scalar type.
template <typename T, typename Scalar>
concept RealMatrixOperand =
    SleipnirMatrixLike<T, Scalar> ||
    (EigenMatrixLike<T> &&
     (std::same_as<typename std::decay_t<T>::Scalar, Scalar> ||
      std::same_as<typename std::decay_t<T>::Scalar, Real<Scalar>>));

/// Whether T is an operand of a real comparison with the given scalar type: a
/// scalar operand or a dense matrix operand.
///
/// @tparam T The operand type.
/// @tparam Scalar Scalar type.
template <typename T, typename Scalar>
concept RealComparisonOperand =
    RealOperand<T, Scalar> || RealMatrixOperand<T, Scalar>;

/// Whether two dense matrix operands combine into a RealMatrix with the given
/// scalar type. At least one is a matrix of autodiff expressions.
///
/// @tparam LHS Left-hand side operand type.
/// @tparam RHS Right-hand side operand type.
/// @tparam Scalar Scalar type.
template <typename LHS, typename RHS, typename Scalar>
concept RealMatrixOperands =
    RealMatrixOperand<LHS, Scalar> && RealMatrixOperand<RHS, Scalar> &&
    (SleipnirType<LHS> || SleipnirType<RHS>);

/// Whether two matrix operands multiply into a RealMatrix. They're either
/// dense matrix operands, or a matrix of autodiff expressions and an Eigen
/// sparse matrix.
///
/// @tparam LHS Left-hand side operand type.
/// @tparam RHS Right-hand side operand type.
/// @tparam Scalar Scalar type.
template <typename LHS, typename RHS, typename Scalar>
concept RealMatrixProductOperands =
    RealMatrixOperands<LHS, RHS, Scalar> ||
    (EigenSparseMatrixOf<LHS, Scalar> && SleipnirMatrixLike<RHS, Scalar>) ||
    (SleipnirMatrixLike<LHS, Scalar> && EigenSparseMatrixOf<RHS, Scalar>);

/// Whether a matrix operand and a scalar operand combine into a RealMatrix.
/// They're either a matrix of autodiff expressions and a scalar operand, or an
/// Eigen matrix of constants and a Real.
///
/// @tparam M Matrix operand type.
/// @tparam S Scalar operand type.
/// @tparam Scalar Scalar type.
template <typename M, typename S, typename Scalar>
concept RealMatrixScalarOperands =
    (SleipnirMatrixLike<M, Scalar> && RealOperand<S, Scalar>) ||
    (EigenMatrixLike<M> &&
     std::same_as<typename std::decay_t<M>::Scalar, Scalar> &&
     std::same_as<std::decay_t<S>, Real<Scalar>>);

}  // namespace detail

}  // namespace slp
