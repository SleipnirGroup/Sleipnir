// Copyright (c) Sleipnir contributors

#include <array>
#include <cmath>
#include <concepts>
#include <format>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <ranges>
#include <tuple>

#include <Eigen/Core>

// GCC 14 reports the result of Eigen::Transform::inverse() as
// maybe-uninitialized, but inverse() writes each block before reading it
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
#include <Eigen/Geometry>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <Eigen/SparseCore>
#include <catch2/catch_message.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/slice.hpp>

#include "catch_matchers.hpp"
#include "scalar_types.hpp"

namespace {

using Real = slp::Real<double>;
using Matrix = slp::RealMatrix<double>;
using Vector = slp::RealVector<double>;
using RowVector = slp::RealRowVector<double>;
using Matrix11 = slp::Matrix<Real, 1, 1>;

template <typename T>
using Shape = slp::Matrix<Real, slp::detail::rows_v<T>, slp::detail::cols_v<T>>;

template <typename T>
T& lvalue();

template <typename LHS, typename RHS>
concept Addable = requires(LHS lhs, RHS rhs) { lhs + rhs; };

template <typename T>
concept OneArgSliceable = requires(T t) { t[slp::all]; };

template <typename LHS, typename RHS>
concept AddAssignable = requires(LHS lhs, RHS rhs) { lhs += rhs; };

}  // namespace

// Products have the left-hand side's rows and the right-hand side's columns
static_assert(
    std::same_as<decltype(lvalue<RowVector>() * lvalue<Vector>()), Matrix11>);
static_assert(
    std::same_as<decltype(lvalue<Matrix>() * lvalue<Vector>()), Vector>);
static_assert(
    std::same_as<decltype(lvalue<Vector>() * lvalue<RowVector>()), Matrix>);
static_assert(std::same_as<
              decltype(lvalue<Matrix>() * lvalue<Eigen::Vector3d>()), Vector>);

// Sums have a dimension of 1 if either operand does
static_assert(
    std::same_as<decltype(lvalue<Vector>() + lvalue<Matrix>()), Vector>);
static_assert(
    std::same_as<decltype(lvalue<Matrix>() - lvalue<Eigen::RowVector2d>()),
                 RowVector>);

// Transposes, views, and elementwise operations keep or swap the shape
static_assert(std::same_as<decltype(lvalue<Vector>().T()), RowVector>);
static_assert(std::same_as<decltype(-lvalue<Vector>()), Vector>);
static_assert(
    std::same_as<decltype(lvalue<Vector>() * lvalue<Real>()), Vector>);
static_assert(std::same_as<Shape<decltype(lvalue<Matrix>().col(0))>, Vector>);
static_assert(
    std::same_as<Shape<decltype(lvalue<Matrix>().row(0))>, RowVector>);
static_assert(
    std::same_as<Shape<decltype(lvalue<Vector>()[slp::all])>, Vector>);
static_assert(
    std::same_as<Shape<decltype(lvalue<RowVector>()[slp::all])>, RowVector>);
static_assert(
    std::same_as<Shape<decltype(lvalue<Matrix>().col(0)[slp::all])>, Vector>);
static_assert(std::same_as<Shape<decltype(lvalue<Matrix>().row(0)[slp::all])>,
                           RowVector>);
static_assert(
    std::same_as<Shape<decltype(lvalue<Matrix>().block(0, 0, 1, 1))>, Matrix>);
static_assert(
    std::same_as<Shape<decltype(lvalue<Matrix>().col(0)[slp::first(1)].T())>,
                 RowVector>);

// Only vector types take a one-argument slice
static_assert(!OneArgSliceable<Matrix>);
static_assert(!OneArgSliceable<decltype(lvalue<Matrix>().block(0, 0, 1, 1))>);

// Only vector types are constructible from a size
static_assert(std::constructible_from<Vector, int>);
static_assert(std::constructible_from<RowVector, int>);
static_assert(!std::constructible_from<Matrix, int>);

// Only matrices whose type is 1x1 convert implicitly to their element
static_assert(std::convertible_to<Matrix11, Real>);
static_assert(!std::convertible_to<Matrix, Real>);
static_assert(!std::convertible_to<Vector, Real>);
static_assert(std::constructible_from<Real, Matrix>);

// A matrix whose type isn't 1x1 doesn't mix with Reals in sums
static_assert(!Addable<Matrix, Real>);
static_assert(!Addable<Real, Matrix>);
static_assert(AddAssignable<Real, Matrix11>);
static_assert(!AddAssignable<Real, Matrix>);

// Operands must have matching scalar types
static_assert(!Addable<Real, slp::Real<float>>);
static_assert(!Addable<Matrix, slp::RealMatrix<float>>);

TEMPLATE_TEST_CASE("RealMatrix - Construct from Eigen::MatrixBase",
                   "[RealMatrix]", SCALAR_TYPES) {
  using T = TestType;

  slp::RealMatrix<T> mat{
      Eigen::Matrix<T, 2, 3>{{T(1), T(2), T(3)}, {T(4), T(5), T(6)}}};

  Eigen::Matrix<T, 2, 3> expected{{T(1), T(2), T(3)}, {T(4), T(5), T(6)}};
  CHECK(mat.value() == expected);
}

TEMPLATE_TEST_CASE("RealMatrix - Construct from Eigen::DiagonalBase",
                   "[RealMatrix]", SCALAR_TYPES) {
  using T = TestType;

  slp::RealMatrix<T> mat{Eigen::Vector3<T>{{T(1), T(2), T(3)}}.asDiagonal()};

  Eigen::Matrix3<T> expected{
      {T(1), T(0), T(0)}, {T(0), T(2), T(0)}, {T(0), T(0), T(3)}};
  CHECK(mat.value() == expected);
}

TEMPLATE_TEST_CASE("RealMatrix - Assignment to default", "[RealMatrix]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::RealMatrix<T> mat;

  CHECK(mat.rows() == 0);
  CHECK(mat.cols() == 0);

  mat = slp::RealMatrix<T>{2, 2};

  CHECK(mat.rows() == 2);
  CHECK(mat.cols() == 2);
  CHECK(mat[0, 0].value() == T(0));
  CHECK(mat[0, 1].value() == T(0));
  CHECK(mat[1, 0].value() == T(0));
  CHECK(mat[1, 1].value() == T(0));

  mat[0, 0] = T(1);
  mat[0, 1] = T(2);
  mat[1, 0] = T(3);
  mat[1, 1] = T(4);

  CHECK(mat[0, 0].value() == T(1));
  CHECK(mat[0, 1].value() == T(2));
  CHECK(mat[1, 0].value() == T(3));
  CHECK(mat[1, 1].value() == T(4));
}

TEMPLATE_TEST_CASE("RealMatrix - Assignment aliasing", "[RealMatrix]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::RealMatrix<T> A{{1, 2}, {3, 4}};
  slp::RealMatrix<T> B{{5, 6}, {7, 8}};

  // A and B initially contain different values
  Eigen::Matrix2<T> expected_A{{T(1), T(2)}, {T(3), T(4)}};
  Eigen::Matrix2<T> expected_B{{T(5), T(6)}, {T(7), T(8)}};
  CHECK(A.value() == expected_A);
  CHECK(B.value() == expected_B);

  // Make A point to B's storage
  A = B;
  CHECK(A.value() == expected_B);
  CHECK(B.value() == expected_B);

  // Changes to B should be reflected in A
  B[0, 0].set_value(T(2));
  expected_B(0, 0) = T(2);
  CHECK(A.value() == expected_B);
  CHECK(B.value() == expected_B);
}

TEMPLATE_TEST_CASE("RealMatrix - block() member function", "[RealMatrix]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::RealMatrix<T> A{
      {T(1), T(2), T(3)}, {T(4), T(5), T(6)}, {T(7), T(8), T(9)}};

  // Block assignment
  A.block(1, 1, 2, 2) = Eigen::Matrix2<T>{{T(10), T(11)}, {T(12), T(13)}};

  Eigen::Matrix3<T> expected1{
      {T(1), T(2), T(3)}, {T(4), T(10), T(11)}, {T(7), T(12), T(13)}};
  CHECK(A.value() == expected1);

  // Block-of-block assignment
  A.block(1, 1, 2, 2).block(1, 1, 1, 1) = T(14);

  Eigen::Matrix3<T> expected2{
      {T(1), T(2), T(3)}, {T(4), T(10), T(11)}, {T(7), T(12), T(14)}};
  CHECK(A.value() == expected2);
}

TEMPLATE_TEST_CASE("RealMatrix - Slicing", "[RealMatrix]", SCALAR_TYPES) {
  using T = TestType;

  slp::RealMatrix<T> mat{{T(1), T(2), T(3), T(4)},
                         {T(5), T(6), T(7), T(8)},
                         {T(9), T(10), T(11), T(12)},
                         {T(13), T(14), T(15), T(16)}};
  CHECK(mat.rows() == 4);
  CHECK(mat.cols() == 4);

  // Single-arg index operator on full matrix
  for (int i = 0; i < mat.rows() * mat.cols(); ++i) {
    CHECK(mat[i] == T(i + 1));
  }

  // Slice from start
  {
    auto s = mat[slp::from(1), slp::from(2)];
    CHECK(s.rows() == 3);
    CHECK(s.cols() == 2);
    // Single-arg index operator on forward slice
    CHECK(s[0] == T(7));
    CHECK(s[1] == T(8));
    CHECK(s[2] == T(11));
    CHECK(s[3] == T(12));
    CHECK(s[4] == T(15));
    CHECK(s[5] == T(16));
    // Double-arg index operator on forward slice
    CHECK(s[0, 0] == T(7));
    CHECK(s[0, 1] == T(8));
    CHECK(s[1, 0] == T(11));
    CHECK(s[1, 1] == T(12));
    CHECK(s[2, 0] == T(15));
    CHECK(s[2, 1] == T(16));
  }

  // Slice from end
  {
    auto s = mat[slp::from(-1), slp::from(-2)];
    CHECK(s.rows() == 1);
    CHECK(s.cols() == 2);
    // Single-arg index operator on reverse slice
    CHECK(s[0] == T(15));
    CHECK(s[1] == T(16));
    // Double-arg index operator on reverse slice
    CHECK(s[0, 0] == T(15));
    CHECK(s[0, 1] == T(16));
  }

  // Slice from start with step of 2
  {
    auto s = mat[slp::all, slp::all.stride(2)];
    CHECK(s.rows() == 4);
    CHECK(s.cols() == 2);
    CHECK(s.value() ==
          Eigen::Matrix<T, 4, 2>{
              {T(1), T(3)}, {T(5), T(7)}, {T(9), T(11)}, {T(13), T(15)}});
  }

  // Slice from end with negative step for row and column
  {
    auto s = mat[slp::all.stride(-1), slp::all.stride(-2)];
    CHECK(s.rows() == 4);
    CHECK(s.cols() == 2);
    CHECK(s.value() ==
          Eigen::Matrix<T, 4, 2>{
              {T(16), T(14)}, {T(12), T(10)}, {T(8), T(6)}, {T(4), T(2)}});
  }

  // Slice from start and column -1
  {
    auto s = mat[slp::from(1), -1];
    CHECK(s.rows() == 3);
    CHECK(s.cols() == 1);
    CHECK(s.value() == Eigen::Vector3<T>{{T(8)}, {T(12)}, {T(16)}});
  }

  // Slice from start and column -2
  {
    auto s = mat[slp::from(1), -2];
    CHECK(s.rows() == 3);
    CHECK(s.cols() == 1);
    CHECK(s.value() == Eigen::Vector3<T>{{T(7)}, {T(11)}, {T(15)}});
  }

  // Block assignment
  {
    auto s = mat[slp::all.stride(2), slp::all.stride(2)];
    CHECK(s.rows() == 2);
    CHECK(s.cols() == 2);
    s = Eigen::Matrix2<T>{{T(17), T(18)}, {T(19), T(20)}};
    CHECK(mat.value() == Eigen::Matrix4<T>{{T(17), T(2), T(18), T(4)},
                                           {T(5), T(6), T(7), T(8)},
                                           {T(19), T(10), T(20), T(12)},
                                           {T(13), T(14), T(15), T(16)}});
  }

  // Vector slice assignment
  {
    slp::RealVector<T> v{Eigen::Vector4<T>{{T(1)}, {T(2)}, {T(3)}, {T(4)}}};
    auto s = v[slp::last(3).stride(-2)];
    CHECK(s.rows() == 2);
    CHECK(s.cols() == 1);
    CHECK(s.value() == Eigen::Vector2<T>{{T(4)}, {T(2)}});
    s = Eigen::Vector2<T>{{T(5)}, {T(6)}};
    CHECK(v.value() == Eigen::Vector4<T>{{T(1)}, {T(6)}, {T(3)}, {T(5)}});
  }
}

TEMPLATE_TEST_CASE("RealMatrix - Subslicing", "[RealMatrix]", SCALAR_TYPES) {
  using T = TestType;

  // Block-of-block assignment (row skip forward)
  {
    slp::RealMatrix<T> mat{5, 5};
    auto s =
        mat[slp::all.stride(2), slp::all][slp::range(1, 3), slp::range(1, 4)];
    CHECK(s.rows() == 2);
    CHECK(s.cols() == 3);
    s = Eigen::Matrix<T, 2, 3>{{T(1), T(2), T(3)}, {T(4), T(5), T(6)}};

    CHECK(mat.value() ==
          Eigen::Matrix<T, 5, 5>{{T(0), T(0), T(0), T(0), T(0)},
                                 {T(0), T(0), T(0), T(0), T(0)},
                                 {T(0), T(1), T(2), T(3), T(0)},
                                 {T(0), T(0), T(0), T(0), T(0)},
                                 {T(0), T(4), T(5), T(6), T(0)}});
  }

  // Block-of-block assignment (row skip backward)
  {
    slp::RealMatrix<T> mat{5, 5};
    auto s = mat[slp::all.stride(-2), slp::all.stride(-1)]
                [slp::range(1, 3), slp::range(1, 4)];
    CHECK(s.rows() == 2);
    CHECK(s.cols() == 3);
    s = Eigen::Matrix<T, 2, 3>{{T(1), T(2), T(3)}, {T(4), T(5), T(6)}};

    CHECK(mat.value() ==
          Eigen::Matrix<T, 5, 5>{{T(0), T(6), T(5), T(4), T(0)},
                                 {T(0), T(0), T(0), T(0), T(0)},
                                 {T(0), T(3), T(2), T(1), T(0)},
                                 {T(0), T(0), T(0), T(0), T(0)},
                                 {T(0), T(0), T(0), T(0), T(0)}});
  }

  // Block-of-block assignment (column skip forward)
  {
    slp::RealMatrix<T> mat{5, 5};
    auto s =
        mat[slp::all, slp::all.stride(2)][slp::range(1, 4), slp::range(1, 3)];
    CHECK(s.rows() == 3);
    CHECK(s.cols() == 2);
    s = Eigen::Matrix<T, 3, 2>{{T(1), T(2)}, {T(3), T(4)}, {T(5), T(6)}};

    CHECK(mat.value() ==
          Eigen::Matrix<T, 5, 5>{{T(0), T(0), T(0), T(0), T(0)},
                                 {T(0), T(0), T(1), T(0), T(2)},
                                 {T(0), T(0), T(3), T(0), T(4)},
                                 {T(0), T(0), T(5), T(0), T(6)},
                                 {T(0), T(0), T(0), T(0), T(0)}});
  }

  // Block-of-block assignment (column skip backward)
  {
    slp::RealMatrix<T> mat{5, 5};
    auto s = mat[slp::all.stride(-1), slp::all.stride(-2)]
                [slp::range(1, 4), slp::range(1, 3)];
    CHECK(s.rows() == 3);
    CHECK(s.cols() == 2);
    s = Eigen::Matrix<T, 3, 2>{{T(1), T(2)}, {T(3), T(4)}, {T(5), T(6)}};

    CHECK(mat.value() ==
          Eigen::Matrix<T, 5, 5>{{T(0), T(0), T(0), T(0), T(0)},
                                 {T(6), T(0), T(5), T(0), T(0)},
                                 {T(4), T(0), T(3), T(0), T(0)},
                                 {T(2), T(0), T(1), T(0), T(0)},
                                 {T(0), T(0), T(0), T(0), T(0)}});
  }
}

TEMPLATE_TEST_CASE("RealMatrix - Const subslicing", "[RealMatrix]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::RealMatrix<T> mat{Eigen::Matrix<T, 4, 4>{{T(1), T(2), T(3), T(4)},
                                                {T(5), T(6), T(7), T(8)},
                                                {T(9), T(10), T(11), T(12)},
                                                {T(13), T(14), T(15), T(16)}}};
  const auto sub = mat.block(1, 0, 3, 4);

  CHECK(slp::RealMatrix<T>{sub.block(1, 1, 2, 2)}.value() ==
        Eigen::Matrix<T, 2, 2>{{T(10), T(11)}, {T(14), T(15)}});
  CHECK(slp::RealMatrix<T>{
            sub[slp::range(0, 3).stride(2), slp::range(1, 4).stride(2)]}
            .value() == Eigen::Matrix<T, 2, 2>{{T(6), T(8)}, {T(14), T(16)}});
  CHECK(slp::RealMatrix<T>{sub.row(2)}.value() ==
        Eigen::Matrix<T, 1, 4>{{T(13), T(14), T(15), T(16)}});
  CHECK(slp::RealMatrix<T>{sub.col(3)}.value() ==
        Eigen::Matrix<T, 3, 1>{{T(8)}, {T(12)}, {T(16)}});

  const auto col = mat.col(2);
  CHECK(slp::RealMatrix<T>{col[slp::range(1, 3)]}.value() ==
        Eigen::Matrix<T, 2, 1>{{T(7)}, {T(11)}});
}

TEMPLATE_TEST_CASE("RealMatrix - Dense matrix multiplication", "[RealMatrix]",
                   SCALAR_TYPES) {
  using T = TestType;

  Eigen::Matrix<T, 3, 3> A_dense{
      {T(1), T(0), T(2)}, {T(0), T(3), T(0)}, {T(-1), T(0), T(4)}};
  slp::RealMatrix<T> A{A_dense};

  Eigen::Matrix<T, 3, 2> B_dense{{T(1), T(2)}, {T(3), T(4)}, {T(5), T(6)}};
  slp::RealMatrix<T> B{B_dense};

  // RealMatrix-RealMatrix
  CHECK((A * B).value() == A_dense * B_dense);
  CHECK((B.T() * A).value() == B_dense.transpose() * A_dense);
  CHECK((A * B.col(0)).value() == A_dense * B_dense.col(0));

  // Eigen-RealMatrix
  CHECK((A_dense * B).value() == A_dense * B_dense);
  CHECK((A_dense.transpose() * B).value() == A_dense.transpose() * B_dense);
  CHECK((A_dense * B.col(0)).value() == A_dense * B_dense.col(0));

  // RealMatrix-Eigen
  CHECK((A * B_dense).value() == A_dense * B_dense);
  CHECK((B.T() * A_dense).value() == B_dense.transpose() * A_dense);
  CHECK((A * B_dense.col(0)).value() == A_dense * B_dense.col(0));

  // RealMatrix-scalar
  CHECK((B * T(2)).value() == B_dense * T(2));
  CHECK((T(2) * B).value() == T(2) * B_dense);
  CHECK((B.col(0) * T(2)).value() == B_dense.col(0) * T(2));
}

TEMPLATE_TEST_CASE("RealMatrix - Sparse matrix multiplication", "[RealMatrix]",
                   SCALAR_TYPES) {
  using T = TestType;

  Eigen::Matrix<T, 3, 3> A_dense{
      {T(1), T(0), T(2)}, {T(0), T(3), T(0)}, {T(-1), T(0), T(4)}};
  Eigen::SparseMatrix<T> A = A_dense.sparseView();

  Eigen::Matrix<T, 3, 2> B_dense{{T(1), T(2)}, {T(3), T(4)}, {T(5), T(6)}};
  slp::RealMatrix<T> B{B_dense};

  CHECK((A * B).value() == A_dense * B_dense);
  CHECK((B.T() * A).value() == B_dense.transpose() * A_dense);
  CHECK((A.transpose() * B).value() == A_dense.transpose() * B_dense);
  CHECK((A * B.col(0)).value() == A_dense * B_dense.col(0));

  Eigen::SparseMatrix<T, Eigen::RowMajor> A_row_major = A;
  CHECK((A_row_major * B).value() == A_dense * B_dense);
}

TEMPLATE_TEST_CASE("RealMatrix - Diagonal matrix multiplication",
                   "[RealMatrix]", SCALAR_TYPES) {
  using T = TestType;

  Eigen::Vector3<T> d{T(2), T(-3), T(4)};
  Eigen::Matrix<T, 3, 3> D_dense{
      {T(2), T(0), T(0)}, {T(0), T(-3), T(0)}, {T(0), T(0), T(4)}};

  Eigen::Matrix<T, 3, 2> B_dense{{T(1), T(2)}, {T(3), T(4)}, {T(5), T(6)}};
  slp::RealMatrix<T> B{B_dense};

  // Diagonal expression
  CHECK((d.asDiagonal() * B).value() == D_dense * B_dense);
  CHECK((B.T() * d.asDiagonal()).value() == B_dense.transpose() * D_dense);
  CHECK((d.asDiagonal() * B.col(0)).value() == D_dense * B_dense.col(0));
  CHECK(((D_dense * d).asDiagonal() * B).value() ==
        D_dense * D_dense * B_dense);

  // Eigen::DiagonalMatrix
  Eigen::DiagonalMatrix<T, 3> D{d};
  CHECK((D * B).value() == D_dense * B_dense);
  CHECK((B.T() * D).value() == B_dense.transpose() * D_dense);

  // Diagonal matrix of Reals
  Eigen::Vector3<slp::Real<T>> d_real{slp::Real{T(2)}, slp::Real{T(-3)},
                                      slp::Real{T(4)}};
  CHECK((d_real.asDiagonal() * B).value() == D_dense * B_dense);
  CHECK((B.T() * d_real.asDiagonal()).value() == B_dense.transpose() * D_dense);

  // Vectors stay vectors
  slp::RealVector<T> v{B_dense.col(0)};
  STATIC_CHECK(std::same_as<decltype(d.asDiagonal() * v), slp::RealVector<T>>);
  CHECK((d.asDiagonal() * v).value() == D_dense * B_dense.col(0));
}

TEMPLATE_TEST_CASE("RealMatrix - Eigen transform multiplication",
                   "[RealMatrix]", SCALAR_TYPES) {
  using T = TestType;

  Eigen::Vector2<T> p2_value{T(3), T(-4)};
  slp::RealVector<T> p2{p2_value};

  Eigen::Vector3<T> p3_value{T(1), T(2), T(3)};
  slp::RealVector<T> p3{p3_value};

  // 2D isometry with 90° rotation and translation
  Eigen::Transform<T, 2, Eigen::Isometry> isometry{Eigen::Matrix3<T>{
      {T(0), T(-1), T(5)}, {T(1), T(0), T(6)}, {T(0), T(0), T(1)}}};
  CHECK((isometry * p2).value() == isometry * p2_value);
  CHECK((isometry * p2.block(0, 0, 2, 1)).value() == isometry * p2_value);
  CHECK((isometry.inverse() * p2).value() == isometry.inverse() * p2_value);

  // 2D affine transform with scale, shear, and translation
  Eigen::Transform<T, 2, Eigen::Affine> affine{Eigen::Matrix3<T>{
      {T(2), T(1), T(5)}, {T(0), T(3), T(6)}, {T(0), T(0), T(1)}}};
  CHECK((affine * p2).value() == affine * p2_value);
  CHECK((affine * p2.block(0, 0, 2, 1)).value() == affine * p2_value);

  // 2D compact affine transform
  Eigen::Transform<T, 2, Eigen::AffineCompact> affine_compact{affine};
  CHECK((affine_compact * p2).value() == affine_compact * p2_value);
  CHECK((affine_compact * p2.block(0, 0, 2, 1)).value() ==
        affine_compact * p2_value);

  // 3D isometry with 90° rotation and translation
  Eigen::Transform<T, 3, Eigen::Isometry> isometry3{
      Eigen::Matrix4<T>{{T(0), T(-1), T(0), T(5)},
                        {T(1), T(0), T(0), T(6)},
                        {T(0), T(0), T(1), T(7)},
                        {T(0), T(0), T(0), T(1)}}};
  CHECK((isometry3 * p3).value() == isometry3 * p3_value);
  CHECK((isometry3 * p3.block(0, 0, 3, 1)).value() == isometry3 * p3_value);
}

TEMPLATE_TEST_CASE("RealMatrix - Compound assignment operators", "[RealMatrix]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::RealMatrix<T> A1{{T(1)}};
  slp::RealMatrix<T> A2{{T(1), T(2)}, {T(3), T(4)}};
  const slp::RealMatrix<T> B{{T(1), T(2)}, {T(3), T(4)}};
  const Eigen::DiagonalMatrix<T, 2> D{T(2), T(3)};
  const T b{2};

  // RealMatrix matrix-matrix operators
  A2 += B;
  CHECK(A2.value() == Eigen::Matrix2<T>{{T(2), T(4)}, {T(6), T(8)}});
  A2 -= B;
  CHECK(A2.value() == Eigen::Matrix2<T>{{T(1), T(2)}, {T(3), T(4)}});
  A2 *= B;
  CHECK(A2.value() == Eigen::Matrix2<T>{{T(7), T(10)}, {T(15), T(22)}});
  A2.set_value(Eigen::Matrix2<T>{{T(1), T(2)}, {T(3), T(4)}});

  // RealSubmatrix matrix-matrix operators
  A2.block(0, 0, A2.rows(), A2.cols()) += B;
  CHECK(A2.value() == Eigen::Matrix2<T>{{T(2), T(4)}, {T(6), T(8)}});
  A2.block(0, 0, A2.rows(), A2.cols()) -= B;
  CHECK(A2.value() == Eigen::Matrix2<T>{{T(1), T(2)}, {T(3), T(4)}});
  A2.block(0, 0, A2.rows(), A2.cols()) *= B;
  CHECK(A2.value() == Eigen::Matrix2<T>{{T(7), T(10)}, {T(15), T(22)}});
  A2.set_value(Eigen::Matrix2<T>{{T(1), T(2)}, {T(3), T(4)}});

  // RealMatrix-Eigen diagonal matrix operators
  A2 += D;
  CHECK(A2.value() == Eigen::Matrix2<T>{{T(3), T(2)}, {T(3), T(7)}});
  A2 -= D;
  CHECK(A2.value() == Eigen::Matrix2<T>{{T(1), T(2)}, {T(3), T(4)}});
  A2 *= D;
  CHECK(A2.value() == Eigen::Matrix2<T>{{T(2), T(6)}, {T(6), T(12)}});
  A2.set_value(Eigen::Matrix2<T>{{T(1), T(2)}, {T(3), T(4)}});

  // RealSubmatrix-Eigen diagonal matrix operators
  A2.block(0, 0, A2.rows(), A2.cols()) += D;
  CHECK(A2.value() == Eigen::Matrix2<T>{{T(3), T(2)}, {T(3), T(7)}});
  A2.block(0, 0, A2.rows(), A2.cols()) -= D;
  CHECK(A2.value() == Eigen::Matrix2<T>{{T(1), T(2)}, {T(3), T(4)}});
  A2.block(0, 0, A2.rows(), A2.cols()) *= D;
  CHECK(A2.value() == Eigen::Matrix2<T>{{T(2), T(6)}, {T(6), T(12)}});
  A2.set_value(Eigen::Matrix2<T>{{T(1), T(2)}, {T(3), T(4)}});

  // RealMatrix matrix-scalar operators
  A1 += b;
  CHECK(A1.value() == Eigen::Matrix<T, 1, 1>{{T(3)}});
  A1 -= b;
  CHECK(A1.value() == Eigen::Matrix<T, 1, 1>{{T(1)}});
  A2 *= b;
  CHECK(A2.value() == Eigen::Matrix2<T>{{T(2), T(4)}, {T(6), T(8)}});
  A2 /= b;
  CHECK(A2.value() == Eigen::Matrix2<T>{{T(1), T(2)}, {T(3), T(4)}});

  // RealSubmatrix matrix-scalar operators
  A2.block(0, 0, 1, 1) += b;
  CHECK(A2.value() == Eigen::Matrix2<T>{{T(3), T(2)}, {T(3), T(4)}});
  A2.block(0, 0, 1, 1) -= b;
  CHECK(A2.value() == Eigen::Matrix2<T>{{T(1), T(2)}, {T(3), T(4)}});
  A2.block(0, 0, A2.rows(), A2.cols()) *= b;
  CHECK(A2.value() == Eigen::Matrix2<T>{{T(2), T(4)}, {T(6), T(8)}});
  A2.block(0, 0, A2.rows(), A2.cols()) /= b;
  CHECK(A2.value() == Eigen::Matrix2<T>{{T(1), T(2)}, {T(3), T(4)}});
}

TEMPLATE_TEST_CASE("RealMatrix - trace()", "[RealMatrix]", SCALAR_TYPES) {
  using T = TestType;

  slp::RealMatrix<T> A{
      {T(1), T(2), T(3)}, {T(4), T(5), T(6)}, {T(7), T(8), T(9)}};

  CHECK(A.trace().value() == T(15));

  // 1x1
  CHECK(A.block(2, 0, 1, 1).trace().value() == T(7));

  // Block
  CHECK(A[slp::range(1, 3), slp::range(1, 3)].trace().value() == T(14));
  CHECK(A.block(0, 1, 2, 2).trace().value() == T(8));
}

TEMPLATE_TEST_CASE("RealMatrix - norm() and squared_norm()", "[RealMatrix]",
                   SCALAR_TYPES) {
  using T = TestType;

  constexpr T ε = std::numeric_limits<T>::epsilon();

  slp::RealVector<T> v{{T(2)}, {T(-3)}, {T(6)}};

  // 1x1
  CHECK(v.block(1, 0, 1, 1).norm().value() == T(3));

  // Vector
  CHECK(v.squared_norm().value() == T(49));
  CHECK_THAT(v.norm().value(), WithinRel(T(7), T(2) * ε));

  // Frobenius norm of a matrix
  slp::RealMatrix<T> A{{T(3), T(4)}, {T(0), T(12)}};
  CHECK(A.squared_norm().value() == T(169));
  CHECK(A.norm().value() == T(13));

  // Block
  CHECK(A.row(0).squared_norm().value() == T(25));
  CHECK(A.row(0).norm().value() == T(5));
  CHECK(A[slp::all, slp::range(1, 2)].squared_norm().value() == T(160));
}

TEMPLATE_TEST_CASE("RealMatrix - dot()", "[RealMatrix]", SCALAR_TYPES) {
  using T = TestType;

  slp::RealVector<T> a{{T(2)}, {T(1)}, {T(-1)}};
  const Eigen::Vector3<T> b{T(-1), T(3), T(2)};

  CHECK(a.dot(b).value() == T(-1));
  CHECK(a.dot(a).value() == a.squared_norm().value());

  // Row vector
  CHECK(a.T().dot(b).value() == T(-1));

  // Vector slice
  CHECK(a[slp::first(2)].dot(b.head(2)).value() == T(1));
}

TEMPLATE_TEST_CASE("RealMatrix - cross()", "[RealMatrix]", SCALAR_TYPES) {
  using T = TestType;

  slp::RealVector<T> a{{T(2)}, {T(1)}, {T(-1)}};
  const Eigen::Vector3<T> b{T(-1), T(3), T(2)};
  const Eigen::Vector3<T> expected{T(5), T(-3), T(7)};

  CHECK(slp::cross(a, slp::RealVector<T>{b}).value() == expected);
  CHECK(slp::cross(a, b).value() == expected);
  CHECK(slp::cross(b, a).value() == -expected);
  CHECK(slp::cross(a, a).value() == Eigen::Vector3<T>::Zero());

  // Vector slice
  slp::RealVector<T> c{{T(0)}, {T(2)}, {T(1)}, {T(-1)}};
  CHECK(slp::cross(c[slp::from(1)], b).value() == expected);

  // 2D
  const Eigen::Vector2<T> b_2d{T(-1), T(3)};
  CHECK(slp::cross(a[slp::first(2)], b_2d).value() ==
        Eigen::Vector<T, 1>{T(7)});
  CHECK(slp::Real{slp::cross(b_2d, a[slp::first(2)])}.value() == T(-7));
}

TEMPLATE_TEST_CASE("RealMatrix - Value", "[RealMatrix]", SCALAR_TYPES) {
  using T = TestType;

  slp::RealMatrix<T> A{
      {T(1), T(2), T(3)}, {T(4), T(5), T(6)}, {T(7), T(8), T(9)}};
  Eigen::Matrix3<T> expected{
      {T(1), T(2), T(3)}, {T(4), T(5), T(6)}, {T(7), T(8), T(9)}};

  // Full matrix
  CHECK(A.value() == expected);
  CHECK(A.value(3) == T(4));
  CHECK(A.T().value(3) == T(2));

  // Block
  CHECK(A.block(1, 1, 2, 2).value() == expected.block(1, 1, 2, 2));
  CHECK(A.block(1, 1, 2, 2).value(2) == T(8));
  CHECK(A.T().block(1, 1, 2, 2).value(2) == T(6));

  // Slice
  CHECK(A[slp::range(1, 3), slp::range(1, 3)].value() ==
        expected.block(1, 1, 2, 2));
  CHECK(A[slp::range(1, 3), slp::range(1, 3)].value(2) == T(8));
  CHECK(A[slp::range(1, 3), slp::range(1, 3)].T().value(2) == T(6));

  // Block-of-block
  CHECK(A.block(1, 1, 2, 2).block(0, 1, 2, 1).value() ==
        expected.block(1, 1, 2, 2).block(0, 1, 2, 1));
  CHECK(A.block(1, 1, 2, 2).block(0, 1, 2, 1).value(1) == T(9));
  CHECK(A.block(1, 1, 2, 2).T().block(0, 1, 2, 1).value(1) == T(9));

  // Slice-of-slice
  CHECK(A[slp::range(1, 3), slp::range(1, 3)][slp::all, slp::from(1)].value() ==
        expected.block(1, 1, 2, 2).block(0, 1, 2, 1));
  CHECK(A[slp::range(1, 3), slp::range(1, 3)][slp::all, slp::from(1)].value(
            1) == T(9));
  CHECK(A[slp::range(1, 3), slp::range(1, 3)].T()[slp::all, slp::from(1)].value(
            1) == T(9));
}

TEMPLATE_TEST_CASE("RealMatrix - to_eigen()", "[RealMatrix]", SCALAR_TYPES) {
  using T = TestType;

  slp::RealMatrix<T> A{{T(1), T(2), T(3)}, {T(4), T(5), T(6)}};
  auto eigen_A = A.to_eigen();

  CHECK(A.rows() == eigen_A.rows());
  CHECK(A.cols() == eigen_A.cols());

  for (int row = 0; row < A.rows(); ++row) {
    for (int col = 0; col < A.cols(); ++col) {
      CHECK(A[row, col] == eigen_A[row, col]);
    }
  }
}

TEMPLATE_TEST_CASE("RealMatrix - cwise_transform()", "[RealMatrix]",
                   SCALAR_TYPES) {
  using T = TestType;

  // RealMatrix cwise_transform
  slp::RealMatrix<T> A{{T(-2), T(-3), T(-4)}, {T(-5), T(-6), T(-7)}};

  slp::RealMatrix<T> result1 = A.cwise_transform(slp::abs<T>);
  Eigen::Matrix<T, 2, 3> expected1{{T(2), T(3), T(4)}, {T(5), T(6), T(7)}};

  // Don't modify original matrix
  CHECK(A.value() == -expected1);

  CHECK(result1.value() == expected1);

  // RealSubmatrix cwise_transform
  auto sub_A = A.block(0, 0, 2, 2);

  slp::RealMatrix<T> result2 = sub_A.cwise_transform(slp::abs<T>);
  Eigen::Matrix2<T> expected2{{T(2), T(3)}, {T(5), T(6)}};

  // Don't modify original matrix
  CHECK(A.value() == -expected1);
  CHECK(sub_A.value() == -expected2);

  CHECK(result2.value() == expected2);
}

TEMPLATE_TEST_CASE("RealMatrix - exp()", "[RealMatrix]", SCALAR_TYPES) {
  using T = TestType;
  using std::exp;

  constexpr T ε = std::numeric_limits<T>::epsilon();

  // Scalar
  auto A1 = slp::RealMatrix<T>{{T(4)}};
  CHECK_THAT(A1.exp().value(),
             WithinRel(Eigen::Matrix<T, 1, 1>{exp(T(4))}, T(16) * ε));
  CHECK_THAT((A1[slp::all, slp::all].exp().value()),
             WithinRel(Eigen::Matrix<T, 1, 1>{exp(T(4))}, T(16) * ε));

  // exp(A) exp(−A) = I cancels terms as large as ‖exp(A)‖‖exp(−A)‖, so the
  // rounding error scales with that product instead of with I
  auto exp_product_margin = [&](const slp::RealMatrix<T>& A) {
    return T(8) * ε * A.exp().value().norm() * (-A).exp().value().norm();
  };

  auto A2 = slp::RealMatrix<T>{{T(0), T(1)}, {T(0), T(-0.5)}};
  CHECK_THAT(A2.exp().value() * (-A2).exp().value(),
             WithinAbs(Eigen::Matrix2<T>::Identity(), exp_product_margin(A2)));
  CHECK_THAT((A2[slp::all, slp::all].exp().value() *
              (-A2[slp::all, slp::all]).exp().value()),
             WithinAbs(Eigen::Matrix2<T>::Identity(), exp_product_margin(A2)));

  auto A3 = slp::RealMatrix<T>{{T(0), T(1)}, {T(0), T(10)}};
  CHECK_THAT(A3.exp().value() * (-A3).exp().value(),
             WithinAbs(Eigen::Matrix2<T>::Identity(), exp_product_margin(A3)));
  CHECK_THAT((A3[slp::all, slp::all].exp().value() *
              (-A3[slp::all, slp::all]).exp().value()),
             WithinAbs(Eigen::Matrix2<T>::Identity(), exp_product_margin(A3)));

  auto A4 = slp::RealMatrix<T>{{T(1), T(10)}, {T(0), T(0)}};
  CHECK_THAT(A4.exp().value() * (-A4).exp().value(),
             WithinAbs(Eigen::Matrix2<T>::Identity(), exp_product_margin(A4)));
  CHECK_THAT((A4[slp::all, slp::all].exp().value() *
              (-A4[slp::all, slp::all]).exp().value()),
             WithinAbs(Eigen::Matrix2<T>::Identity(), exp_product_margin(A4)));

  auto A5 = slp::RealMatrix<T>{{T(2), T(3)}, {T(4), T(5)}};
  CHECK_THAT(A5.exp().value() * (-A5).exp().value(),
             WithinAbs(Eigen::Matrix2<T>::Identity(), exp_product_margin(A5)));
  CHECK_THAT((A5[slp::all, slp::all].exp().value() *
              (-A5[slp::all, slp::all]).exp().value()),
             WithinAbs(Eigen::Matrix2<T>::Identity(), exp_product_margin(A5)));

  // Pascal matrix
  //
  //    ([0  0  0  0  0  0  0])   [1  0   0   0   0  0  0]
  //    ([1  0  0  0  0  0  0])   [1  1   0   0   0  0  0]
  //    ([0  2  0  0  0  0  0])   [1  2   1   0   0  0  0]
  // exp([0  0  3  0  0  0  0]) = [1  3   3   1   0  0  0]
  //    ([0  0  0  4  0  0  0])   [1  4   6   4   1  0  0]
  //    ([0  0  0  0  5  0  0])   [1  5  10  10   5  1  0]
  //    ([0  0  0  0  0  6  0])   [1  6  15  20  15  6  1]
  auto pascal = slp::RealMatrix<T>::zero(7, 7);
  for (int col = 0; col < 6; ++col) {
    pascal[col + 1, col] = T(col + 1);
  }
  Eigen::Matrix<T, 7, 7> expected_pascal = Eigen::Matrix<T, 7, 7>::Zero();
  expected_pascal.col(0).setConstant(T(1));
  for (int col = 1; col < 7; ++col) {
    for (int row = col; row < 7; ++row) {
      expected_pascal[row, col] =
          expected_pascal[row - 1, col - 1] + expected_pascal[row - 1, col];
    }
  }
  CHECK_THAT(pascal.exp().value(), WithinRel(expected_pascal, T(32) * ε));
  CHECK_THAT((pascal[slp::all, slp::all].exp().value()),
             WithinRel(expected_pascal, T(32) * ε));
}

TEMPLATE_TEST_CASE("RealMatrix - Iterators", "[RealMatrix]", SCALAR_TYPES) {
  using T = TestType;

  slp::RealMatrix<T> A{
      {T(1), T(2), T(3)}, {T(4), T(5), T(6)}, {T(7), T(8), T(9)}};
  auto sub_A = A.block(2, 1, 1, 2);

  CHECK(std::distance(A.begin(), A.end()) == 9);
  CHECK(std::distance(A.cbegin(), A.cend()) == 9);
  CHECK(std::distance(A.rbegin(), A.rend()) == 9);
  CHECK(std::distance(A.crbegin(), A.crend()) == 9);
  CHECK(std::distance(sub_A.begin(), sub_A.end()) == 2);
  CHECK(std::distance(sub_A.cbegin(), sub_A.cend()) == 2);
  CHECK(std::distance(sub_A.rbegin(), sub_A.rend()) == 2);
  CHECK(std::distance(sub_A.crbegin(), sub_A.crend()) == 2);

  int i = 1;
  for (auto& elem : A) {
    CHECK(elem.value() == T(i));
    ++i;
  }

  i = 9;
  for (auto& elem : A | std::views::reverse) {
    CHECK(elem.value() == T(i));
    --i;
  }

  i = 8;
  for (auto& elem : sub_A) {
    CHECK(elem.value() == T(i));
    ++i;
  }

  i = 9;
  for (auto& elem : sub_A | std::views::reverse) {
    CHECK(elem.value() == T(i));
    --i;
  }
}

TEMPLATE_TEST_CASE("RealMatrix - identity() static function", "[RealMatrix]",
                   SCALAR_TYPES) {
  using T = TestType;

  auto A = slp::RealMatrix<T>::identity(3);

  CHECK(A.rows() == 3);
  CHECK(A.cols() == 3);

  CHECK(A.value() == Eigen::Matrix3<T>::Identity());
}

TEMPLATE_TEST_CASE("RealMatrix - zero() static function", "[RealMatrix]",
                   SCALAR_TYPES) {
  using T = TestType;

  auto A = slp::RealMatrix<T>::zero(2, 3);

  CHECK(A.rows() == 2);
  CHECK(A.cols() == 3);

  for (auto& elem : A) {
    CHECK(elem.value() == T(0));
  }
}

TEMPLATE_TEST_CASE("RealMatrix - one() static function", "[RealMatrix]",
                   SCALAR_TYPES) {
  using T = TestType;

  auto A = slp::RealMatrix<T>::one(2, 3);

  CHECK(A.rows() == 2);
  CHECK(A.cols() == 3);

  for (auto& elem : A) {
    CHECK(elem.value() == T(1));
  }
}

TEMPLATE_TEST_CASE("RealMatrix - constant() static function", "[RealMatrix]",
                   SCALAR_TYPES) {
  using T = TestType;

  auto A = slp::RealMatrix<T>::constant(2, 3, T(2));

  CHECK(A.rows() == 2);
  CHECK(A.cols() == 3);

  for (auto& elem : A) {
    CHECK(elem.value() == T(2));
  }
}

TEMPLATE_TEST_CASE("RealMatrix - Real and Eigen matrix operators",
                   "[RealMatrix]", SCALAR_TYPES) {
  using T = TestType;

  const slp::Real x{T(2)};
  const Eigen::Matrix2<T> A{{T(1), T(2)}, {T(3), T(4)}};

  // Eigen matrices
  CHECK((A * x).value() == Eigen::Matrix2<T>{{T(2), T(4)}, {T(6), T(8)}});
  CHECK((x * A).value() == Eigen::Matrix2<T>{{T(2), T(4)}, {T(6), T(8)}});
  CHECK((A / x).value() == Eigen::Matrix2<T>{{T(0.5), T(1)}, {T(1.5), T(2)}});

  // Eigen expressions
  CHECK(((A + A) * x).value() ==
        Eigen::Matrix2<T>{{T(4), T(8)}, {T(12), T(16)}});
  CHECK((x * (A * A)).value() ==
        Eigen::Matrix2<T>{{T(14), T(20)}, {T(30), T(44)}});
  CHECK(((A + A) / x).value() == Eigen::Matrix2<T>{{T(1), T(2)}, {T(3), T(4)}});

  // Eigen diagonal matrices
  const Eigen::DiagonalMatrix<T, 2> D{T(2), T(4)};
  const slp::RealMatrix<T> B{A};
  CHECK((D * x).value() == Eigen::Matrix2<T>{{T(4), T(0)}, {T(0), T(8)}});
  CHECK((x * D).value() == Eigen::Matrix2<T>{{T(4), T(0)}, {T(0), T(8)}});
  CHECK((D / x).value() == Eigen::Matrix2<T>{{T(1), T(0)}, {T(0), T(2)}});
  CHECK((B + D).value() == Eigen::Matrix2<T>{{T(3), T(2)}, {T(3), T(8)}});
  CHECK((D + B).value() == Eigen::Matrix2<T>{{T(3), T(2)}, {T(3), T(8)}});
  CHECK((B - D).value() == Eigen::Matrix2<T>{{T(-1), T(2)}, {T(3), T(0)}});
  CHECK((D - B).value() == Eigen::Matrix2<T>{{T(1), T(-2)}, {T(-3), T(0)}});
}

TEMPLATE_TEST_CASE("RealMatrix - Equality constraint", "[RealMatrix]",
                   SCALAR_TYPES) {
  using T = TestType;

  constexpr std::array args{std::tuple{T(1), T(1)}, std::tuple{T(1), T(2)},
                            std::tuple{T(2), T(1)}};

  // T-RealMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{T{lhs} == slp::RealMatrix<T>{{rhs}}} == (lhs == rhs));
  }

  // Real-RealMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real{lhs} == slp::RealMatrix<T>{{rhs}}} == (lhs == rhs));
  }

  // RealMatrix-T
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::RealMatrix<T>{{lhs}} == T{rhs}} == (lhs == rhs));
  }

  // RealMatrix-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::RealMatrix<T>{{lhs}} == slp::Real{rhs}} == (lhs == rhs));
  }

  // RealMatrix-RealMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::RealMatrix<T>{{lhs}} == slp::RealMatrix<T>{{rhs}}} ==
          (lhs == rhs));
  }

  // Eigen::MatrixX<T>-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{Eigen::MatrixX<T>{{lhs}} == slp::Real{rhs}} == (lhs == rhs));
  }

  // Eigen::MatrixX<T>-RealMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{Eigen::MatrixX<T>{{lhs}} == slp::RealMatrix<T>{{rhs}}} ==
          (lhs == rhs));
  }

  // Eigen::MatrixX<T>-RealSubmatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{Eigen::MatrixX<T>{{lhs}} ==
               slp::RealMatrix<T>{{rhs}}.block(0, 0, 1, 1)} == (lhs == rhs));
  }

  // Real-Eigen::MatrixX<T>
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real{lhs} == Eigen::MatrixX<T>{{rhs}}} == (lhs == rhs));
  }

  // RealMatrix-Eigen::MatrixX<T>
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::RealMatrix<T>{{lhs}} == Eigen::MatrixX<T>{{rhs}}} ==
          (lhs == rhs));
  }

  // RealSubmatrix-Eigen::MatrixX<T>
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::RealMatrix<T>{{lhs}}.block(0, 0, 1, 1) ==
               Eigen::MatrixX<T>{{rhs}}} == (lhs == rhs));
  }

  // Eigen::DiagonalMatrix<T, 1>-RealMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{Eigen::DiagonalMatrix<T, 1>{Eigen::Vector<T, 1>{{lhs}}} ==
               slp::RealMatrix<T>{{rhs}}} == (lhs == rhs));
  }

  // RealMatrix-Eigen::DiagonalMatrix<T, 1>
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::RealMatrix<T>{{lhs}} ==
               Eigen::DiagonalMatrix<T, 1>{Eigen::Vector<T, 1>{{rhs}}}} ==
          (lhs == rhs));
  }

  // A diagonal matrix's off-diagonal entries are zero
  const Eigen::DiagonalMatrix<T, 2> D{T(1), T(2)};
  CHECK(bool{slp::RealMatrix<T>{{T(1), T(0)}, {T(0), T(2)}} == D});
  CHECK(!bool{slp::RealMatrix<T>{{T(1), T(3)}, {T(0), T(2)}} == D});
}

// The solver treats a < constraint the same as a <= constraint, but the
// boolean conversion distinguishes them
TEMPLATE_TEST_CASE("RealMatrix - Inequality constraint", "[RealMatrix]",
                   SCALAR_TYPES) {
  using T = TestType;

  constexpr std::array args{std::tuple{T(1), T(1)}, std::tuple{T(1), T(2)},
                            std::tuple{T(2), T(1)}};

  // T-RealMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{T{lhs} < slp::RealMatrix<T>{{rhs}}} == (lhs < rhs));
    CHECK(bool{T{lhs} <= slp::RealMatrix<T>{{rhs}}} == (lhs <= rhs));
    CHECK(bool{T{lhs} > slp::RealMatrix<T>{{rhs}}} == (lhs > rhs));
    CHECK(bool{T{lhs} >= slp::RealMatrix<T>{{rhs}}} == (lhs >= rhs));
  }

  // Real-RealMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real{lhs} < slp::RealMatrix<T>{{rhs}}} == (lhs < rhs));
    CHECK(bool{slp::Real{lhs} <= slp::RealMatrix<T>{{rhs}}} == (lhs <= rhs));
    CHECK(bool{slp::Real{lhs} > slp::RealMatrix<T>{{rhs}}} == (lhs > rhs));
    CHECK(bool{slp::Real{lhs} >= slp::RealMatrix<T>{{rhs}}} == (lhs >= rhs));
  }

  // RealMatrix-T
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::RealMatrix<T>{{lhs}} < T{rhs}} == (lhs < rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}} <= T{rhs}} == (lhs <= rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}} > T{rhs}} == (lhs > rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}} >= T{rhs}} == (lhs >= rhs));
  }

  // RealMatrix-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::RealMatrix<T>{{lhs}} < slp::Real<T>{rhs}} == (lhs < rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}} <= slp::Real{rhs}} == (lhs <= rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}} > slp::Real{rhs}} == (lhs > rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}} >= slp::Real{rhs}} == (lhs >= rhs));
  }

  // RealMatrix-RealMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::RealMatrix<T>{{lhs}} < slp::RealMatrix<T>{{rhs}}} ==
          (lhs < rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}} <= slp::RealMatrix<T>{{rhs}}} ==
          (lhs <= rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}} > slp::RealMatrix<T>{{rhs}}} ==
          (lhs > rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}} >= slp::RealMatrix<T>{{rhs}}} ==
          (lhs >= rhs));
  }

  // Eigen::MatrixX<T>-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{Eigen::MatrixX<T>{{lhs}} < slp::Real<T>{rhs}} == (lhs < rhs));
    CHECK(bool{Eigen::MatrixX<T>{{lhs}} <= slp::Real{rhs}} == (lhs <= rhs));
    CHECK(bool{Eigen::MatrixX<T>{{lhs}} > slp::Real{rhs}} == (lhs > rhs));
    CHECK(bool{Eigen::MatrixX<T>{{lhs}} >= slp::Real{rhs}} == (lhs >= rhs));
  }

  // Eigen::MatrixX<T>-RealMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{Eigen::MatrixX<T>{{lhs}} < slp::RealMatrix<T>{{rhs}}} ==
          (lhs < rhs));
    CHECK(bool{Eigen::MatrixX<T>{{lhs}} <= slp::RealMatrix<T>{{rhs}}} ==
          (lhs <= rhs));
    CHECK(bool{Eigen::MatrixX<T>{{lhs}} > slp::RealMatrix<T>{{rhs}}} ==
          (lhs > rhs));
    CHECK(bool{Eigen::MatrixX<T>{{lhs}} >= slp::RealMatrix<T>{{rhs}}} ==
          (lhs >= rhs));
  }

  // Eigen::MatrixX<T>-RealSubmatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{Eigen::MatrixX<T>{{lhs}} <
               slp::RealMatrix<T>{{rhs}}.block(0, 0, 1, 1)} == (lhs < rhs));
    CHECK(bool{Eigen::MatrixX<T>{{lhs}} <=
               slp::RealMatrix<T>{{rhs}}.block(0, 0, 1, 1)} == (lhs <= rhs));
    CHECK(bool{Eigen::MatrixX<T>{{lhs}} >
               slp::RealMatrix<T>{{rhs}}.block(0, 0, 1, 1)} == (lhs > rhs));
    CHECK(bool{Eigen::MatrixX<T>{{lhs}} >=
               slp::RealMatrix<T>{{rhs}}.block(0, 0, 1, 1)} == (lhs >= rhs));
  }

  // Real-Eigen::MatrixX<T>
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real{lhs} < Eigen::MatrixX<T>{{rhs}}} == (lhs < rhs));
    CHECK(bool{slp::Real{lhs} <= Eigen::MatrixX<T>{{rhs}}} == (lhs <= rhs));
    CHECK(bool{slp::Real{lhs} > Eigen::MatrixX<T>{{rhs}}} == (lhs > rhs));
    CHECK(bool{slp::Real{lhs} >= Eigen::MatrixX<T>{{rhs}}} == (lhs >= rhs));
  }

  // RealMatrix-Eigen::MatrixX<T>
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::RealMatrix<T>{{lhs}} < Eigen::MatrixX<T>{{rhs}}} ==
          (lhs < rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}} <= Eigen::MatrixX<T>{{rhs}}} ==
          (lhs <= rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}} > Eigen::MatrixX<T>{{rhs}}} ==
          (lhs > rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}} >= Eigen::MatrixX<T>{{rhs}}} ==
          (lhs >= rhs));
  }

  // RealSubmatrix-Eigen::MatrixX<T>
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::RealMatrix<T>{{lhs}}.block(0, 0, 1, 1) <
               Eigen::MatrixX<T>{{rhs}}} == (lhs < rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}}.block(0, 0, 1, 1) <=
               Eigen::MatrixX<T>{{rhs}}} == (lhs <= rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}}.block(0, 0, 1, 1) >
               Eigen::MatrixX<T>{{rhs}}} == (lhs > rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}}.block(0, 0, 1, 1) >=
               Eigen::MatrixX<T>{{rhs}}} == (lhs >= rhs));
  }

  // Eigen::DiagonalMatrix<T, 1>-RealMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{Eigen::DiagonalMatrix<T, 1>{Eigen::Vector<T, 1>{{lhs}}} <
               slp::RealMatrix<T>{{rhs}}} == (lhs < rhs));
    CHECK(bool{Eigen::DiagonalMatrix<T, 1>{Eigen::Vector<T, 1>{{lhs}}} <=
               slp::RealMatrix<T>{{rhs}}} == (lhs <= rhs));
    CHECK(bool{Eigen::DiagonalMatrix<T, 1>{Eigen::Vector<T, 1>{{lhs}}} >
               slp::RealMatrix<T>{{rhs}}} == (lhs > rhs));
    CHECK(bool{Eigen::DiagonalMatrix<T, 1>{Eigen::Vector<T, 1>{{lhs}}} >=
               slp::RealMatrix<T>{{rhs}}} == (lhs >= rhs));
  }

  // RealMatrix-Eigen::DiagonalMatrix<T, 1>
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::RealMatrix<T>{{lhs}} <
               Eigen::DiagonalMatrix<T, 1>{Eigen::Vector<T, 1>{{rhs}}}} ==
          (lhs < rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}} <=
               Eigen::DiagonalMatrix<T, 1>{Eigen::Vector<T, 1>{{rhs}}}} ==
          (lhs <= rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}} >
               Eigen::DiagonalMatrix<T, 1>{Eigen::Vector<T, 1>{{rhs}}}} ==
          (lhs > rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}} >=
               Eigen::DiagonalMatrix<T, 1>{Eigen::Vector<T, 1>{{rhs}}}} ==
          (lhs >= rhs));
  }

  // A diagonal matrix's off-diagonal entries are zero
  const Eigen::DiagonalMatrix<T, 2> D{T(1), T(2)};
  CHECK(bool{slp::RealMatrix<T>{{T(1), T(0)}, {T(0), T(2)}} <= D});
  CHECK(!bool{slp::RealMatrix<T>{{T(1), T(3)}, {T(0), T(2)}} <= D});
}

TEMPLATE_TEST_CASE("RealMatrix - cwise_transform() free function",
                   "[RealMatrix]", SCALAR_TYPES) {
  using T = TestType;

  Eigen::Matrix<T, 2, 3> A_value{{T(2), T(3), T(4)}, {T(5), T(6), T(7)}};
  Eigen::Matrix<T, 2, 3> B_value{{T(8), T(9), T(10)}, {T(11), T(12), T(13)}};
  slp::RealMatrix<T> A{A_value};
  slp::RealMatrix<T> B{B_value};
  Eigen::Matrix<T, 2, 3> expected{{T(16), T(27), T(40)}, {T(55), T(72), T(91)}};

  // RealMatrix-RealMatrix
  slp::RealMatrix<T> result1 = slp::cwise_transform(A, B, std::multiplies<>{});
  CHECK(result1.value() == expected);

  // RealMatrix-Eigen
  slp::RealMatrix<T> result2 =
      slp::cwise_transform(A, B_value, std::multiplies<>{});
  CHECK(result2.value() == expected);

  // Eigen-RealMatrix
  slp::RealMatrix<T> result3 =
      slp::cwise_transform(A_value, B, std::multiplies<>{});
  CHECK(result3.value() == expected);

  // RealSubmatrix-RealSubmatrix
  slp::RealMatrix<T> result4 = slp::cwise_transform(
      A.block(0, 0, 2, 2), B.block(0, 1, 2, 2), std::multiplies<>{});
  CHECK(result4.value() == Eigen::Matrix2<T>{{T(18), T(30)}, {T(60), T(78)}});

  // RealSubmatrix-Eigen diagonal matrix
  Eigen::DiagonalMatrix<T, 2> D{T(2), T(3)};
  slp::RealMatrix<T> result5 =
      slp::cwise_transform(A.block(0, 0, 2, 2), D, std::plus<>{});
  CHECK(result5.value() == Eigen::Matrix2<T>{{T(4), T(3)}, {T(5), T(9)}});
}

TEMPLATE_TEST_CASE("RealMatrix - block() free function", "[RealMatrix]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::RealMatrix<T> A{{T(1), T(2), T(3)}, {T(4), T(5), T(6)}};
  slp::RealMatrix<T> B{{T(7)}, {T(8)}};

  slp::RealMatrix<T> mat1 = slp::block({{A, B}});
  Eigen::Matrix<T, 2, 4> expected1{{T(1), T(2), T(3), T(7)},
                                   {T(4), T(5), T(6), T(8)}};
  CHECK(mat1.rows() == 2);
  CHECK(mat1.cols() == 4);
  CHECK(mat1.value() == expected1);

  slp::RealMatrix<T> C{{T(9), T(10), T(11), T(12)}};

  slp::RealMatrix<T> mat2 = slp::block({{A, B}, {C}});
  Eigen::Matrix<T, 3, 4> expected2{{T(1), T(2), T(3), T(7)},
                                   {T(4), T(5), T(6), T(8)},
                                   {T(9), T(10), T(11), T(12)}};
  CHECK(mat2.rows() == 3);
  CHECK(mat2.cols() == 4);
  CHECK(mat2.value() == expected2);

  slp::RealMatrix<T> mat3 = slp::block<T>(
      std::initializer_list<std::initializer_list<slp::RealMatrix<T>>>{});
  CHECK(mat3.rows() == 0);
  CHECK(mat3.cols() == 0);

  // Row vector, column vector, and matrix blocks
  slp::RealVector<T> v{{T(7)}, {T(8)}};
  slp::RealRowVector<T> r{{T(9), T(10), T(11), T(12)}};
  static_assert(
      std::same_as<decltype(slp::block({{A, v}, {r}})), slp::RealMatrix<T>>);
  CHECK(slp::block({{A, v}, {r}}).value() == expected2);
  CHECK(slp::block({{v, v}}).value() == slp::block({{B, B}}).value());

  // Blocks that convert to RealMatrix
  CHECK(slp::block<T>({{A, B.value()}, {A.row(0), slp::Real{T(4)}}}).value() ==
        slp::block({{A, B}, {slp::RealMatrix<T>{{T(1), T(2), T(3), T(4)}}}})
            .value());
}

template <typename T>
void check_solve(slp::RealMatrix<T> A, slp::RealMatrix<T> B) {
  constexpr T ε = std::numeric_limits<T>::epsilon();

  INFO(std::format("solve(A, B) {}x{}", A.rows(), A.cols()));

  auto X = solve(A, B);

  CHECK(X.rows() == A.cols());
  CHECK(X.cols() == B.cols());

  auto A_value = A.value();
  auto B_value = B.value();
  auto X_value = X.value();

  if (A.rows() > A.cols()) {
    // AX = B is overdetermined, so X minimizes ‖AX − B‖ and satisfies the
    // normal equations Aᵀ(AX − B) = 0
    T residual = (A_value.transpose() * (A_value * X_value - B_value)).norm();
    CHECK(residual <= T(16) * ε * A_value.norm() *
                          (A_value.norm() * X_value.norm() + B_value.norm()));
  } else {
    // AX = B is square or underdetermined, so X solves it exactly up to the
    // residual bound of a backward-stable solve
    T residual = (A_value * X_value - B_value).norm();
    CHECK(residual <= T(8) * ε * A_value.norm() * X_value.norm());
  }

  if (A.rows() < A.cols()) {
    // HouseholderQR solves an underdetermined system with R's leading
    // A.rows() x A.rows() block and sets the remaining entries to zero
    CHECK(X_value.bottomRows(A.cols() - A.rows()).isZero(T(0)));
  }
}

TEMPLATE_TEST_CASE("RealMatrix - block_diag() free function", "[RealMatrix]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::RealMatrix<T> A{{T(1), T(2)}, {T(3), T(4)}};
  slp::RealMatrix<T> B{{T(5), T(6)}};
  slp::RealMatrix<T> C{{T(7)}};

  slp::RealMatrix<T> mat1 = slp::block_diag(A, B, C);
  Eigen::Matrix<T, 4, 5> expected1{{T(1), T(2), T(0), T(0), T(0)},
                                   {T(3), T(4), T(0), T(0), T(0)},
                                   {T(0), T(0), T(5), T(6), T(0)},
                                   {T(0), T(0), T(0), T(0), T(7)}};
  CHECK(mat1.rows() == 4);
  CHECK(mat1.cols() == 5);
  CHECK(mat1.value() == expected1);

  // Constant blocks give a constant matrix
  for (const auto& elem : mat1) {
    CHECK(elem.type() == slp::ExpressionType::CONSTANT);
  }

  // Vector blocks
  slp::RealMatrix<T> mat2 =
      slp::block_diag(slp::RealVector<T>{{T(1)}, {T(2)}}, B);
  Eigen::Matrix<T, 3, 3> expected2{
      {T(1), T(0), T(0)}, {T(2), T(0), T(0)}, {T(0), T(5), T(6)}};
  CHECK(mat2.value() == expected2);

  // Scalar, Eigen, and submatrix blocks
  slp::RealMatrix<T> mat3 = slp::block_diag(
      slp::Real{T(8)}, Eigen::Matrix<T, 2, 1>{{T(9)}, {T(10)}}.asDiagonal(),
      Eigen::Matrix<T, 1, 2>{{T(11), T(12)}}, A.block(1, 0, 1, 2));
  Eigen::Matrix<T, 5, 7> expected3{{T(8), T(0), T(0), T(0), T(0), T(0), T(0)},
                                   {T(0), T(9), T(0), T(0), T(0), T(0), T(0)},
                                   {T(0), T(0), T(10), T(0), T(0), T(0), T(0)},
                                   {T(0), T(0), T(0), T(11), T(12), T(0), T(0)},
                                   {T(0), T(0), T(0), T(0), T(0), T(3), T(4)}};
  CHECK(mat3.value() == expected3);
}

TEMPLATE_TEST_CASE("RealMatrix - solve() free function", "[RealMatrix]",
                   SCALAR_TYPES) {
  using T = TestType;

  // 1x1 special case
  check_solve(slp::RealMatrix<T>{{T(2)}}, slp::RealMatrix<T>{{T(5)}});

  // 2x2 special case
  check_solve(slp::RealMatrix<T>{{T(1), T(2)}, {T(3), T(4)}},
              slp::RealMatrix<T>{{T(5)}, {T(6)}});

  // 3x3 special case
  check_solve(
      slp::RealMatrix<T>{
          {T(1), T(2), T(3)}, {T(-4), T(-5), T(6)}, {T(7), T(8), T(9)}},
      slp::RealMatrix<T>{{T(10)}, {T(11)}, {T(12)}});

  // 4x4 special case
  check_solve(slp::RealMatrix<T>{{T(1), T(2), T(3), T(-4)},
                                 {T(-5), T(6), T(7), T(8)},
                                 {T(9), T(10), T(11), T(12)},
                                 {T(13), T(14), T(15), T(16)}},
              slp::RealMatrix<T>{{T(17)}, {T(18)}, {T(19)}, {T(20)}});

  // 5x5 general case
  check_solve(slp::RealMatrix<T>{{T(1), T(2), T(3), T(-4), T(5)},
                                 {T(-5), T(6), T(7), T(8), T(9)},
                                 {T(9), T(10), T(11), T(12), T(13)},
                                 {T(13), T(14), T(15), T(16), T(17)},
                                 {T(17), T(18), T(19), T(20), T(21)}},
              slp::RealMatrix<T>{{T(21)}, {T(22)}, {T(23)}, {T(24)}, {T(25)}});

  // Overdetermined
  check_solve(slp::RealMatrix<T>{{T(1), T(2), T(3)},
                                 {T(-5), T(6), T(7)},
                                 {T(9), T(10), T(11)},
                                 {T(13), T(14), T(-15)},
                                 {T(17), T(18), T(19)}},
              slp::RealMatrix<T>{{T(21)}, {T(22)}, {T(23)}, {T(24)}, {T(25)}});

  // Underdetermined
  check_solve(slp::RealMatrix<T>{{T(1), T(2), T(3), T(-4), T(5)},
                                 {T(-5), T(6), T(7), T(8), T(9)},
                                 {T(9), T(10), T(11), T(12), T(13)}},
              slp::RealMatrix<T>{{T(21)}, {T(22)}, {T(23)}});

  // Eigen diagonal right-hand side
  slp::RealMatrix<T> A{{T(1), T(2)}, {T(3), T(4)}};
  Eigen::DiagonalMatrix<T, 2> D{T(5), T(6)};
  CHECK(slp::solve(A, D).value() ==
        slp::solve(A, slp::RealMatrix<T>{D}).value());
}

TEMPLATE_TEST_CASE("RealMatrix - Deduction", "[RealMatrix]", SCALAR_TYPES) {
  using T = TestType;

  static_assert(std::same_as<decltype(slp::Matrix{Eigen::Matrix2<T>{}}),
                             slp::RealMatrix<T>>);
  static_assert(std::same_as<decltype(slp::Matrix{Eigen::Matrix2<T>::Zero()}),
                             slp::RealMatrix<T>>);
  static_assert(
      std::same_as<decltype(slp::Matrix{Eigen::Vector2<T>{}.asDiagonal()}),
                   slp::RealMatrix<T>>);

  // Eigen vectors deduce vectors
  static_assert(std::same_as<decltype(slp::Matrix{Eigen::Vector2<T>{}}),
                             slp::RealVector<T>>);
  static_assert(std::same_as<decltype(slp::Matrix{Eigen::VectorX<T>{}}),
                             slp::RealVector<T>>);
  static_assert(std::same_as<decltype(slp::Matrix{Eigen::Vector2<T>::Zero()}),
                             slp::RealVector<T>>);
  static_assert(std::same_as<decltype(slp::Matrix{Eigen::RowVector2<T>{}}),
                             slp::RealRowVector<T>>);

#if __cpp_deduction_guides >= 201907L
  // The aliases deduce the same shapes as Matrix
  static_assert(std::same_as<decltype(slp::RealVector{Eigen::Vector2<T>{}}),
                             slp::RealVector<T>>);
  static_assert(
      std::same_as<decltype(slp::RealRowVector{Eigen::RowVector2<T>{}}),
                   slp::RealRowVector<T>>);
  static_assert(std::same_as<decltype(slp::RealMatrix{Eigen::Matrix2<T>{}}),
                             slp::RealMatrix<T>>);
  static_assert(std::same_as<decltype(slp::RealMatrix{Eigen::Vector2<T>{}}),
                             slp::RealVector<T>>);
  static_assert(std::same_as<decltype(slp::RealMatrix{Eigen::RowVector2<T>{}}),
                             slp::RealRowVector<T>>);
  static_assert(std::same_as<decltype(slp::RealMatrix{slp::RealVector<T>{}}),
                             slp::RealVector<T>>);
#endif
}
