// Copyright (c) Sleipnir contributors

#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <format>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <ranges>
#include <tuple>

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <catch2/catch_message.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/complex.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/slice.hpp>

#include "catch_matchers.hpp"
#include "scalar_types.hpp"

namespace {

using Complex = slp::Complex<double>;
using Matrix = slp::ComplexMatrix<double>;
using Vector = slp::ComplexVector<double>;
using RowVector = slp::ComplexRowVector<double>;
using Matrix11 = slp::Matrix<Complex, 1, 1>;
using RealMatrix = slp::RealMatrix<double>;
using RealVector = slp::RealVector<double>;

template <typename T>
using Shape =
    slp::Matrix<Complex, slp::detail::rows_v<T>, slp::detail::cols_v<T>>;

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
              decltype(lvalue<Matrix>() * lvalue<Eigen::Vector3cd>()), Vector>);
static_assert(
    std::same_as<decltype(lvalue<Matrix>() * lvalue<RealVector>()), Vector>);

// Sums have a dimension of 1 if either operand does
static_assert(
    std::same_as<decltype(lvalue<Vector>() + lvalue<Matrix>()), Vector>);
static_assert(
    std::same_as<decltype(lvalue<Matrix>() - lvalue<Eigen::RowVector2cd>()),
                 RowVector>);
static_assert(
    std::same_as<decltype(lvalue<Vector>() + lvalue<RealMatrix>()), Vector>);

// Transposes, views, and elementwise operations keep or swap the shape
static_assert(std::same_as<decltype(lvalue<Vector>().T()), RowVector>);
static_assert(std::same_as<decltype(lvalue<Vector>().H()), RowVector>);
static_assert(std::same_as<decltype(-lvalue<Vector>()), Vector>);
static_assert(
    std::same_as<decltype(lvalue<Vector>() * lvalue<Complex>()), Vector>);
static_assert(std::same_as<decltype(lvalue<Vector>().real()), RealVector>);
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
static_assert(std::convertible_to<Matrix11, Complex>);
static_assert(!std::convertible_to<Matrix, Complex>);
static_assert(!std::convertible_to<Vector, Complex>);
static_assert(std::constructible_from<Complex, Matrix>);

// A matrix whose type isn't 1x1 doesn't mix with Complexes in sums
static_assert(!Addable<Matrix, Complex>);
static_assert(!Addable<Complex, Matrix>);
static_assert(AddAssignable<Complex, Matrix11>);
static_assert(!AddAssignable<Complex, Matrix>);

// Operands must have matching scalar types
static_assert(!Addable<Complex, slp::Complex<float>>);
static_assert(!Addable<Matrix, slp::ComplexMatrix<float>>);

// Real matrices convert to complex matrices only explicitly
static_assert(!std::convertible_to<RealMatrix, Matrix>);
static_assert(std::constructible_from<Matrix, RealMatrix>);

namespace {

/// Returns a real matrix's entries times a complex number.
///
/// @tparam T Scalar type.
/// @tparam Rows Number of rows.
/// @tparam Cols Number of columns.
/// @param m The real matrix.
/// @param u The complex number.
/// @return The complex matrix.
template <typename T, int Rows, int Cols>
Eigen::Matrix<std::complex<T>, Rows, Cols> scaled(
    const Eigen::Matrix<T, Rows, Cols>& m, const std::complex<T>& u) {
  return m.template cast<std::complex<T>>() * u;
}

}  // namespace

TEMPLATE_TEST_CASE("ComplexMatrix - Construct from Eigen::MatrixBase",
                   "[ComplexMatrix]", FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  // Complex entries
  Eigen::Matrix<C, 2, 3> expected{
      {C{T(1), T(2)}, C{T(3), T(0)}, C{T(0), T(-1)}},
      {C{T(4), T(4)}, C{T(5), T(-5)}, C{T(6), T(1)}}};
  slp::ComplexMatrix<T> mat{expected};
  CHECK(mat.value() == expected);

  // Real entries
  Eigen::Matrix<T, 2, 3> real{{T(1), T(2), T(3)}, {T(4), T(5), T(6)}};
  slp::ComplexMatrix<T> mat2{real};
  CHECK(mat2.value() == real.template cast<C>());

  // Real and imaginary parts
  slp::ComplexMatrix<T> mat3{slp::RealMatrix<T>{real},
                             slp::RealMatrix<T>{Eigen::Matrix<T, 2, 3>{-real}}};
  CHECK(mat3.value() == scaled<T>(real, C{T(1), T(-1)}));
}

TEMPLATE_TEST_CASE("ComplexMatrix - Construct from Eigen::DiagonalBase",
                   "[ComplexMatrix]", FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  // Complex entries
  slp::ComplexMatrix<T> mat{Eigen::Vector3<C>{
      {C{T(1), T(1)}, C{T(2), T(0)},
       C{T(0), T(-3)}}}.asDiagonal()};
  CHECK(mat.value() ==
        Eigen::Matrix3<C>{{C{T(1), T(1)}, C{T(0), T(0)}, C{T(0), T(0)}},
                          {C{T(0), T(0)}, C{T(2), T(0)}, C{T(0), T(0)}},
                          {C{T(0), T(0)}, C{T(0), T(0)}, C{T(0), T(-3)}}});

  // Real entries
  slp::ComplexMatrix<T> mat2{
      Eigen::Vector3<T>{{T(1), T(2), T(3)}}.asDiagonal()};
  CHECK(mat2.value() == Eigen::Matrix3<T>{{T(1), T(0), T(0)},
                                          {T(0), T(2), T(0)},
                                          {T(0), T(0), T(3)}}
                            .template cast<C>());
}

TEMPLATE_TEST_CASE("ComplexMatrix - Assignment to default", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  slp::ComplexMatrix<T> mat;

  CHECK(mat.rows() == 0);
  CHECK(mat.cols() == 0);

  mat = slp::ComplexMatrix<T>{2, 2};

  CHECK(mat.rows() == 2);
  CHECK(mat.cols() == 2);
  CHECK(mat[0, 0].value() == C{T(0), T(0)});
  CHECK(mat[0, 1].value() == C{T(0), T(0)});
  CHECK(mat[1, 0].value() == C{T(0), T(0)});
  CHECK(mat[1, 1].value() == C{T(0), T(0)});

  mat[0, 0] = C{T(1), T(1)};
  mat[0, 1] = C{T(2), T(-2)};
  mat[1, 0] = T(3);
  mat[1, 1] = C{T(0), T(4)};

  CHECK(mat[0, 0].value() == C{T(1), T(1)});
  CHECK(mat[0, 1].value() == C{T(2), T(-2)});
  CHECK(mat[1, 0].value() == C{T(3), T(0)});
  CHECK(mat[1, 1].value() == C{T(0), T(4)});
}

TEMPLATE_TEST_CASE("ComplexMatrix - Assignment aliasing", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  slp::ComplexMatrix<T> A{{C{T(1), T(1)}, C{T(2), T(0)}},
                          {C{T(3), T(-1)}, C{T(0), T(4)}}};
  slp::ComplexMatrix<T> B{{C{T(5), T(0)}, C{T(6), T(6)}},
                          {C{T(0), T(-7)}, C{T(8), T(1)}}};

  // A and B initially contain different values
  Eigen::Matrix2<C> expected_A{{C{T(1), T(1)}, C{T(2), T(0)}},
                               {C{T(3), T(-1)}, C{T(0), T(4)}}};
  Eigen::Matrix2<C> expected_B{{C{T(5), T(0)}, C{T(6), T(6)}},
                               {C{T(0), T(-7)}, C{T(8), T(1)}}};
  CHECK(A.value() == expected_A);
  CHECK(B.value() == expected_B);

  // Make A point to B's storage
  A = B;
  CHECK(A.value() == expected_B);
  CHECK(B.value() == expected_B);

  // Changes to B should be reflected in A
  B[0, 0].set_value(C{T(2), T(-2)});
  expected_B(0, 0) = C{T(2), T(-2)};
  CHECK(A.value() == expected_B);
  CHECK(B.value() == expected_B);
}

TEMPLATE_TEST_CASE("ComplexMatrix - block() member function", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  const C u{T(1), T(-1)};

  slp::ComplexMatrix<T> A{scaled<T>(
      Eigen::Matrix3<T>{
          {T(1), T(2), T(3)}, {T(4), T(5), T(6)}, {T(7), T(8), T(9)}},
      u)};

  // Block assignment
  A.block(1, 1, 2, 2) =
      scaled<T>(Eigen::Matrix2<T>{{T(10), T(11)}, {T(12), T(13)}}, u);

  CHECK(A.value() == scaled<T>(Eigen::Matrix3<T>{{T(1), T(2), T(3)},
                                                 {T(4), T(10), T(11)},
                                                 {T(7), T(12), T(13)}},
                               u));

  // Block-of-block assignment
  A.block(1, 1, 2, 2).block(1, 1, 1, 1) = T(14) * u;

  CHECK(A.value() == scaled<T>(Eigen::Matrix3<T>{{T(1), T(2), T(3)},
                                                 {T(4), T(10), T(11)},
                                                 {T(7), T(12), T(14)}},
                               u));
}

TEMPLATE_TEST_CASE("ComplexMatrix - Slicing", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  const C u{T(1), T(-1)};

  slp::ComplexMatrix<T> mat{
      scaled<T>(Eigen::Matrix4<T>{{T(1), T(2), T(3), T(4)},
                                  {T(5), T(6), T(7), T(8)},
                                  {T(9), T(10), T(11), T(12)},
                                  {T(13), T(14), T(15), T(16)}},
                u)};
  CHECK(mat.rows() == 4);
  CHECK(mat.cols() == 4);

  // Single-arg index operator on full matrix
  for (int i = 0; i < mat.rows() * mat.cols(); ++i) {
    CHECK(mat[i].value() == T(i + 1) * u);
  }

  // Slice from start
  {
    auto s = mat[slp::from(1), slp::from(2)];
    CHECK(s.rows() == 3);
    CHECK(s.cols() == 2);
    // Single-arg index operator on forward slice
    CHECK(s[0].value() == T(7) * u);
    CHECK(s[1].value() == T(8) * u);
    CHECK(s[2].value() == T(11) * u);
    CHECK(s[3].value() == T(12) * u);
    CHECK(s[4].value() == T(15) * u);
    CHECK(s[5].value() == T(16) * u);
    // Double-arg index operator on forward slice
    CHECK(s[0, 0].value() == T(7) * u);
    CHECK(s[0, 1].value() == T(8) * u);
    CHECK(s[1, 0].value() == T(11) * u);
    CHECK(s[1, 1].value() == T(12) * u);
    CHECK(s[2, 0].value() == T(15) * u);
    CHECK(s[2, 1].value() == T(16) * u);
  }

  // Slice from end
  {
    auto s = mat[slp::from(-1), slp::from(-2)];
    CHECK(s.rows() == 1);
    CHECK(s.cols() == 2);
    // Single-arg index operator on reverse slice
    CHECK(s[0].value() == T(15) * u);
    CHECK(s[1].value() == T(16) * u);
    // Double-arg index operator on reverse slice
    CHECK(s[0, 0].value() == T(15) * u);
    CHECK(s[0, 1].value() == T(16) * u);
  }

  // Slice from start with step of 2
  {
    auto s = mat[slp::all, slp::all.stride(2)];
    CHECK(s.rows() == 4);
    CHECK(s.cols() == 2);
    CHECK(s.value() ==
          scaled<T>(
              Eigen::Matrix<T, 4, 2>{
                  {T(1), T(3)}, {T(5), T(7)}, {T(9), T(11)}, {T(13), T(15)}},
              u));
  }

  // Slice from end with negative step for row and column
  {
    auto s = mat[slp::all.stride(-1), slp::all.stride(-2)];
    CHECK(s.rows() == 4);
    CHECK(s.cols() == 2);
    CHECK(s.value() ==
          scaled<T>(
              Eigen::Matrix<T, 4, 2>{
                  {T(16), T(14)}, {T(12), T(10)}, {T(8), T(6)}, {T(4), T(2)}},
              u));
  }

  // Slice from start and column -1
  {
    auto s = mat[slp::from(1), -1];
    CHECK(s.rows() == 3);
    CHECK(s.cols() == 1);
    CHECK(s.value() ==
          scaled<T>(Eigen::Vector3<T>{{T(8)}, {T(12)}, {T(16)}}, u));
  }

  // Slice from start and column -2
  {
    auto s = mat[slp::from(1), -2];
    CHECK(s.rows() == 3);
    CHECK(s.cols() == 1);
    CHECK(s.value() ==
          scaled<T>(Eigen::Vector3<T>{{T(7)}, {T(11)}, {T(15)}}, u));
  }

  // Block assignment
  {
    auto s = mat[slp::all.stride(2), slp::all.stride(2)];
    CHECK(s.rows() == 2);
    CHECK(s.cols() == 2);
    s = scaled<T>(Eigen::Matrix2<T>{{T(17), T(18)}, {T(19), T(20)}}, u);
    CHECK(mat.value() ==
          scaled<T>(Eigen::Matrix4<T>{{T(17), T(2), T(18), T(4)},
                                      {T(5), T(6), T(7), T(8)},
                                      {T(19), T(10), T(20), T(12)},
                                      {T(13), T(14), T(15), T(16)}},
                    u));
  }

  // Vector slice assignment
  {
    slp::ComplexVector<T> v{
        scaled<T>(Eigen::Vector4<T>{{T(1)}, {T(2)}, {T(3)}, {T(4)}}, u)};
    auto s = v[slp::last(3).stride(-2)];
    CHECK(s.rows() == 2);
    CHECK(s.cols() == 1);
    CHECK(s.value() == scaled<T>(Eigen::Vector2<T>{{T(4)}, {T(2)}}, u));
    s = scaled<T>(Eigen::Vector2<T>{{T(5)}, {T(6)}}, u);
    CHECK(v.value() ==
          scaled<T>(Eigen::Vector4<T>{{T(1)}, {T(6)}, {T(3)}, {T(5)}}, u));
  }
}

TEMPLATE_TEST_CASE("ComplexMatrix - Subslicing", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  const C u{T(1), T(-1)};

  // Block-of-block assignment (row skip forward)
  {
    slp::ComplexMatrix<T> mat{5, 5};
    auto s =
        mat[slp::all.stride(2), slp::all][slp::range(1, 3), slp::range(1, 4)];
    CHECK(s.rows() == 2);
    CHECK(s.cols() == 3);
    s = scaled<T>(
        Eigen::Matrix<T, 2, 3>{{T(1), T(2), T(3)}, {T(4), T(5), T(6)}}, u);

    CHECK(mat.value() ==
          scaled<T>(Eigen::Matrix<T, 5, 5>{{T(0), T(0), T(0), T(0), T(0)},
                                           {T(0), T(0), T(0), T(0), T(0)},
                                           {T(0), T(1), T(2), T(3), T(0)},
                                           {T(0), T(0), T(0), T(0), T(0)},
                                           {T(0), T(4), T(5), T(6), T(0)}},
                    u));
  }

  // Block-of-block assignment (row skip backward)
  {
    slp::ComplexMatrix<T> mat{5, 5};
    auto s = mat[slp::all.stride(-2), slp::all.stride(-1)]
                [slp::range(1, 3), slp::range(1, 4)];
    CHECK(s.rows() == 2);
    CHECK(s.cols() == 3);
    s = scaled<T>(
        Eigen::Matrix<T, 2, 3>{{T(1), T(2), T(3)}, {T(4), T(5), T(6)}}, u);

    CHECK(mat.value() ==
          scaled<T>(Eigen::Matrix<T, 5, 5>{{T(0), T(6), T(5), T(4), T(0)},
                                           {T(0), T(0), T(0), T(0), T(0)},
                                           {T(0), T(3), T(2), T(1), T(0)},
                                           {T(0), T(0), T(0), T(0), T(0)},
                                           {T(0), T(0), T(0), T(0), T(0)}},
                    u));
  }

  // Block-of-block assignment (column skip forward)
  {
    slp::ComplexMatrix<T> mat{5, 5};
    auto s =
        mat[slp::all, slp::all.stride(2)][slp::range(1, 4), slp::range(1, 3)];
    CHECK(s.rows() == 3);
    CHECK(s.cols() == 2);
    s = scaled<T>(
        Eigen::Matrix<T, 3, 2>{{T(1), T(2)}, {T(3), T(4)}, {T(5), T(6)}}, u);

    CHECK(mat.value() ==
          scaled<T>(Eigen::Matrix<T, 5, 5>{{T(0), T(0), T(0), T(0), T(0)},
                                           {T(0), T(0), T(1), T(0), T(2)},
                                           {T(0), T(0), T(3), T(0), T(4)},
                                           {T(0), T(0), T(5), T(0), T(6)},
                                           {T(0), T(0), T(0), T(0), T(0)}},
                    u));
  }

  // Block-of-block assignment (column skip backward)
  {
    slp::ComplexMatrix<T> mat{5, 5};
    auto s = mat[slp::all.stride(-1), slp::all.stride(-2)]
                [slp::range(1, 4), slp::range(1, 3)];
    CHECK(s.rows() == 3);
    CHECK(s.cols() == 2);
    s = scaled<T>(
        Eigen::Matrix<T, 3, 2>{{T(1), T(2)}, {T(3), T(4)}, {T(5), T(6)}}, u);

    CHECK(mat.value() ==
          scaled<T>(Eigen::Matrix<T, 5, 5>{{T(0), T(0), T(0), T(0), T(0)},
                                           {T(6), T(0), T(5), T(0), T(0)},
                                           {T(4), T(0), T(3), T(0), T(0)},
                                           {T(2), T(0), T(1), T(0), T(0)},
                                           {T(0), T(0), T(0), T(0), T(0)}},
                    u));
  }
}

TEMPLATE_TEST_CASE("ComplexMatrix - Const subslicing", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  const C u{T(1), T(-1)};

  slp::ComplexMatrix<T> mat{
      scaled<T>(Eigen::Matrix4<T>{{T(1), T(2), T(3), T(4)},
                                  {T(5), T(6), T(7), T(8)},
                                  {T(9), T(10), T(11), T(12)},
                                  {T(13), T(14), T(15), T(16)}},
                u)};
  const auto sub = mat.block(1, 0, 3, 4);

  CHECK(slp::ComplexMatrix<T>{sub.block(1, 1, 2, 2)}.value() ==
        scaled<T>(Eigen::Matrix2<T>{{T(10), T(11)}, {T(14), T(15)}}, u));
  CHECK(slp::ComplexMatrix<T>{
            sub[slp::range(0, 3).stride(2), slp::range(1, 4).stride(2)]}
            .value() ==
        scaled<T>(Eigen::Matrix2<T>{{T(6), T(8)}, {T(14), T(16)}}, u));
  CHECK(slp::ComplexMatrix<T>{sub.row(2)}.value() ==
        scaled<T>(Eigen::Matrix<T, 1, 4>{{T(13), T(14), T(15), T(16)}}, u));
  CHECK(slp::ComplexMatrix<T>{sub.col(3)}.value() ==
        scaled<T>(Eigen::Matrix<T, 3, 1>{{T(8)}, {T(12)}, {T(16)}}, u));

  const auto col = mat.col(2);
  CHECK(slp::ComplexMatrix<T>{col[slp::range(1, 3)]}.value() ==
        scaled<T>(Eigen::Matrix<T, 2, 1>{{T(7)}, {T(11)}}, u));
}

TEMPLATE_TEST_CASE("ComplexMatrix - Dense matrix multiplication",
                   "[ComplexMatrix]", FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  Eigen::Matrix3<C> A_dense{{C{T(1), T(1)}, C{T(0), T(0)}, C{T(2), T(0)}},
                            {C{T(0), T(0)}, C{T(3), T(-1)}, C{T(0), T(0)}},
                            {C{T(-1), T(0)}, C{T(0), T(0)}, C{T(4), T(2)}}};
  slp::ComplexMatrix<T> A{A_dense};

  Eigen::Matrix<C, 3, 2> B_dense{{C{T(1), T(0)}, C{T(2), T(1)}},
                                 {C{T(3), T(-2)}, C{T(4), T(0)}},
                                 {C{T(0), T(5)}, C{T(6), T(0)}}};
  slp::ComplexMatrix<T> B{B_dense};

  // ComplexMatrix-ComplexMatrix
  CHECK((A * B).value() == A_dense * B_dense);
  CHECK((B.T() * A).value() == B_dense.transpose() * A_dense);
  CHECK((A * B.col(0)).value() == A_dense * B_dense.col(0));

  // Eigen-ComplexMatrix
  CHECK((A_dense * B).value() == A_dense * B_dense);
  CHECK((A_dense.transpose() * B).value() == A_dense.transpose() * B_dense);
  CHECK((A_dense * B.col(0)).value() == A_dense * B_dense.col(0));

  // ComplexMatrix-Eigen
  CHECK((A * B_dense).value() == A_dense * B_dense);
  CHECK((B.T() * A_dense).value() == B_dense.transpose() * A_dense);
  CHECK((A * B_dense.col(0)).value() == A_dense * B_dense.col(0));

  // Real matrices
  Eigen::Matrix3<T> R_dense{
      {T(1), T(2), T(0)}, {T(0), T(1), T(-1)}, {T(3), T(0), T(1)}};
  slp::RealMatrix<T> R{R_dense};
  CHECK((R * B).value() == R_dense.template cast<C>() * B_dense);
  CHECK((R_dense * B).value() == R_dense.template cast<C>() * B_dense);
  CHECK((R * B_dense).value() == R_dense.template cast<C>() * B_dense);
  CHECK((R.block(0, 0, 3, 3) * B_dense).value() ==
        R_dense.template cast<C>() * B_dense);
  CHECK((B_dense.transpose() * R).value() ==
        B_dense.transpose() * R_dense.template cast<C>());
  CHECK((B_dense.transpose() * R.block(0, 0, 3, 3)).value() ==
        B_dense.transpose() * R_dense.template cast<C>());
  CHECK((B.T() * R).value() ==
        B_dense.transpose() * R_dense.template cast<C>());

  // ComplexMatrix-scalar
  const C w{T(3), T(-1)};
  CHECK((B * w).value() == B_dense * w);
  CHECK((w * B).value() == w * B_dense);
  CHECK((B * T(2)).value() == B_dense * T(2));
  CHECK((T(2) * B).value() == T(2) * B_dense);
  CHECK((B.col(0) * w).value() == B_dense.col(0) * w);
  CHECK((R * w).value() == R_dense.template cast<C>() * w);

  slp::Complex z{w};
  CHECK((B * z).value() == B_dense * w);
  CHECK((z * B).value() == w * B_dense);
  CHECK((R * z).value() == R_dense.template cast<C>() * w);
}

TEMPLATE_TEST_CASE("ComplexMatrix - Sparse matrix multiplication",
                   "[ComplexMatrix]", FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  Eigen::Matrix3<C> A_dense{{C{T(1), T(1)}, C{T(0), T(0)}, C{T(2), T(0)}},
                            {C{T(0), T(0)}, C{T(3), T(-1)}, C{T(0), T(0)}},
                            {C{T(-1), T(0)}, C{T(0), T(0)}, C{T(4), T(2)}}};
  Eigen::SparseMatrix<C> A = A_dense.sparseView();

  Eigen::Matrix<C, 3, 2> B_dense{{C{T(1), T(0)}, C{T(2), T(1)}},
                                 {C{T(3), T(-2)}, C{T(4), T(0)}},
                                 {C{T(0), T(5)}, C{T(6), T(0)}}};
  slp::ComplexMatrix<T> B{B_dense};

  CHECK((A * B).value() == A_dense * B_dense);
  CHECK((B.T() * A).value() == B_dense.transpose() * A_dense);
  CHECK((A.transpose() * B).value() == A_dense.transpose() * B_dense);
  CHECK((A * B.col(0)).value() == A_dense * B_dense.col(0));

  Eigen::SparseMatrix<C, Eigen::RowMajor> A_row_major = A;
  CHECK((A_row_major * B).value() == A_dense * B_dense);

  // Real sparse matrices
  Eigen::Matrix3<T> R_dense{
      {T(1), T(0), T(2)}, {T(0), T(3), T(0)}, {T(-1), T(0), T(4)}};
  Eigen::SparseMatrix<T> R = R_dense.sparseView();
  CHECK((R * B).value() == R_dense.template cast<C>() * B_dense);
  CHECK((B.T() * R).value() ==
        B_dense.transpose() * R_dense.template cast<C>());
}

TEMPLATE_TEST_CASE("ComplexMatrix - Diagonal matrix multiplication",
                   "[ComplexMatrix]", FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  Eigen::Vector3<C> d{C{T(2), T(1)}, C{T(0), T(-3)}, C{T(4), T(0)}};
  Eigen::Matrix3<C> D_dense = d.asDiagonal();

  Eigen::Matrix<C, 3, 2> B_dense{{C{T(1), T(0)}, C{T(2), T(1)}},
                                 {C{T(3), T(-2)}, C{T(4), T(0)}},
                                 {C{T(0), T(5)}, C{T(6), T(0)}}};
  slp::ComplexMatrix<T> B{B_dense};

  CHECK((d.asDiagonal() * B).value() == D_dense * B_dense);
  CHECK((B.T() * d.asDiagonal()).value() == B_dense.transpose() * D_dense);
  CHECK((d.asDiagonal() * B.col(0)).value() == D_dense * B_dense.col(0));

  // Real diagonal matrices
  Eigen::Vector3<T> r{T(2), T(-3), T(4)};
  Eigen::Matrix3<C> R_dense = r.template cast<C>().asDiagonal();
  CHECK((r.asDiagonal() * B).value() == R_dense * B_dense);
  CHECK((B.T() * r.asDiagonal()).value() == B_dense.transpose() * R_dense);

  // Complex diagonal matrix and real autodiff matrix
  Eigen::Matrix<T, 3, 2> A_dense{{T(1), T(2)}, {T(3), T(4)}, {T(5), T(6)}};
  slp::RealMatrix<T> A{A_dense};
  CHECK((d.asDiagonal() * A).value() == D_dense * A_dense.template cast<C>());
  CHECK((A.T() * d.asDiagonal()).value() ==
        A_dense.transpose().template cast<C>() * D_dense);
}

TEMPLATE_TEST_CASE("ComplexMatrix - Compound assignment operators",
                   "[ComplexMatrix]", FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  const C u{T(1), T(-1)};
  const Eigen::Matrix2<C> A_value =
      scaled<T>(Eigen::Matrix2<T>{{T(1), T(2)}, {T(3), T(4)}}, u);

  slp::ComplexMatrix<T> A1{{u}};
  slp::ComplexMatrix<T> A2{A_value};
  const slp::ComplexMatrix<T> B{A_value};
  const Eigen::DiagonalMatrix<C, 2> D{C{T(2), T(1)}, C{T(0), T(3)}};
  const Eigen::Matrix2<C> D_value = D;
  const C b{T(0), T(2)};

  // ComplexMatrix matrix-matrix operators
  A2 += B;
  CHECK(A2.value() == A_value + A_value);
  A2 -= B;
  CHECK(A2.value() == A_value);
  A2 *= B;
  CHECK(A2.value() == A_value * A_value);
  A2.set_value(A_value);

  // ComplexSubmatrix matrix-matrix operators
  A2.block(0, 0, A2.rows(), A2.cols()) += B;
  CHECK(A2.value() == A_value + A_value);
  A2.block(0, 0, A2.rows(), A2.cols()) -= B;
  CHECK(A2.value() == A_value);
  A2.block(0, 0, A2.rows(), A2.cols()) *= B;
  CHECK(A2.value() == A_value * A_value);
  A2.set_value(A_value);

  // ComplexMatrix-Eigen diagonal matrix operators
  A2 += D;
  CHECK(A2.value() == A_value + D_value);
  A2 -= D;
  CHECK(A2.value() == A_value);
  A2 *= D;
  CHECK(A2.value() == A_value * D_value);
  A2.set_value(A_value);

  // ComplexSubmatrix-Eigen diagonal matrix operators
  A2.block(0, 0, A2.rows(), A2.cols()) += D;
  CHECK(A2.value() == A_value + D_value);
  A2.block(0, 0, A2.rows(), A2.cols()) -= D;
  CHECK(A2.value() == A_value);
  A2.block(0, 0, A2.rows(), A2.cols()) *= D;
  CHECK(A2.value() == A_value * D_value);
  A2.set_value(A_value);

  // ComplexMatrix matrix-scalar operators
  A1 += b;
  CHECK(A1.value() == Eigen::Matrix<C, 1, 1>{{u + b}});
  A1 -= b;
  CHECK(A1.value() == Eigen::Matrix<C, 1, 1>{{u}});
  A2 *= b;
  CHECK(A2.value() == A_value * b);
  A2 /= b;
  CHECK(A2.value() == A_value);

  // ComplexSubmatrix matrix-scalar operators
  Eigen::Matrix2<C> expected = A_value;
  expected(0, 0) += b;
  A2.block(0, 0, 1, 1) += b;
  CHECK(A2.value() == expected);
  A2.block(0, 0, 1, 1) -= b;
  CHECK(A2.value() == A_value);
  A2.block(0, 0, A2.rows(), A2.cols()) *= b;
  CHECK(A2.value() == A_value * b);
  A2.block(0, 0, A2.rows(), A2.cols()) /= b;
  CHECK(A2.value() == A_value);
}

TEMPLATE_TEST_CASE("ComplexMatrix - trace()", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  const C u{T(1), T(-1)};

  slp::ComplexMatrix<T> A{scaled<T>(
      Eigen::Matrix3<T>{
          {T(1), T(2), T(3)}, {T(4), T(5), T(6)}, {T(7), T(8), T(9)}},
      u)};

  CHECK(A.trace().value() == T(15) * u);

  // 1x1
  CHECK(A.block(2, 0, 1, 1).trace().value() == T(7) * u);

  // Block
  CHECK(A[slp::range(1, 3), slp::range(1, 3)].trace().value() == T(14) * u);
  CHECK(A.block(0, 1, 2, 2).trace().value() == T(8) * u);
}

TEMPLATE_TEST_CASE("ComplexMatrix - norm() and squared_norm()",
                   "[ComplexMatrix]", FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  const C u{T(1), T(-1)};

  slp::ComplexVector<T> v{scaled<T>(Eigen::Vector3<T>{T(2), T(-3), T(6)}, u)};

  // 1x1
  CHECK(v.block(1, 0, 1, 1).norm().value() == std::hypot(T(-3), T(3)));

  // Vector
  CHECK(v.squared_norm().value() == T(98));
  CHECK(v.norm().value() == std::sqrt(T(98)));

  // Frobenius norm of a matrix
  slp::ComplexMatrix<T> A{
      scaled<T>(Eigen::Matrix2<T>{{T(3), T(4)}, {T(0), T(12)}}, u)};
  CHECK(A.squared_norm().value() == T(338));
  CHECK(A.norm().value() == std::sqrt(T(338)));

  // Block
  CHECK(A.row(0).squared_norm().value() == T(50));
  CHECK(A.row(0).norm().value() == std::sqrt(T(50)));
  CHECK(A[slp::all, slp::range(1, 2)].squared_norm().value() == T(320));
}

TEMPLATE_TEST_CASE("ComplexMatrix - dot()", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  const C u{T(1), T(-1)};
  const C w{T(2), T(1)};

  // conj(u)w = (1 + i)(2 + i) = 1 + 3i
  slp::ComplexVector<T> a{scaled<T>(Eigen::Vector3<T>{T(2), T(1), T(-1)}, u)};
  const Eigen::Vector3<C> b =
      scaled<T>(Eigen::Vector3<T>{T(-1), T(3), T(2)}, w);

  CHECK(a.dot(b).value() == C{T(-1), T(-3)});

  // Conjugating this vector makes a ⋅ a its squared norm
  CHECK(a.dot(a).value() == C{T(12), T(0)});

  // Row vector
  CHECK(a.T().dot(b).value() == C{T(-1), T(-3)});

  // Vector slice
  CHECK(a[slp::first(2)].dot(b.head(2).eval()).value() == C{T(1), T(3)});
}

TEMPLATE_TEST_CASE("ComplexMatrix - Value", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  const C u{T(1), T(-1)};

  const Eigen::Matrix3<C> expected = scaled<T>(
      Eigen::Matrix3<T>{
          {T(1), T(2), T(3)}, {T(4), T(5), T(6)}, {T(7), T(8), T(9)}},
      u);
  slp::ComplexMatrix<T> A{expected};

  // Full matrix
  CHECK(A.value() == expected);
  CHECK(A.value(3) == T(4) * u);
  CHECK(A.value(1, 2) == T(6) * u);
  CHECK(A.T().value(3) == T(2) * u);

  // Block
  CHECK(A.block(1, 1, 2, 2).value() == expected.block(1, 1, 2, 2));
  CHECK(A.block(1, 1, 2, 2).value(2) == T(8) * u);
  CHECK(A.block(1, 1, 2, 2).value(0, 1) == T(6) * u);
  CHECK(A.T().block(1, 1, 2, 2).value(2) == T(6) * u);

  // Slice
  CHECK(A[slp::range(1, 3), slp::range(1, 3)].value() ==
        expected.block(1, 1, 2, 2));
  CHECK(A[slp::range(1, 3), slp::range(1, 3)].value(2) == T(8) * u);
  CHECK(A[slp::range(1, 3), slp::range(1, 3)].T().value(2) == T(6) * u);

  // Block-of-block
  CHECK(A.block(1, 1, 2, 2).block(0, 1, 2, 1).value() ==
        expected.block(1, 1, 2, 2).block(0, 1, 2, 1));
  CHECK(A.block(1, 1, 2, 2).block(0, 1, 2, 1).value(1) == T(9) * u);
  CHECK(A.block(1, 1, 2, 2).T().block(0, 1, 2, 1).value(1) == T(9) * u);

  // Slice-of-slice
  CHECK(A[slp::range(1, 3), slp::range(1, 3)][slp::all, slp::from(1)].value() ==
        expected.block(1, 1, 2, 2).block(0, 1, 2, 1));
  CHECK(A[slp::range(1, 3), slp::range(1, 3)][slp::all, slp::from(1)].value(
            1) == T(9) * u);
  CHECK(A[slp::range(1, 3), slp::range(1, 3)].T()[slp::all, slp::from(1)].value(
            1) == T(9) * u);
}

TEMPLATE_TEST_CASE("ComplexMatrix - to_eigen()", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  slp::ComplexMatrix<T> A{
      scaled<T>(Eigen::Matrix<T, 2, 3>{{T(1), T(2), T(3)}, {T(4), T(5), T(6)}},
                C{T(1), T(-1)})};
  auto eigen_A = A.to_eigen();

  CHECK(A.rows() == eigen_A.rows());
  CHECK(A.cols() == eigen_A.cols());

  for (int row = 0; row < A.rows(); ++row) {
    for (int col = 0; col < A.cols(); ++col) {
      CHECK(A.value(row, col) == eigen_A[row, col].value());
    }
  }
}

TEMPLATE_TEST_CASE("ComplexMatrix - Transposes and parts", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  Eigen::Matrix<C, 2, 3> value{{C{T(1), T(2)}, C{T(3), T(-1)}, C{T(0), T(1)}},
                               {C{T(-2), T(0)}, C{T(1), T(1)}, C{T(4), T(-3)}}};
  slp::ComplexMatrix<T> Z{value};

  // ComplexMatrix
  CHECK(Z.T().value() == value.transpose());
  CHECK(Z.conj().value() == value.conjugate());
  CHECK(Z.H().value() == value.adjoint());
  CHECK(Z.real().value() == value.real());
  CHECK(Z.imag().value() == value.imag());

  // ComplexSubmatrix
  auto sub_Z = Z.block(0, 1, 2, 2);
  auto sub_value = value.block(0, 1, 2, 2);
  CHECK(sub_Z.T().value() == sub_value.transpose());
  CHECK(sub_Z.conj().value() == sub_value.conjugate());
  CHECK(sub_Z.H().value() == sub_value.adjoint());
  CHECK(sub_Z.real().value() == sub_value.real());
  CHECK(sub_Z.imag().value() == sub_value.imag());
}

TEMPLATE_TEST_CASE("ComplexMatrix - cwise_transform()", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  // ComplexMatrix cwise_transform
  Eigen::Matrix<C, 2, 3> value{{C{T(1), T(2)}, C{T(3), T(-1)}, C{T(0), T(1)}},
                               {C{T(-2), T(0)}, C{T(1), T(1)}, C{T(4), T(-3)}}};
  slp::ComplexMatrix<T> A{value};

  slp::ComplexMatrix<T> result1 = A.cwise_transform(slp::conj<T>);

  // Don't modify original matrix
  CHECK(A.value() == value);

  CHECK(result1.value() == value.conjugate());

  // ComplexSubmatrix cwise_transform
  auto sub_A = A.block(0, 0, 2, 2);

  slp::ComplexMatrix<T> result2 = sub_A.cwise_transform(slp::conj<T>);

  // Don't modify original matrix
  CHECK(A.value() == value);
  CHECK(sub_A.value() == value.block(0, 0, 2, 2));

  CHECK(result2.value() == value.block(0, 0, 2, 2).conjugate());

  // Element type follows the operator's return type
  slp::RealMatrix<T> result3 = A.cwise_transform(slp::real<T>);
  CHECK(result3.value() == value.real());
}

TEMPLATE_TEST_CASE("ComplexMatrix - exp()", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;
  using std::exp;

  constexpr T ε = std::numeric_limits<T>::epsilon();

  // Scalar
  const C z{T(1), T(2)};
  auto A1 = slp::ComplexMatrix<T>{{z}};
  CHECK_THAT(A1.exp().value(),
             WithinRel(Eigen::Matrix<C, 1, 1>{exp(z)}, T(16) * ε));
  CHECK_THAT((A1[slp::all, slp::all].exp().value()),
             WithinRel(Eigen::Matrix<C, 1, 1>{exp(z)}, T(16) * ε));

  // exp(A) exp(−A) = I cancels terms as large as ‖exp(A)‖‖exp(−A)‖, so the
  // rounding error scales with that product instead of with I
  auto exp_product_margin = [&](const slp::ComplexMatrix<T>& A) {
    return T(8) * ε * A.exp().value().norm() * (-A).exp().value().norm();
  };

  for (const auto& value :
       {Eigen::Matrix2<C>{{C{T(0), T(1)}, C{T(1), T(0)}},
                          {C{T(0), T(0)}, C{T(-0.5), T(0.5)}}},
        Eigen::Matrix2<C>{{C{T(0), T(0)}, C{T(1), T(-1)}},
                          {C{T(0), T(0)}, C{T(10), T(0)}}},
        Eigen::Matrix2<C>{{C{T(2), T(1)}, C{T(3), T(0)}},
                          {C{T(0), T(4)}, C{T(5), T(-1)}}}}) {
    slp::ComplexMatrix<T> A{value};
    CHECK_THAT(A.exp().value() * (-A).exp().value(),
               WithinAbs(Eigen::Matrix2<C>::Identity(), exp_product_margin(A)));
    CHECK_THAT((A[slp::all, slp::all].exp().value() *
                (-A[slp::all, slp::all]).exp().value()),
               WithinAbs(Eigen::Matrix2<C>::Identity(), exp_product_margin(A)));
  }

  // Diagonal matrix
  Eigen::Vector2<C> d{{C{T(1), T(2)}, C{T(-1), T(0.5)}}};
  slp::ComplexMatrix<T> D{d.asDiagonal()};
  Eigen::Matrix2<C> expected_D =
      Eigen::Vector2<C>{{exp(d[0]), exp(d[1])}}.asDiagonal();
  CHECK_THAT(D.exp().value(),
             WithinAbs(expected_D, T(16) * ε * expected_D.norm()));

  // Real matrix
  Eigen::Matrix2<T> R{{T(2), T(3)}, {T(4), T(5)}};
  auto expected_R = slp::RealMatrix<T>{R}.exp().value();
  CHECK_THAT(
      slp::ComplexMatrix<T>{R}.exp().value(),
      WithinAbs(expected_R.template cast<C>(), T(16) * ε * expected_R.norm()));

  // Pascal matrix scaled by i
  //
  //    ([0   0   0   0   0   0   0])   [ 1    0    0    0    0   0  0]
  //    ([i   0   0   0   0   0   0])   [ i    1    0    0    0   0  0]
  //    ([0  2i   0   0   0   0   0])   [−1   2i    1    0    0   0  0]
  // exp([0   0  3i   0   0   0   0]) = [−i   −3   3i    1    0   0  0]
  //    ([0   0   0  4i   0   0   0])   [ 1  −4i   −6   4i    1   0  0]
  //    ([0   0   0   0  5i   0   0])   [ i    5 −10i  −10   5i   1  0]
  //    ([0   0   0   0   0  6i   0])   [−1   6i   15 −20i  −15  6i  1]
  const std::array<C, 4> i_powers{C{T(1), T(0)}, C{T(0), T(1)}, C{T(-1), T(0)},
                                  C{T(0), T(-1)}};
  auto pascal = slp::ComplexMatrix<T>::zero(7, 7);
  for (int col = 0; col < 6; ++col) {
    pascal[col + 1, col] = C{T(0), T(col + 1)};
  }
  Eigen::Matrix<T, 7, 7> binomial = Eigen::Matrix<T, 7, 7>::Zero();
  binomial.col(0).setConstant(T(1));
  for (int col = 1; col < 7; ++col) {
    for (int row = col; row < 7; ++row) {
      binomial[row, col] = binomial[row - 1, col - 1] + binomial[row - 1, col];
    }
  }
  Eigen::Matrix<C, 7, 7> expected_pascal = Eigen::Matrix<C, 7, 7>::Zero();
  for (int col = 0; col < 7; ++col) {
    for (int row = col; row < 7; ++row) {
      expected_pascal[row, col] =
          binomial[row, col] * i_powers[(row - col) % 4];
    }
  }
  CHECK_THAT(pascal.exp().value(), WithinRel(expected_pascal, T(32) * ε));
  CHECK_THAT((pascal[slp::all, slp::all].exp().value()),
             WithinRel(expected_pascal, T(32) * ε));
}

TEMPLATE_TEST_CASE("ComplexMatrix - Iterators", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  const C u{T(1), T(-1)};

  slp::ComplexMatrix<T> A{scaled<T>(
      Eigen::Matrix3<T>{
          {T(1), T(2), T(3)}, {T(4), T(5), T(6)}, {T(7), T(8), T(9)}},
      u)};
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
    CHECK(elem.value() == T(i) * u);
    ++i;
  }

  i = 9;
  for (auto& elem : A | std::views::reverse) {
    CHECK(elem.value() == T(i) * u);
    --i;
  }

  i = 8;
  for (auto& elem : sub_A) {
    CHECK(elem.value() == T(i) * u);
    ++i;
  }

  i = 9;
  for (auto& elem : sub_A | std::views::reverse) {
    CHECK(elem.value() == T(i) * u);
    --i;
  }
}

TEMPLATE_TEST_CASE("ComplexMatrix - identity() static function",
                   "[ComplexMatrix]", FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  auto A = slp::ComplexMatrix<T>::identity(3);

  CHECK(A.rows() == 3);
  CHECK(A.cols() == 3);

  CHECK(A.value() == Eigen::Matrix3<C>::Identity());
}

TEMPLATE_TEST_CASE("ComplexMatrix - zero() static function", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  auto A = slp::ComplexMatrix<T>::zero(2, 3);

  CHECK(A.rows() == 2);
  CHECK(A.cols() == 3);

  for (auto& elem : A) {
    CHECK(elem.value() == C{T(0), T(0)});
  }
}

TEMPLATE_TEST_CASE("ComplexMatrix - one() static function", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  auto A = slp::ComplexMatrix<T>::one(2, 3);

  CHECK(A.rows() == 2);
  CHECK(A.cols() == 3);

  for (auto& elem : A) {
    CHECK(elem.value() == C{T(1), T(0)});
  }
}

TEMPLATE_TEST_CASE("ComplexMatrix - constant() static function",
                   "[ComplexMatrix]", FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  auto A = slp::ComplexMatrix<T>::constant(2, 3, C{T(2), T(-1)});

  CHECK(A.rows() == 2);
  CHECK(A.cols() == 3);

  for (auto& elem : A) {
    CHECK(elem.value() == C{T(2), T(-1)});
  }
}

TEMPLATE_TEST_CASE("ComplexMatrix - Complex and Eigen matrix operators",
                   "[ComplexMatrix]", FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  constexpr T ε = std::numeric_limits<T>::epsilon();

  const slp::Complex z{C{T(2), T(1)}};
  const C w{T(2), T(1)};
  const Eigen::Matrix2<T> A{{T(1), T(2)}, {T(3), T(4)}};
  const Eigen::Matrix2<C> Z{{C{T(1), T(1)}, C{T(2), T(0)}},
                            {C{T(3), T(-1)}, C{T(0), T(4)}}};

  // Eigen matrices
  CHECK((A * z).value() == A.template cast<C>() * w);
  CHECK((z * A).value() == w * A.template cast<C>());
  CHECK((Z * z).value() == Z * w);
  CHECK((z * Z).value() == w * Z);
  CHECK_THAT((A / z).value(), WithinRel(A.template cast<C>() / w, T(4) * ε));
  CHECK_THAT((Z / z).value(), WithinRel(Z / w, T(4) * ε));

  // Eigen expressions
  CHECK(((Z + Z) * z).value() == (Z + Z) * w);
  CHECK((z * (Z * Z)).value() == w * (Z * Z));
  CHECK_THAT(((Z + Z) / z).value(), WithinRel((Z + Z) / w, T(4) * ε));

  // 1x1 ComplexMatrix divisor
  const slp::ComplexMatrix<T> W{Z};
  CHECK_THAT((W / slp::ComplexMatrix<T>{{z}}).value(),
             WithinRel(Z / w, T(4) * ε));

  // Eigen matrices of Complexes
  auto Z_eigen = W.to_eigen();
  CHECK((W + Z_eigen).value() == Z + Z);
  CHECK((Z_eigen - W).value() == Eigen::Matrix2<C>::Zero());
  CHECK((W * Z_eigen).value() == Z * Z);
  CHECK(bool{W == Z_eigen});

  // Eigen diagonal matrices
  const Eigen::DiagonalMatrix<T, 2> R{T(2), T(4)};
  const Eigen::DiagonalMatrix<C, 2> D{C{T(1), T(1)}, C{T(0), T(3)}};
  const Eigen::Matrix2<C> R_dense = Eigen::Matrix2<T>{R}.template cast<C>();
  const Eigen::Matrix2<C> D_dense = D;
  CHECK((R * z).value() == R_dense * w);
  CHECK((z * D).value() == w * D_dense);
  CHECK_THAT((D / z).value(), WithinRel(D_dense / w, T(4) * ε));
  CHECK((W + D).value() == Z + D_dense);
  CHECK((D + W).value() == D_dense + Z);
  CHECK((W - R).value() == Z - R_dense);
  CHECK((R - W).value() == R_dense - Z);
}

TEMPLATE_TEST_CASE("ComplexMatrix - Equality constraint", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  const std::array args{std::tuple{C{T(1), T(1)}, C{T(1), T(1)}},
                        std::tuple{C{T(1), T(1)}, C{T(1), T(2)}},
                        std::tuple{C{T(2), T(1)}, C{T(1), T(1)}}};

  // std::complex-ComplexMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{lhs == slp::ComplexMatrix<T>{{rhs}}} == (lhs == rhs));
  }

  // T-ComplexMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{lhs.real() == slp::ComplexMatrix<T>{{rhs}}} ==
          (C{lhs.real()} == rhs));
  }

  // Complex-ComplexMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Complex{lhs} == slp::ComplexMatrix<T>{{rhs}}} ==
          (lhs == rhs));
  }

  // Real-ComplexMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real{lhs.real()} == slp::ComplexMatrix<T>{{rhs}}} ==
          (C{lhs.real()} == rhs));
  }

  // ComplexMatrix-std::complex
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::ComplexMatrix<T>{{lhs}} == rhs} == (lhs == rhs));
  }

  // ComplexMatrix-T
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::ComplexMatrix<T>{{lhs}} == rhs.real()} ==
          (lhs == C{rhs.real()}));
  }

  // ComplexMatrix-Complex
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::ComplexMatrix<T>{{lhs}} == slp::Complex{rhs}} ==
          (lhs == rhs));
  }

  // ComplexMatrix-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::ComplexMatrix<T>{{lhs}} == slp::Real{rhs.real()}} ==
          (lhs == C{rhs.real()}));
  }

  // ComplexMatrix-ComplexMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::ComplexMatrix<T>{{lhs}} == slp::ComplexMatrix<T>{{rhs}}} ==
          (lhs == rhs));
  }

  // ComplexMatrix-RealMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::ComplexMatrix<T>{{lhs}} ==
               slp::RealMatrix<T>{{rhs.real()}}} == (lhs == C{rhs.real()}));
  }

  // ComplexMatrix-ComplexSubmatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::ComplexMatrix<T>{{lhs}} ==
               slp::ComplexMatrix<T>{{rhs}}.block(0, 0, 1, 1)} == (lhs == rhs));
  }

  // RealMatrix-std::complex
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::RealMatrix<T>{{lhs.real()}} == rhs} ==
          (C{lhs.real()} == rhs));
  }

  // RealMatrix-ComplexMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::RealMatrix<T>{{lhs.real()}} ==
               slp::ComplexMatrix<T>{{rhs}}} == (C{lhs.real()} == rhs));
  }

  // Eigen::MatrixX<std::complex<T>>-ComplexMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{Eigen::MatrixX<C>{{lhs}} == slp::ComplexMatrix<T>{{rhs}}} ==
          (lhs == rhs));
  }

  // Eigen::MatrixX<std::complex<T>>-ComplexSubmatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{Eigen::MatrixX<C>{{lhs}} ==
               slp::ComplexMatrix<T>{{rhs}}.block(0, 0, 1, 1)} == (lhs == rhs));
  }

  // ComplexMatrix-Eigen::MatrixX<std::complex<T>>
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::ComplexMatrix<T>{{lhs}} == Eigen::MatrixX<C>{{rhs}}} ==
          (lhs == rhs));
  }

  // ComplexSubmatrix-Eigen::MatrixX<std::complex<T>>
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::ComplexMatrix<T>{{lhs}}.block(0, 0, 1, 1) ==
               Eigen::MatrixX<C>{{rhs}}} == (lhs == rhs));
  }

  // RealMatrix-Eigen::MatrixX<std::complex<T>>
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::RealMatrix<T>{{lhs.real()}} == Eigen::MatrixX<C>{{rhs}}} ==
          (C{lhs.real()} == rhs));
  }

  // The constraints equate each entry's real and imaginary parts
  Eigen::Vector2<C> v{{C{T(1), T(-1)}, C{T(2), T(0.5)}}};
  slp::ComplexMatrix<T> V{v};
  CHECK((V == v).constraints.size() == 4);
  CHECK((v == V).constraints.size() == 4);
  CHECK((V == C{T(0), T(0)}).constraints.size() == 4);
  CHECK((V == V.conj().conj()).constraints.size() == 4);

  // A diagonal matrix's off-diagonal entries are zero
  const Eigen::DiagonalMatrix<C, 2> D{C{T(1), T(1)}, C{T(2), T(0)}};
  const slp::ComplexMatrix<T> D_dense{D};
  const slp::ComplexMatrix<T> ones = slp::ComplexMatrix<T>::one(2, 2);
  CHECK(bool{D_dense == D});
  CHECK(bool{D == D_dense});
  CHECK(!bool{D_dense + ones == D});
}

TEMPLATE_TEST_CASE("ComplexMatrix - cwise_transform() free function",
                   "[ComplexMatrix]", FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  Eigen::Matrix<C, 2, 3> A_value{{C{T(2), T(1)}, C{T(3), T(0)}, C{T(4), T(-1)}},
                                 {C{T(5), T(2)}, C{T(0), T(6)}, C{T(7), T(0)}}};
  Eigen::Matrix<C, 2, 3> B_value{
      {C{T(8), T(0)}, C{T(9), T(1)}, C{T(10), T(-2)}},
      {C{T(11), T(0)}, C{T(12), T(3)}, C{T(0), T(13)}}};
  Eigen::Matrix<T, 2, 3> R_value{{T(1), T(2), T(3)}, {T(4), T(5), T(6)}};
  slp::ComplexMatrix<T> A{A_value};
  slp::ComplexMatrix<T> B{B_value};
  slp::RealMatrix<T> R{R_value};
  Eigen::Matrix<C, 2, 3> AB = A_value.cwiseProduct(B_value);
  Eigen::Matrix<C, 2, 3> AR = A_value.cwiseProduct(R_value.template cast<C>());

  // ComplexMatrix-ComplexMatrix
  slp::ComplexMatrix<T> result1 =
      slp::cwise_transform(A, B, std::multiplies<>{});
  CHECK(result1.value() == AB);

  // ComplexMatrix-Eigen
  slp::ComplexMatrix<T> result2 =
      slp::cwise_transform(A, B_value, std::multiplies<>{});
  CHECK(result2.value() == AB);

  // Eigen-ComplexMatrix
  slp::ComplexMatrix<T> result3 =
      slp::cwise_transform(A_value, B, std::multiplies<>{});
  CHECK(result3.value() == AB);

  // ComplexMatrix-RealMatrix
  slp::ComplexMatrix<T> result4 =
      slp::cwise_transform(A, R, std::multiplies<>{});
  CHECK(result4.value() == AR);

  // RealMatrix-ComplexMatrix
  slp::ComplexMatrix<T> result5 =
      slp::cwise_transform(R, A, std::multiplies<>{});
  CHECK(result5.value() == AR);

  // RealMatrix-complex Eigen
  slp::ComplexMatrix<T> result6 =
      slp::cwise_transform(R, A_value, std::multiplies<>{});
  CHECK(result6.value() == AR);

  // Real Eigen-ComplexMatrix
  slp::ComplexMatrix<T> result7 =
      slp::cwise_transform(R_value, A, std::multiplies<>{});
  CHECK(result7.value() == AR);

  // ComplexSubmatrix-ComplexSubmatrix
  slp::ComplexMatrix<T> result8 = slp::cwise_transform(
      A.block(0, 0, 2, 2), B.block(0, 1, 2, 2), std::multiplies<>{});
  CHECK(result8.value() ==
        A_value.block(0, 0, 2, 2).cwiseProduct(B_value.block(0, 1, 2, 2)));
}

TEMPLATE_TEST_CASE("ComplexMatrix - block() free function", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  const C u{T(1), T(-1)};

  slp::ComplexMatrix<T> A{scaled<T>(
      Eigen::Matrix<T, 2, 3>{{T(1), T(2), T(3)}, {T(4), T(5), T(6)}}, u)};
  slp::ComplexMatrix<T> B{scaled<T>(Eigen::Matrix<T, 2, 1>{{T(7)}, {T(8)}}, u)};

  slp::ComplexMatrix<T> mat1 = slp::block({{A, B}});
  CHECK(mat1.rows() == 2);
  CHECK(mat1.cols() == 4);
  CHECK(mat1.value() ==
        scaled<T>(Eigen::Matrix<T, 2, 4>{{T(1), T(2), T(3), T(7)},
                                         {T(4), T(5), T(6), T(8)}},
                  u));

  slp::ComplexMatrix<T> C_mat{
      scaled<T>(Eigen::Matrix<T, 1, 4>{{T(9), T(10), T(11), T(12)}}, u)};

  slp::ComplexMatrix<T> mat2 = slp::block({{A, B}, {C_mat}});
  CHECK(mat2.rows() == 3);
  CHECK(mat2.cols() == 4);
  CHECK(mat2.value() ==
        scaled<T>(Eigen::Matrix<T, 3, 4>{{T(1), T(2), T(3), T(7)},
                                         {T(4), T(5), T(6), T(8)},
                                         {T(9), T(10), T(11), T(12)}},
                  u));

  slp::ComplexMatrix<T> mat3 = slp::block<T>(
      std::initializer_list<std::initializer_list<slp::ComplexMatrix<T>>>{});
  CHECK(mat3.rows() == 0);
  CHECK(mat3.cols() == 0);

  // Row vector, column vector, and matrix blocks
  slp::ComplexVector<T> v{B};
  slp::ComplexRowVector<T> r{C_mat};
  static_assert(
      std::same_as<decltype(slp::block({{A, v}, {r}})), slp::ComplexMatrix<T>>);
  CHECK(slp::block({{A, v}, {r}}).value() == mat2.value());
  CHECK(slp::block({{v, v}}).value() == slp::block<T>({{B, B}}).value());

  // Blocks that convert to ComplexMatrix
  CHECK(slp::block<T>({{A, B.value()}, {r}}).value() == mat2.value());
}

template <typename T>
void check_solve(slp::ComplexMatrix<T> A, slp::ComplexMatrix<T> B) {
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
    // normal equations Aᴴ(AX − B) = 0
    T residual = (A_value.adjoint() * (A_value * X_value - B_value)).norm();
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

TEMPLATE_TEST_CASE("ComplexMatrix - block_diag() free function",
                   "[ComplexMatrix]", FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;

  const std::complex<T> u{T(1), T(-1)};

  slp::ComplexMatrix<T> A{
      scaled<T>(Eigen::Matrix<T, 2, 2>{{T(1), T(2)}, {T(3), T(4)}}, u)};
  slp::ComplexMatrix<T> B{scaled<T>(Eigen::Matrix<T, 1, 2>{{T(5), T(6)}}, u)};
  slp::ComplexMatrix<T> C{scaled<T>(Eigen::Matrix<T, 1, 1>{{T(7)}}, u)};

  slp::ComplexMatrix<T> mat1 = slp::block_diag(A, B, C);
  Eigen::Matrix<std::complex<T>, 4, 5> expected1 =
      scaled<T>(Eigen::Matrix<T, 4, 5>{{T(1), T(2), T(0), T(0), T(0)},
                                       {T(3), T(4), T(0), T(0), T(0)},
                                       {T(0), T(0), T(5), T(6), T(0)},
                                       {T(0), T(0), T(0), T(0), T(7)}},
                u);
  CHECK(mat1.rows() == 4);
  CHECK(mat1.cols() == 5);
  CHECK(mat1.value() == expected1);

  // Constant blocks give a constant matrix
  for (const auto& elem : mat1) {
    CHECK(elem.type() == slp::ExpressionType::CONSTANT);
  }

  // Vector blocks
  slp::ComplexMatrix<T> mat2 =
      slp::block_diag(slp::ComplexVector<T>{scaled<T>(
                          Eigen::Matrix<T, 2, 1>{{T(1)}, {T(2)}}, u)},
                      B);
  Eigen::Matrix<std::complex<T>, 3, 3> expected2 = scaled<T>(
      Eigen::Matrix<T, 3, 3>{
          {T(1), T(0), T(0)}, {T(2), T(0), T(0)}, {T(0), T(5), T(6)}},
      u);
  CHECK(mat2.value() == expected2);

  // Scalar, Eigen, and submatrix blocks
  slp::ComplexMatrix<T> mat3 = slp::block_diag(
      slp::Complex{T(8) * u},
      scaled<T>(Eigen::Matrix<T, 2, 1>{{T(9)}, {T(10)}}, u).asDiagonal(),
      scaled<T>(Eigen::Matrix<T, 1, 2>{{T(11), T(12)}}, u),
      A.block(1, 0, 1, 2));
  Eigen::Matrix<std::complex<T>, 5, 7> expected3 = scaled<T>(
      Eigen::Matrix<T, 5, 7>{{T(8), T(0), T(0), T(0), T(0), T(0), T(0)},
                             {T(0), T(9), T(0), T(0), T(0), T(0), T(0)},
                             {T(0), T(0), T(10), T(0), T(0), T(0), T(0)},
                             {T(0), T(0), T(0), T(11), T(12), T(0), T(0)},
                             {T(0), T(0), T(0), T(0), T(0), T(3), T(4)}},
      u);
  CHECK(mat3.value() == expected3);
}

TEMPLATE_TEST_CASE("ComplexMatrix - solve() free function", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  constexpr T ε = std::numeric_limits<T>::epsilon();

  // 1x1 special case
  check_solve(slp::ComplexMatrix<T>{{C{T(2), T(1)}}},
              slp::ComplexMatrix<T>{{C{T(5), T(-3)}}});

  // 2x2 special case
  check_solve(
      slp::ComplexMatrix<T>{Eigen::Matrix2<C>{{C{T(1), T(1)}, C{T(2), T(0)}},
                                              {C{T(3), T(-1)}, C{T(4), T(2)}}}},
      slp::ComplexMatrix<T>{Eigen::Vector2<C>{{C{T(5), T(0)}, C{T(6), T(1)}}}});

  // 3x3 special case
  check_solve(slp::ComplexMatrix<T>{Eigen::Matrix3<C>{
                  {C{T(1), T(2)}, C{T(2), T(0)}, C{T(3), T(-1)}},
                  {C{T(-4), T(0)}, C{T(-5), T(1)}, C{T(6), T(0)}},
                  {C{T(7), T(1)}, C{T(8), T(0)}, C{T(9), T(3)}}}},
              slp::ComplexMatrix<T>{Eigen::Vector3<C>{
                  {C{T(10), T(1)}, C{T(11), T(0)}, C{T(12), T(-2)}}}});

  // 4x4 special case
  check_solve(
      slp::ComplexMatrix<T>{Eigen::Matrix4<C>{
          {C{T(1), T(1)}, C{T(2), T(0)}, C{T(3), T(-2)}, C{T(-4), T(0)}},
          {C{T(-5), T(0)}, C{T(6), T(1)}, C{T(7), T(0)}, C{T(8), T(3)}},
          {C{T(9), T(-1)}, C{T(10), T(0)}, C{T(11), T(2)}, C{T(12), T(0)}},
          {C{T(13), T(0)}, C{T(14), T(-3)}, C{T(15), T(0)}, C{T(16), T(1)}}}},
      slp::ComplexMatrix<T>{Eigen::Vector4<C>{
          {C{T(17), T(0)}, C{T(18), T(1)}, C{T(19), T(0)}, C{T(20), T(-1)}}}});

  // 5x5 general case
  Eigen::Matrix<C, 5, 5> A5;
  Eigen::Matrix<C, 5, 2> B5;
  for (int row = 0; row < 5; ++row) {
    for (int col = 0; col < 5; ++col) {
      A5[row, col] = C{T(4 * row + col + 1), T((row + 2 * col) % 5 - 2)};
    }
    A5[row, row] += C{T(10), T(0)};
    B5[row, 0] = C{T(row + 21), T(row % 2)};
    B5[row, 1] = C{T(0), T(row - 2)};
  }
  check_solve(slp::ComplexMatrix<T>{A5}, slp::ComplexMatrix<T>{B5});

  // Overdetermined
  check_solve(slp::ComplexMatrix<T>{A5.leftCols(3).eval()},
              slp::ComplexMatrix<T>{B5});

  // Underdetermined
  check_solve(slp::ComplexMatrix<T>{A5.topRows(3).eval()},
              slp::ComplexMatrix<T>{B5.topRows(3).eval()});

  // Real matrices
  check_solve(slp::ComplexMatrix<T>{slp::RealMatrix<T>{
                  {T(1), T(2), T(3), T(-4), T(5)},
                  {T(-5), T(6), T(7), T(8), T(9)},
                  {T(9), T(10), T(11), T(12), T(13)},
                  {T(13), T(14), T(15), T(16), T(17)},
                  {T(17), T(18), T(19), T(20), T(21)}}},
              slp::ComplexMatrix<T>{B5});

  // Real left-hand side
  slp::RealMatrix<T> R{{T(1), T(2)}, {T(3), T(4)}};
  Eigen::Vector2<C> b{{C{T(5), T(0)}, C{T(6), T(1)}}};
  auto X = slp::solve(slp::ComplexMatrix<T>{R}, slp::ComplexMatrix<T>{b});
  CHECK_THAT(R.value().template cast<C>() * X.value(),
             WithinAbs(b, T(8) * ε * R.value().norm() * X.value().norm()));
}

TEMPLATE_TEST_CASE("ComplexMatrix - Deduction", "[ComplexMatrix]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  static_assert(std::same_as<decltype(slp::Matrix{Eigen::Matrix2<C>{}}),
                             slp::ComplexMatrix<T>>);
  static_assert(std::same_as<decltype(slp::Matrix{Eigen::Matrix2<C>::Zero()}),
                             slp::ComplexMatrix<T>>);
  static_assert(
      std::same_as<decltype(slp::Matrix{Eigen::Vector2<C>{}.asDiagonal()}),
                   slp::ComplexMatrix<T>>);

  // Eigen vectors deduce vectors
  static_assert(std::same_as<decltype(slp::Matrix{Eigen::Vector2<C>{}}),
                             slp::ComplexVector<T>>);
  static_assert(std::same_as<decltype(slp::Matrix{Eigen::VectorX<C>{}}),
                             slp::ComplexVector<T>>);
  static_assert(std::same_as<decltype(slp::Matrix{Eigen::Vector2<C>::Zero()}),
                             slp::ComplexVector<T>>);
  static_assert(std::same_as<decltype(slp::Matrix{Eigen::RowVector2<C>{}}),
                             slp::ComplexRowVector<T>>);

#if __cpp_deduction_guides >= 201907L
  // The aliases deduce the same shapes as Matrix
  static_assert(std::same_as<decltype(slp::ComplexVector{Eigen::Vector2<C>{}}),
                             slp::ComplexVector<T>>);
  static_assert(
      std::same_as<decltype(slp::ComplexRowVector{Eigen::RowVector2<C>{}}),
                   slp::ComplexRowVector<T>>);
  static_assert(std::same_as<decltype(slp::ComplexMatrix{Eigen::Matrix2<C>{}}),
                             slp::ComplexMatrix<T>>);
  static_assert(std::same_as<decltype(slp::ComplexMatrix{Eigen::Vector2<C>{}}),
                             slp::ComplexVector<T>>);
  static_assert(
      std::same_as<decltype(slp::ComplexMatrix{Eigen::RowVector2<C>{}}),
                   slp::ComplexRowVector<T>>);
  static_assert(
      std::same_as<decltype(slp::ComplexMatrix{slp::ComplexVector<T>{}}),
                   slp::ComplexVector<T>>);
#endif

  slp::RealMatrix<T> real{2, 2};
  static_assert(
      std::same_as<decltype(slp::Matrix{real, real}), slp::ComplexMatrix<T>>);
}
