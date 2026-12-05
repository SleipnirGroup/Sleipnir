// Copyright (c) Sleipnir contributors

#include <array>
#include <complex>
#include <tuple>

#include <Eigen/Core>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <sleipnir/autodiff/complex.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>

#include "catch_string_converters.hpp"
#include "scalar_types.hpp"

TEMPLATE_TEST_CASE("constraints - Equality constraint boolean comparison",
                   "[constraints]", SCALAR_TYPES) {
  using T = TestType;

  constexpr std::array args{std::tuple{T(1), T(1)}, std::tuple{T(1), T(2)},
                            std::tuple{T(2), T(1)}};

  // T-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{T{lhs} == slp::Real<T>{rhs}} == (lhs == rhs));
  }

  // T-RealMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{T{lhs} == slp::RealMatrix<T>{{rhs}}} == (lhs == rhs));
  }

  // Real-T
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real<T>{lhs} == T{rhs}} == (lhs == rhs));
  }

  // Real-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real<T>{lhs} == slp::Real<T>{rhs}} == (lhs == rhs));
  }

  // Real-RealMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real<T>{lhs} == slp::RealMatrix<T>{{rhs}}} == (lhs == rhs));
  }

  // RealMatrix-T
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::RealMatrix<T>{{lhs}} == T{rhs}} == (lhs == rhs));
  }

  // RealMatrix-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::RealMatrix<T>{{lhs}} == slp::Real<T>{rhs}} == (lhs == rhs));
  }

  // RealMatrix-RealMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::RealMatrix<T>{{lhs}} == slp::RealMatrix<T>{{rhs}}} ==
          (lhs == rhs));
  }

  // Eigen::MatrixX<T>-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{Eigen::MatrixX<T>{{lhs}} == slp::Real<T>{rhs}} == (lhs == rhs));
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
    CHECK(bool{slp::Real<T>{lhs} == Eigen::MatrixX<T>{{rhs}}} == (lhs == rhs));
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
}

#ifdef FLOATING_POINT_SCALAR_TYPES
TEMPLATE_TEST_CASE(
    "constraints - Complex equality constraint boolean comparison",
    "[constraints]", FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  const std::array args{std::tuple{C{T(1), T(1)}, C{T(1), T(1)}},
                        std::tuple{C{T(1), T(1)}, C{T(1), T(2)}},
                        std::tuple{C{T(2), T(1)}, C{T(1), T(1)}}};

  // std::complex-Complex
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{lhs == slp::Complex<T>{rhs}} == (lhs == rhs));
  }

  // std::complex-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{lhs == slp::Real<T>{rhs.real()}} == (lhs == C{rhs.real()}));
  }

  // std::complex-ComplexMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{lhs == slp::ComplexMatrix<T>{{rhs}}} == (lhs == rhs));
  }

  // T-Complex
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{lhs.real() == slp::Complex<T>{rhs}} == (C{lhs.real()} == rhs));
  }

  // T-ComplexMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{lhs.real() == slp::ComplexMatrix<T>{{rhs}}} ==
          (C{lhs.real()} == rhs));
  }

  // Complex-std::complex
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Complex<T>{lhs} == rhs} == (lhs == rhs));
  }

  // Complex-T
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Complex<T>{lhs} == rhs.real()} == (lhs == C{rhs.real()}));
  }

  // Complex-Complex
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Complex<T>{lhs} == slp::Complex<T>{rhs}} == (lhs == rhs));
  }

  // Complex-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Complex<T>{lhs} == slp::Real<T>{rhs.real()}} ==
          (lhs == C{rhs.real()}));
  }

  // Complex-ComplexMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Complex<T>{lhs} == slp::ComplexMatrix<T>{{rhs}}} ==
          (lhs == rhs));
  }

  // Real-std::complex
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real<T>{lhs.real()} == rhs} == (C{lhs.real()} == rhs));
  }

  // Real-Complex
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real<T>{lhs.real()} == slp::Complex<T>{rhs}} ==
          (C{lhs.real()} == rhs));
  }

  // Real-ComplexMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real<T>{lhs.real()} == slp::ComplexMatrix<T>{{rhs}}} ==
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
    CHECK(bool{slp::ComplexMatrix<T>{{lhs}} == slp::Complex<T>{rhs}} ==
          (lhs == rhs));
  }

  // ComplexMatrix-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::ComplexMatrix<T>{{lhs}} == slp::Real<T>{rhs.real()}} ==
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

  // The constraints equate the real and imaginary parts
  CHECK((slp::Complex<T>{C{T(1), T(2)}} == C{T(1), T(2)}).constraints.size() ==
        2);

  // The constraints equate each entry's real and imaginary parts
  Eigen::Vector2<C> v{{C{T(1), T(-1)}, C{T(2), T(0.5)}}};
  slp::ComplexMatrix<T> V{v};
  CHECK((V == v).constraints.size() == 4);
  CHECK((v == V).constraints.size() == 4);
  CHECK((V == C{T(0), T(0)}).constraints.size() == 4);
  CHECK((V == V.conj().conj()).constraints.size() == 4);
}
#endif

// The solver treats a < constraint the same as a <= constraint, but the
// boolean conversion distinguishes them
TEMPLATE_TEST_CASE("constraints - Inequality constraint boolean comparisons",
                   "[constraints]", SCALAR_TYPES) {
  using T = TestType;

  constexpr std::array args{std::tuple{T(1), T(1)}, std::tuple{T(1), T(2)},
                            std::tuple{T(2), T(1)}};

  // T-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{T{lhs} < slp::Real<T>{rhs}} == (lhs < rhs));
    CHECK(bool{T{lhs} <= slp::Real<T>{rhs}} == (lhs <= rhs));
    CHECK(bool{T{lhs} > slp::Real<T>{rhs}} == (lhs > rhs));
    CHECK(bool{T{lhs} >= slp::Real<T>{rhs}} == (lhs >= rhs));
  }

  // T-RealMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{T{lhs} < slp::RealMatrix<T>{{rhs}}} == (lhs < rhs));
    CHECK(bool{T{lhs} <= slp::RealMatrix<T>{{rhs}}} == (lhs <= rhs));
    CHECK(bool{T{lhs} > slp::RealMatrix<T>{{rhs}}} == (lhs > rhs));
    CHECK(bool{T{lhs} >= slp::RealMatrix<T>{{rhs}}} == (lhs >= rhs));
  }

  // Real-T
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real<T>{lhs} < T{rhs}} == (lhs < rhs));
    CHECK(bool{slp::Real<T>{lhs} <= T{rhs}} == (lhs <= rhs));
    CHECK(bool{slp::Real<T>{lhs} > T{rhs}} == (lhs > rhs));
    CHECK(bool{slp::Real<T>{lhs} >= T{rhs}} == (lhs >= rhs));
  }

  // Real-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real<T>{lhs} < slp::Real<T>{rhs}} == (lhs < rhs));
    CHECK(bool{slp::Real<T>{lhs} <= slp::Real<T>{rhs}} == (lhs <= rhs));
    CHECK(bool{slp::Real<T>{lhs} > slp::Real<T>{rhs}} == (lhs > rhs));
    CHECK(bool{slp::Real<T>{lhs} >= slp::Real<T>{rhs}} == (lhs >= rhs));
  }

  // Real-RealMatrix
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real<T>{lhs} < slp::RealMatrix<T>{{rhs}}} == (lhs < rhs));
    CHECK(bool{slp::Real<T>{lhs} <= slp::RealMatrix<T>{{rhs}}} == (lhs <= rhs));
    CHECK(bool{slp::Real<T>{lhs} > slp::RealMatrix<T>{{rhs}}} == (lhs > rhs));
    CHECK(bool{slp::Real<T>{lhs} >= slp::RealMatrix<T>{{rhs}}} == (lhs >= rhs));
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
    CHECK(bool{slp::RealMatrix<T>{{lhs}} <= slp::Real<T>{rhs}} == (lhs <= rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}} > slp::Real<T>{rhs}} == (lhs > rhs));
    CHECK(bool{slp::RealMatrix<T>{{lhs}} >= slp::Real<T>{rhs}} == (lhs >= rhs));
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
    CHECK(bool{Eigen::MatrixX<T>{{lhs}} <= slp::Real<T>{rhs}} == (lhs <= rhs));
    CHECK(bool{Eigen::MatrixX<T>{{lhs}} > slp::Real<T>{rhs}} == (lhs > rhs));
    CHECK(bool{Eigen::MatrixX<T>{{lhs}} >= slp::Real<T>{rhs}} == (lhs >= rhs));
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
    CHECK(bool{slp::Real<T>{lhs} < Eigen::MatrixX<T>{{rhs}}} == (lhs < rhs));
    CHECK(bool{slp::Real<T>{lhs} <= Eigen::MatrixX<T>{{rhs}}} == (lhs <= rhs));
    CHECK(bool{slp::Real<T>{lhs} > Eigen::MatrixX<T>{{rhs}}} == (lhs > rhs));
    CHECK(bool{slp::Real<T>{lhs} >= Eigen::MatrixX<T>{{rhs}}} == (lhs >= rhs));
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
}

TEMPLATE_TEST_CASE("constraints - Equality constraint concatenation",
                   "[constraints]", SCALAR_TYPES) {
  using T = TestType;

  slp::EqualityConstraints eq1 = slp::Real<T>{1} == slp::Real<T>{1};
  slp::EqualityConstraints eq2 = slp::Real<T>{1} == slp::Real<T>{2};
  slp::EqualityConstraints eqs{eq1, eq2};

  CHECK(eq1.constraints.size() == 1);
  CHECK(eq2.constraints.size() == 1);
  CHECK(eqs.constraints.size() == 2);

  CHECK(eqs.constraints[0].value() == eq1.constraints[0].value());
  CHECK(eqs.constraints[1].value() == eq2.constraints[0].value());

  CHECK(bool{eq1});
  CHECK_FALSE(bool{eq2});
  CHECK_FALSE(bool{eqs});
}

#ifdef FLOATING_POINT_SCALAR_TYPES
TEMPLATE_TEST_CASE("constraints - Complex equality constraint concatenation",
                   "[constraints]", FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  slp::EqualityConstraints eq1 =
      slp::Complex<T>{C{T(1), T(1)}} == slp::Complex<T>{C{T(1), T(1)}};
  slp::EqualityConstraints eq2 =
      slp::Complex<T>{C{T(1), T(1)}} == slp::Complex<T>{C{T(1), T(2)}};
  slp::EqualityConstraints eqs{eq1, eq2};

  CHECK(eq1.constraints.size() == 2);
  CHECK(eq2.constraints.size() == 2);
  CHECK(eqs.constraints.size() == 4);

  CHECK(eqs.constraints[0].value() == eq1.constraints[0].value());
  CHECK(eqs.constraints[1].value() == eq1.constraints[1].value());
  CHECK(eqs.constraints[2].value() == eq2.constraints[0].value());
  CHECK(eqs.constraints[3].value() == eq2.constraints[1].value());

  CHECK(bool{eq1});
  CHECK_FALSE(bool{eq2});
  CHECK_FALSE(bool{eqs});
}
#endif

TEMPLATE_TEST_CASE("constraints - Inequality constraint concatenation",
                   "[constraints]", SCALAR_TYPES) {
  using T = TestType;

  slp::InequalityConstraints ineq1 = slp::Real<T>{2} < slp::Real<T>{1};
  slp::InequalityConstraints ineq2 = slp::Real<T>{1} < slp::Real<T>{2};
  slp::InequalityConstraints ineqs{ineq1, ineq2};

  CHECK(ineq1.constraints.size() == 1);
  CHECK(ineq2.constraints.size() == 1);
  CHECK(ineqs.constraints.size() == 2);

  CHECK(ineqs.constraints[0].value() == ineq1.constraints[0].value());
  CHECK(ineqs.constraints[1].value() == ineq2.constraints[0].value());

  CHECK_FALSE(bool{ineq1});
  CHECK(bool{ineq2});
  CHECK_FALSE(bool{ineqs});

  // Each constraint keeps its own strictness
  slp::InequalityConstraints strict = slp::Real<T>{1} < slp::Real<T>{1};
  slp::InequalityConstraints non_strict = slp::Real<T>{1} <= slp::Real<T>{1};
  CHECK_FALSE(bool{slp::InequalityConstraints{strict, non_strict}});
  CHECK_FALSE(bool{slp::InequalityConstraints{non_strict, strict}});
  CHECK(bool{slp::InequalityConstraints{non_strict, non_strict}});
  CHECK(bool{slp::InequalityConstraints{ineq2, non_strict}});
}
