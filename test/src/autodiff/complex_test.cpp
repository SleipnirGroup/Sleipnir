// Copyright (c) Sleipnir contributors

#include <array>
#include <complex>
#include <concepts>
#include <limits>
#include <numbers>
#include <tuple>

#include <Eigen/Core>
#include <catch2/catch_message.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/complex.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/gradient.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>

#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "scalar_types.hpp"

TEMPLATE_TEST_CASE("Complex - Default constructor", "[Complex]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  slp::Complex<T> a;
  CHECK(a.value() == C{T(0), T(0)});
  CHECK(a.type() == slp::ExpressionType::LINEAR);
}

TEMPLATE_TEST_CASE("Complex - Constant constructor", "[Complex]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  // float
  slp::Complex<T> a{1.0};
  CHECK(a.value() == C{T(1), T(0)});
  CHECK(a.type() == slp::ExpressionType::CONSTANT);

  // int
  slp::Complex<T> b{2};
  CHECK(b.value() == C{T(2), T(0)});
  CHECK(b.type() == slp::ExpressionType::CONSTANT);

  // std::complex
  slp::Complex c{C{T(1), T(2)}};
  CHECK(c.value() == C{T(1), T(2)});
  CHECK(c.type() == slp::ExpressionType::CONSTANT);

  // Real part only
  slp::Complex d{slp::Real<T>{T(3)}};
  CHECK(d.value() == C{T(3), T(0)});
  CHECK(d.type() == slp::ExpressionType::CONSTANT);

  // Real and imaginary parts
  slp::Complex e{slp::Real<T>{T(4)}, slp::Real<T>{T(5)}};
  CHECK(e.value() == C{T(4), T(5)});
  CHECK(e.type() == slp::ExpressionType::CONSTANT);
}

TEMPLATE_TEST_CASE("Complex - Set value", "[Complex]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  slp::Complex<T> a;

  a.set_value(C{T(1), T(2)});
  CHECK(a.value() == C{T(1), T(2)});

  a.set_value(C{T(3), T(-4)});
  CHECK(a.value() == C{T(3), T(-4)});
}

TEMPLATE_TEST_CASE("Complex - Arithmetic", "[Complex]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  constexpr T ε = std::numeric_limits<T>::epsilon();

  slp::Complex<T> z;
  z.set_value(C{T(1), T(2)});
  const C w{T(3), T(-1)};

  // (1 + 2i)(3 − i) = 5 + 5i
  CHECK((z * w).value() == C{T(5), T(5)});
  CHECK((w * z).value() == C{T(5), T(5)});
  // (1 + 2i)/(3 − i) = (1 + 7i)/10
  CHECK_THAT((z / w).value(), WithinRel(C{T(0.1), T(0.7)}, T(4) * ε));
  // (3 − i)/(1 + 2i) = (1 − 7i)/5
  CHECK_THAT((w / z).value(), WithinRel(C{T(0.2), T(-1.4)}, T(4) * ε));
  CHECK((z / z).value() == C{T(1), T(0)});
  CHECK((z + w).value() == C{T(4), T(1)});
  CHECK((z - w).value() == C{T(-2), T(3)});
  CHECK((w - z).value() == C{T(2), T(-3)});
  CHECK((+z).value() == C{T(1), T(2)});
  CHECK((-z).value() == C{T(-1), T(-2)});
  CHECK((z * T(2)).value() == C{T(2), T(4)});
  CHECK((T(2) * z).value() == C{T(2), T(4)});
  CHECK((z / T(2)).value() == C{T(0.5), T(1)});
  CHECK((z * z.real()).value() == C{T(1), T(2)});

  CHECK(z.real().value() == T(1));
  CHECK(z.imag().value() == T(2));

  // Real × constant complex
  slp::Real<T> x;
  x.set_value(T(2));
  CHECK((x * w).value() == C{T(6), T(-2)});
  CHECK((w * x).value() == C{T(6), T(-2)});
  CHECK((x + w).value() == C{T(5), T(-1)});
  CHECK((w + x).value() == C{T(5), T(-1)});
  CHECK((x - w).value() == C{T(-1), T(1)});
  CHECK((w - x).value() == C{T(1), T(-1)});
  CHECK_THAT((x / w).value(), WithinRel(C{T(0.6), T(0.2)}, T(4) * ε));
  CHECK((w / x).value() == C{T(1.5), T(-0.5)});

  // Real × Complex
  CHECK((x + z).value() == C{T(3), T(2)});
  CHECK((z - x).value() == C{T(-1), T(2)});

  // Compound assignment
  slp::Complex<T> a = z;
  a += w;
  CHECK(a.value() == C{T(4), T(1)});
  a -= w;
  CHECK(a.value() == C{T(1), T(2)});
  a *= w;
  CHECK(a.value() == C{T(5), T(5)});
  a /= w;
  CHECK_THAT(a.value(), WithinRel(C{T(1), T(2)}, T(4) * ε));
}

TEMPLATE_TEST_CASE("Complex - Gradient", "[Complex]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  constexpr T ε = std::numeric_limits<T>::epsilon();

  slp::Complex<T> z;
  z.set_value(C{T(1), T(2)});
  const C w{T(3), T(-1)};

  // Re((a + bi)(c + di)) = ac − bd
  auto f = slp::real(z * w);
  CHECK(slp::Gradient(f, z.real()).value().coeff(0) == T(3));
  CHECK(slp::Gradient(f, z.imag()).value().coeff(0) == T(1));

  auto check_derivative = [&](const slp::Complex<T>& h, const C& dh) {
    // A holomorphic function f(a + bi) = u + vi satisfies the Cauchy-Riemann
    // equations f'(z) = ∂u/∂a + i ∂v/∂a = ∂v/∂b − i ∂u/∂b
    CHECK_THAT(slp::Gradient(slp::real(h), z.real()).value().coeff(0),
               WithinRel(dh.real(), T(8) * ε));
    CHECK_THAT(slp::Gradient(slp::imag(h), z.real()).value().coeff(0),
               WithinRel(dh.imag(), T(8) * ε));
    CHECK_THAT(slp::Gradient(slp::real(h), z.imag()).value().coeff(0),
               WithinRel(-dh.imag(), T(8) * ε));
    CHECK_THAT(slp::Gradient(slp::imag(h), z.imag()).value().coeff(0),
               WithinRel(dh.real(), T(8) * ε));
  };

  const C z_value = z.value();
  check_derivative(slp::exp(z), std::exp(z_value));
  check_derivative(slp::sin(z), std::cos(z_value));
  check_derivative(slp::log(z), T(1) / z_value);
  check_derivative(slp::pow(z, 3), T(3) * z_value * z_value);

  // Integral powers are differentiable at zero
  z.set_value(C{T(0), T(0)});
  auto h = slp::pow(z, 2);
  CHECK(h.value() == C{T(0), T(0)});
  CHECK(slp::Gradient(slp::real(h), z.real()).value().coeff(0) == T(0));
  CHECK(slp::Gradient(slp::imag(h), z.imag()).value().coeff(0) == T(0));
}

TEMPLATE_TEST_CASE("Complex - Math functions", "[Complex]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  constexpr T ε = std::numeric_limits<T>::epsilon();
  constexpr T tolerance = T(32) * ε;

  // Includes a point on the negative real axis, the branch cut of log(),
  // sqrt(), and pow()
  for (const C& value : {C{T(1), T(2)}, C{T(-0.5), T(1.5)}, C{T(0.5), T(-0.25)},
                         C{T(-2), T(0)}}) {
    CAPTURE(value);

    slp::Complex<T> z;
    z.set_value(value);
    const C w{T(0.5), T(-1)};

    CHECK_THAT(slp::abs(z).value(), WithinRel(std::abs(value), tolerance));
    CHECK_THAT(slp::acos(z).value(), WithinRel(std::acos(value), tolerance));
    CHECK_THAT(slp::arg(z).value(), WithinRel(std::arg(value), tolerance));
    CHECK_THAT(slp::asin(z).value(), WithinRel(std::asin(value), tolerance));
    CHECK_THAT(slp::atan(z).value(), WithinRel(std::atan(value), tolerance));
    CHECK(slp::conj(z).value() == std::conj(value));
    CHECK_THAT(slp::cos(z).value(), WithinRel(std::cos(value), tolerance));
    CHECK_THAT(slp::cosh(z).value(), WithinRel(std::cosh(value), tolerance));
    CHECK_THAT(slp::exp(z).value(), WithinRel(std::exp(value), tolerance));
    CHECK(slp::imag(z).value() == std::imag(value));
    CHECK_THAT(slp::log(z).value(), WithinRel(std::log(value), tolerance));
    CHECK_THAT(slp::log10(z).value(), WithinRel(std::log10(value), tolerance));
    CHECK_THAT(slp::polar(slp::abs(z), slp::arg(z)).value(),
               WithinRel(value, tolerance));
    CHECK_THAT(slp::pow(z, slp::Complex{w}).value(),
               WithinRel(std::pow(value, w), tolerance));
    CHECK_THAT(slp::pow(z, w).value(),
               WithinRel(std::pow(value, w), tolerance));
    CHECK_THAT(slp::pow(z, T(0.5)).value(),
               WithinRel(std::pow(value, T(0.5)), tolerance));
    CHECK(slp::pow(z, 0).value() == C{T(1), T(0)});
    CHECK_THAT(slp::pow(z, 3).value(),
               WithinRel(value * value * value, tolerance));
    CHECK_THAT(slp::pow(z, -2).value(),
               WithinRel(T(1) / (value * value), tolerance));
    CHECK_THAT(slp::pow(w, z).value(),
               WithinRel(std::pow(w, value), tolerance));
    CHECK_THAT(slp::pow(T(2), z).value(),
               WithinRel(std::pow(C{T(2), T(0)}, value), tolerance));
    CHECK(slp::real(z).value() == std::real(value));
    CHECK_THAT(slp::sin(z).value(), WithinRel(std::sin(value), tolerance));
    CHECK_THAT(slp::sinh(z).value(), WithinRel(std::sinh(value), tolerance));
    CHECK_THAT(slp::sqrt(z).value(), WithinRel(std::sqrt(value), tolerance));
    CHECK_THAT(slp::tan(z).value(), WithinRel(std::tan(value), tolerance));
    CHECK_THAT(slp::tanh(z).value(), WithinRel(std::tanh(value), tolerance));
  }

  // polar() of constant magnitude and angle
  slp::Real<T> r;
  r.set_value(T(2));
  CHECK_THAT(slp::polar(r, T(std::numbers::pi / 3)).value(),
             WithinRel(std::polar(T(2), T(std::numbers::pi / 3)), tolerance));
}

TEMPLATE_TEST_CASE("Complex - if_else()", "[Complex]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  slp::Real<T> x;
  slp::Complex<T> z;
  z.set_value(C{T(1), T(2)});
  const C w{T(3), T(-1)};

  auto eq = slp::if_else(x == T(0), z, w);
  auto ineq = slp::if_else(x < T(1), w, z);
  auto mixed = slp::if_else(x == T(0), z, T(5));

  x.set_value(T(0));
  CHECK(eq.value() == z.value());
  CHECK(ineq.value() == w);
  CHECK(mixed.value() == z.value());

  x.set_value(T(2));
  CHECK(eq.value() == w);
  CHECK(ineq.value() == z.value());
  CHECK(mixed.value() == C{T(5), T(0)});
}

TEMPLATE_TEST_CASE("Complex - Expression type", "[Complex]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;
  using enum slp::ExpressionType;

  slp::Complex<T> z;
  const C w{T(3), T(-1)};

  CHECK(slp::Complex{w}.type() == CONSTANT);
  CHECK(z.type() == LINEAR);
  CHECK((z * w).type() == LINEAR);
  CHECK((z / w).type() == LINEAR);
  CHECK((z + w).type() == LINEAR);
  CHECK(slp::conj(z).type() == LINEAR);
  CHECK((z * z).type() == QUADRATIC);
  CHECK(slp::pow(z, 2).type() == QUADRATIC);
  CHECK((w / z).type() == NONLINEAR);
  CHECK(slp::exp(z).type() == NONLINEAR);
  CHECK(slp::abs(z).type() == NONLINEAR);

  // Mixed parts take the higher-order type
  CHECK(slp::Complex{z.real(), slp::Real<T>{T(1)}}.type() == LINEAR);
  CHECK(slp::Complex{z.real(), z.imag() * z.imag()}.type() == QUADRATIC);
}

TEMPLATE_TEST_CASE("Complex - Equality constraint", "[Complex]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  const std::array args{std::tuple{C{T(1), T(1)}, C{T(1), T(1)}},
                        std::tuple{C{T(1), T(1)}, C{T(1), T(2)}},
                        std::tuple{C{T(2), T(1)}, C{T(1), T(1)}}};

  // std::complex-Complex
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{lhs == slp::Complex{rhs}} == (lhs == rhs));
  }

  // std::complex-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{lhs == slp::Real{rhs.real()}} == (lhs == C{rhs.real()}));
  }

  // T-Complex
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{lhs.real() == slp::Complex{rhs}} == (C{lhs.real()} == rhs));
  }

  // Complex-std::complex
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Complex{lhs} == rhs} == (lhs == rhs));
  }

  // Complex-T
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Complex{lhs} == rhs.real()} == (lhs == C{rhs.real()}));
  }

  // Complex-Complex
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Complex{lhs} == slp::Complex{rhs}} == (lhs == rhs));
  }

  // Complex-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Complex{lhs} == slp::Real{rhs.real()}} ==
          (lhs == C{rhs.real()}));
  }

  // Real-std::complex
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real{lhs.real()} == rhs} == (C{lhs.real()} == rhs));
  }

  // Real-Complex
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real{lhs.real()} == slp::Complex{rhs}} ==
          (C{lhs.real()} == rhs));
  }

  // The constraints equate the real and imaginary parts
  CHECK((slp::Complex{C{T(1), T(2)}} == C{T(1), T(2)}).constraints.size() == 2);
}

TEMPLATE_TEST_CASE("Complex - Equality constraint concatenation", "[Complex]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  slp::EqualityConstraints eq1 =
      slp::Complex{C{T(1), T(1)}} == slp::Complex{C{T(1), T(1)}};
  slp::EqualityConstraints eq2 =
      slp::Complex{C{T(1), T(1)}} == slp::Complex{C{T(1), T(2)}};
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

TEMPLATE_TEST_CASE("Complex - Deduction", "[Complex]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;

  slp::ComplexMatrix<T> mat{Eigen::Matrix<std::complex<T>, 1, 1>{}};
  static_assert(std::same_as<decltype(slp::Complex{mat}), slp::Complex<T>>);

  static_assert(std::same_as<decltype(slp::Complex{T(1)}), slp::Complex<T>>);
  static_assert(
      std::same_as<decltype(slp::Complex{std::complex<T>{}}), slp::Complex<T>>);

  slp::Real<T> x;
  static_assert(std::same_as<decltype(slp::Complex{x}), slp::Complex<T>>);
  static_assert(std::same_as<decltype(slp::Complex{x, x}), slp::Complex<T>>);
}
