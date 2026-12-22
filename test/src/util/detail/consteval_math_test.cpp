// Copyright (c) Sleipnir contributors

#include <cmath>
#include <limits>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <sleipnir/util/detail/consteval_math.hpp>

#include "scalar_types.hpp"

TEMPLATE_TEST_CASE("consteval_sqrt - Perfect squares", "[consteval_sqrt]",
                   SCALAR_TYPES) {
  using T = TestType;

  static_assert(slp::detail::consteval_sqrt(T(1)) == T(1));
  static_assert(slp::detail::consteval_sqrt(T(0.25)) == T(0.5));
  static_assert(slp::detail::consteval_sqrt(T(0.0625)) == T(0.25));
  static_assert(slp::detail::consteval_sqrt(T(0x1p-40)) == T(0x1p-20));
}

TEMPLATE_TEST_CASE("consteval_sqrt - Roots of epsilon within one ulp",
                   "[consteval_sqrt]", SCALAR_TYPES) {
  using T = TestType;
  using std::abs;
  using std::sqrt;

  constexpr T ε = std::numeric_limits<T>::epsilon();
  constexpr T root2 = slp::detail::consteval_sqrt(ε);
  constexpr T root4 = slp::detail::consteval_sqrt(root2);
  constexpr T root8 = slp::detail::consteval_sqrt(root4);

  CHECK(abs(root2 - sqrt(ε)) <= ε * sqrt(ε));
  CHECK(abs(root4 - sqrt(sqrt(ε))) <= ε * sqrt(sqrt(ε)));
  CHECK(abs(root8 - sqrt(sqrt(sqrt(ε)))) <= ε * sqrt(sqrt(sqrt(ε))));
}

TEMPLATE_TEST_CASE("consteval_pow - Exact powers", "[consteval_pow]",
                   SCALAR_TYPES) {
  using T = TestType;

  static_assert(slp::detail::consteval_pow(T(0.75), T(0)) == T(1));
  static_assert(slp::detail::consteval_pow(T(0.0625), T(0.5)) == T(0.25));
  static_assert(slp::detail::consteval_pow(T(0.0625), T(0.75)) == T(0.125));
  static_assert(slp::detail::consteval_pow(T(0x1p-8), T(0.625)) == T(0x1p-5));
}

TEMPLATE_TEST_CASE("consteval_pow - Powers of epsilon match std::pow",
                   "[consteval_pow]", SCALAR_TYPES) {
  using T = TestType;
  using std::abs;
  using std::pow;

  constexpr T ε = std::numeric_limits<T>::epsilon();

  static_assert(slp::detail::consteval_pow(ε, T(0.5)) ==
                slp::detail::consteval_sqrt(ε));

  CHECK(abs(slp::detail::consteval_pow(ε, T(0.625)) - pow(ε, T(0.625))) <=
        T(2) * ε * pow(ε, T(0.625)));
  CHECK(abs(slp::detail::consteval_pow(ε, T(0.75)) - pow(ε, T(0.75))) <=
        T(2) * ε * pow(ε, T(0.75)));
}
