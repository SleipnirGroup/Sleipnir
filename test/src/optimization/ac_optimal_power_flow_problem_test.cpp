// Copyright (c) Sleipnir contributors

#include <complex>
#include <functional>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/complex.hpp>
#include <sleipnir/autodiff/slice.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

#include "catch_matchers.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("Problem - AC optimal power flow", "[Problem]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  // Three buses with generators at buses 0 and 1 and a load at bus 2. Every
  // pair of buses is connected by a line with impedance 0.01 + 0.1i p.u., so
  // swapping buses 0 and 1 leaves the problem unchanged.
  constexpr int buses = 3;
  const C y = T(1) / C{T(0.01), T(0.1)};

  std::vector<Eigen::Triplet<C>> triplets;
  for (auto [i, j] : {std::pair{0, 1}, std::pair{0, 2}, std::pair{1, 2}}) {
    triplets.emplace_back(i, i, y);
    triplets.emplace_back(j, j, y);
    triplets.emplace_back(i, j, -y);
    triplets.emplace_back(j, i, -y);
  }
  Eigen::SparseMatrix<C> Y{buses, buses};
  Y.setFromTriplets(triplets.begin(), triplets.end());

  const C S_load{T(1), T(0.3)};

  slp::Problem<T> problem;

  auto V = problem.complex_decision_variable(buses);
  auto S_gen = problem.complex_decision_variable(2);
  V.set_value(Eigen::VectorX<T>::Ones(buses));

  // Complex power injected at each bus
  auto S = slp::cwise_transform(V, (Y * V).conj(), std::multiplies<>{});

  problem.minimize(S_gen[0].real() * S_gen[0].real() +
                   S_gen[1].real() * S_gen[1].real());

  // Reference angle
  problem.subject_to(V[0].imag() == 0);

  // Power balance
  problem.subject_to(S[slp::first(2)] == S_gen);
  problem.subject_to(S[2] == -S_load);

  // Voltage magnitude limits
  auto V_abs2 = V.cwise_transform([](const slp::Complex<T>& z) {
    return z.real() * z.real() + z.imag() * z.imag();
  });
  problem.subject_to(V_abs2 >= T(0.95 * 0.95));
  problem.subject_to(V_abs2 <= T(1.05 * 1.05));

  problem.subject_to(S_gen.real() >= 0);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  Eigen::VectorX<C> V_value = V.value();
  Eigen::VectorX<C> S_gen_value = S_gen.value();
  Eigen::VectorX<C> S_value = V_value.cwiseProduct((Y * V_value).conjugate());

  // Reference angle
  CHECK_THAT(V_value[0].imag(), WithinAbs(T(0), solution_tolerance<T>(1)));

  // Power balance
  CHECK_THAT(S_value[0].real(),
             WithinAbs(S_gen_value[0].real(), solution_tolerance<T>(1)));
  CHECK_THAT(S_value[0].imag(),
             WithinAbs(S_gen_value[0].imag(), solution_tolerance<T>(1)));
  CHECK_THAT(S_value[1].real(),
             WithinAbs(S_gen_value[1].real(), solution_tolerance<T>(1)));
  CHECK_THAT(S_value[1].imag(),
             WithinAbs(S_gen_value[1].imag(), solution_tolerance<T>(1)));
  CHECK_THAT(S_value[2].real(),
             WithinAbs(-S_load.real(), solution_tolerance<T>(1)));
  CHECK_THAT(S_value[2].imag(),
             WithinAbs(-S_load.imag(), solution_tolerance<T>(1)));

  // The symmetric network splits the load evenly
  CHECK_THAT(S_gen_value[0].real(),
             WithinAbs(S_gen_value[1].real(), solution_tolerance<T>(10)));

  // Line losses are positive and small
  T losses = S_gen_value[0].real() + S_gen_value[1].real() - S_load.real();
  CHECK(losses > T(0));
  CHECK(losses < T(0.05));

  // Voltage magnitude limits
  Eigen::VectorX<T> V_abs2_value = V_abs2.value();
  for (int i = 0; i < buses; ++i) {
    CHECK(V_abs2_value[i] >= T(0.95 * 0.95) - solution_tolerance<T>(1));
    CHECK(V_abs2_value[i] <= T(1.05 * 1.05) + solution_tolerance<T>(1));
  }
}
