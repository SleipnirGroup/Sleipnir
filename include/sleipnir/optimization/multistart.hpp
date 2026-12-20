// Copyright (c) Sleipnir contributors

#pragma once

#include <algorithm>
#include <future>
#include <span>
#include <utility>

#include <gch/small_vector.hpp>

#include "sleipnir/optimization/solver/exit_status.hpp"
#include "sleipnir/util/assert.hpp"
#include "sleipnir/util/function_ref.hpp"

namespace slp {

/// The result of a multistart solve.
///
/// @tparam Scalar Scalar type.
/// @tparam DecisionVariables The type containing the decision variable initial
///     guess.
template <typename Scalar, typename DecisionVariables>
struct MultistartResult {
  /// The solver exit status.
  ExitStatus status;
  /// The solution's cost.
  Scalar cost;
  /// The decision variables.
  DecisionVariables variables;
};

/// Solves an optimization problem from different starting points in parallel,
/// then returns the solution with the lowest cost.
///
/// Each solve is performed on a separate thread. Solutions from successful
/// solves are always preferred over solutions from unsuccessful solves, and
/// cost (lower is better) is the tiebreaker between successful solves.
///
/// @tparam Scalar Scalar type.
/// @tparam DecisionVariables The type containing the decision variable initial
///     guess.
/// @param solve A user-provided function that takes a decision variable initial
///     guess and returns a MultistartResult.
/// @param initial_guesses A list of decision variable initial guesses to try.
/// @pre initial_guesses is non-empty.
/// @return The solution with the lowest cost.
template <typename Scalar, typename DecisionVariables>
MultistartResult<Scalar, DecisionVariables> multistart(
    function_ref<MultistartResult<Scalar, DecisionVariables>(
        const DecisionVariables& initial_guess)>
        solve,
    std::span<const DecisionVariables> initial_guesses) {
  slp_assert(!initial_guesses.empty());

  gch::small_vector<std::future<MultistartResult<Scalar, DecisionVariables>>>
      futures;
  futures.reserve(initial_guesses.size());

  for (const auto& initial_guess : initial_guesses) {
    futures.emplace_back(std::async(std::launch::async, solve, initial_guess));
  }

  gch::small_vector<MultistartResult<Scalar, DecisionVariables>> results;
  results.reserve(futures.size());

  for (auto& future : futures) {
    results.emplace_back(future.get());
  }

  // Prioritize successful solve, otherwise prioritize solution with lower cost
  return *std::ranges::min_element(results, {}, [](const auto& result) {
    return std::pair{result.status != ExitStatus::SUCCESS, result.cost};
  });
}

}  // namespace slp
