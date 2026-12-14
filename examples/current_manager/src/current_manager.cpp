// Copyright (c) Sleipnir contributors

#include "current_manager.hpp"

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

CurrentManager::CurrentManager(std::span<const double> current_tolerances,
                               double max_current)
    : m_desired_currents{m_problem.real_parameter(current_tolerances.size())},
      m_allocated_currents{
          m_problem.real_decision_variable(current_tolerances.size())} {
  slp::Real J = 0.0;
  slp::Real current_sum = 0.0;
  for (size_t i = 0; i < current_tolerances.size(); ++i) {
    // The weight is 1/tolᵢ² where tolᵢ is the tolerance between the desired
    // and allocated current for subsystem i
    auto error = m_desired_currents[i] - m_allocated_currents[i];
    J += error * error / (current_tolerances[i] * current_tolerances[i]);

    current_sum += m_allocated_currents[i];

    // Currents must be nonnegative
    m_problem.subject_to(m_allocated_currents[i] >= 0.0);
  }
  m_problem.minimize(J);

  // Keep total current below maximum
  m_problem.subject_to(current_sum <= max_current);
}

std::vector<double> CurrentManager::calculate(
    std::span<const double> desired_currents) {
  if (m_desired_currents.rows() != static_cast<int>(desired_currents.size())) {
    throw std::runtime_error(
        "Number of desired currents must equal the number of tolerances "
        "passed in the constructor.");
  }

  for (size_t i = 0; i < desired_currents.size(); ++i) {
    m_desired_currents[i].set_value(desired_currents[i]);
  }

  if (m_problem.solve() != slp::ExitStatus::SUCCESS) {
    throw std::runtime_error("Solver failed.");
  }

  std::vector<double> result;
  for (size_t i = 0; i < desired_currents.size(); ++i) {
    result.emplace_back(std::max(m_allocated_currents.value(i), 0.0));
  }

  return result;
}
