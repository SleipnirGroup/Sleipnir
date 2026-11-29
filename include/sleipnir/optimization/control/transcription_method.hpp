// Copyright (c) Sleipnir contributors

#pragma once

#include <stdint.h>

namespace slp {

/// Enum describing an OCP transcription method.
///
/// https://underactuated.mit.edu/trajopt.html goes into more detail on
/// transcription methods.
enum class TranscriptionMethod : uint8_t {
  /// The state at each knot point is made of decision variables constrained to
  /// the integrated dynamics from the previous knot point. The input is held
  /// constant over each timestep.
  ///
  /// This supports explicit ODEs and discrete dynamics. Explicit ODEs are
  /// integrated with rk4(), which is unstable when the timestep exceeds 2.785
  /// times the system's fastest time constant.
  DIRECT_TRANSCRIPTION,
  /// The trajectory is modeled as a series of cubic polynomials where the
  /// centerpoint slope is constrained. The input varies linearly between knot
  /// points. This is often just called direct collocation.
  ///
  /// This requires an explicit ODE. It's stable at timesteps too long for
  /// rk4(), but doesn't damp dynamics much faster than the timestep.
  HERMITE_SIMPSON_COLLOCATION,
  /// The trajectory is modeled as a series of cubic polynomials, one per
  /// timestep, that satisfy the dynamics at the timestep's three Radau IIA
  /// collocation points. The input is held constant over each timestep. The
  /// states at the two interior collocation points are extra decision
  /// variables.
  ///
  /// This requires an explicit ODE. It's stable for any timestep and damps
  /// dynamics much faster than the timestep.
  RADAU_COLLOCATION,
  /// The state at each knot point is an explicit function of the initial state
  /// and all previous inputs. The input is held constant over each timestep.
  ///
  /// This supports explicit ODEs and discrete dynamics. Explicit ODEs are
  /// integrated with rk4(), which is unstable when the timestep exceeds 2.785
  /// times the system's fastest time constant.
  SINGLE_SHOOTING
};

}  // namespace slp
