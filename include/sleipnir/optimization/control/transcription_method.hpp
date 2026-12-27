// Copyright (c) Sleipnir contributors

#pragma once

#include <stdint.h>

namespace slp {

/// Enum describing an OCP transcription method.
enum class TranscriptionMethod : uint8_t {
  /// The state at each knot point is made of decision variables constrained to
  /// the integrated dynamics from the previous knot point.
  DIRECT_TRANSCRIPTION,
  /// The trajectory is modeled as a series of cubic polynomials where the
  /// centerpoint slope is constrained.
  DIRECT_COLLOCATION,
  /// The state at each knot point is an explicit function of the initial state
  /// and all previous inputs.
  SINGLE_SHOOTING
};

}  // namespace slp
