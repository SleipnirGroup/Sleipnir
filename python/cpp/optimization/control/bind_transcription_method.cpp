// Copyright (c) Sleipnir contributors

#include <nanobind/nanobind.h>

#include <sleipnir/optimization/control/transcription_method.hpp>

#include "docstrings.hpp"

namespace nb = nanobind;

namespace slp {

void bind_transcription_method(nb::enum_<TranscriptionMethod>& e) {
  e.value("DIRECT_TRANSCRIPTION", TranscriptionMethod::DIRECT_TRANSCRIPTION,
          DOC(slp, TranscriptionMethod, DIRECT_TRANSCRIPTION));
  e.value("HERMITE_SIMPSON_COLLOCATION",
          TranscriptionMethod::HERMITE_SIMPSON_COLLOCATION,
          DOC(slp, TranscriptionMethod, HERMITE_SIMPSON_COLLOCATION));
  e.value("RADAU_COLLOCATION", TranscriptionMethod::RADAU_COLLOCATION,
          DOC(slp, TranscriptionMethod, RADAU_COLLOCATION));
  e.value("SINGLE_SHOOTING", TranscriptionMethod::SINGLE_SHOOTING,
          DOC(slp, TranscriptionMethod, SINGLE_SHOOTING));
}

}  // namespace slp
