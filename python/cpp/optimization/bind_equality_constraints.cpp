// Copyright (c) Sleipnir contributors

#include <nanobind/nanobind.h>
#include <nanobind/operators.h>

#include <gch/small_vector.hpp>
#include <sleipnir/autodiff/real.hpp>

#include "docstrings.hpp"
#include "small_vector_caster.hpp"

namespace nb = nanobind;

namespace slp {

void bind_equality_constraints(nb::class_<EqualityConstraints<double>>& cls) {
  using namespace nb::literals;

  cls.def(
      "__init__",
      [](EqualityConstraints<double>* self,
         const gch::small_vector<EqualityConstraints<double>>&
             equality_constraints) {
        new (self) EqualityConstraints<double>{};
        for (const auto& elem : equality_constraints) {
          self->constraints.insert(self->constraints.end(),
                                   elem.constraints.begin(),
                                   elem.constraints.end());
        }
      },
      "equality_constraints"_a,
      DOC(slp, EqualityConstraints, EqualityConstraints));
  cls.def(
      "__bool__",
      [](EqualityConstraints<double>& self) -> bool { return self; },
      nb::is_operator(), DOC(slp, EqualityConstraints, operator, bool));
}

}  // namespace slp
