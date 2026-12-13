// Copyright (c) Sleipnir contributors

#include <nanobind/nanobind.h>
#include <nanobind/operators.h>

#include <gch/small_vector.hpp>
#include <sleipnir/autodiff/real.hpp>

#include "docstrings.hpp"
#include "small_vector_caster.hpp"

namespace nb = nanobind;

namespace slp {

void bind_inequality_constraints(
    nb::class_<InequalityConstraints<double>>& cls) {
  using namespace nb::literals;

  cls.def(
      "__init__",
      [](InequalityConstraints<double>* self,
         const gch::small_vector<InequalityConstraints<double>>&
             inequality_constraints) {
        new (self) InequalityConstraints<double>{};
        for (const auto& elem : inequality_constraints) {
          self->constraints.insert(self->constraints.end(),
                                   elem.constraints.begin(),
                                   elem.constraints.end());
          self->strict.insert(self->strict.end(), elem.strict.begin(),
                              elem.strict.end());
        }
      },
      "inequality_constraints"_a,
      DOC(slp, InequalityConstraints, InequalityConstraints));
  cls.def(
      "__bool__",
      [](InequalityConstraints<double>& self) -> bool { return self; },
      nb::is_operator(), DOC(slp, InequalityConstraints, operator, bool));
}

}  // namespace slp
