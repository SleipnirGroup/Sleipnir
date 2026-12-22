// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/sparse.h>
#include <nanobind/nanobind.h>

#include <sleipnir/autodiff/jacobian.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>

#include "docstrings.hpp"
#include "real_vector_caster.hpp"

namespace nb = nanobind;

namespace slp {

void bind_jacobian(nb::class_<Jacobian<double>>& cls) {
  using namespace nb::literals;

  cls.def(nb::init<Real<double>, Real<double>>(), "expression"_a, "wrt"_a,
          DOC(slp, Jacobian, Jacobian));
  cls.def(nb::init<Real<double>, RealVector<double>>(), "expression"_a, "wrt"_a,
          DOC(slp, Jacobian, Jacobian));
  cls.def(nb::init<RealVector<double>, RealVector<double>>(), "expressions"_a,
          "wrt"_a, DOC(slp, Jacobian, Jacobian));
  cls.def("expression", &Jacobian<double>::expression,
          DOC(slp, Jacobian, expression));
  cls.def("value", &Jacobian<double>::value, DOC(slp, Jacobian, value));
}

}  // namespace slp
