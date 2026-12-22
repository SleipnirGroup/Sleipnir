// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/sparse.h>
#include <nanobind/nanobind.h>

#include <sleipnir/autodiff/hessian.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>

#include "docstrings.hpp"
#include "real_vector_caster.hpp"

namespace nb = nanobind;

namespace slp {

void bind_hessian(nb::class_<Hessian<double>>& cls) {
  using namespace nb::literals;

  cls.def(nb::init<Real<double>, Real<double>>(), "expression"_a, "wrt"_a,
          DOC(slp, Hessian, Hessian));
  cls.def(nb::init<Real<double>, RealVector<double>>(), "expression"_a, "wrt"_a,
          DOC(slp, Hessian, Hessian));
  cls.def("expression", &Hessian<double>::expression,
          DOC(slp, Hessian, expression));
  cls.def("value", &Hessian<double>::value, DOC(slp, Hessian, value));
}

}  // namespace slp
