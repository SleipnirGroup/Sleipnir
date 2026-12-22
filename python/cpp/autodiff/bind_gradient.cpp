// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/sparse.h>
#include <nanobind/nanobind.h>

#include <Eigen/SparseCore>
#include <sleipnir/autodiff/gradient.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>

#include "docstrings.hpp"
#include "real_vector_caster.hpp"

namespace nb = nanobind;

namespace slp {

void bind_gradient(nb::class_<Gradient<double>>& cls) {
  using namespace nb::literals;

  cls.def(nb::init<Real<double>, Real<double>>(), "expression"_a, "wrt"_a,
          DOC(slp, Gradient, Gradient));
  cls.def(nb::init<Real<double>, RealVector<double>>(), "expression"_a, "wrt"_a,
          DOC(slp, Gradient, Gradient, 2));
  cls.def("expression", &Gradient<double>::expression,
          DOC(slp, Gradient, expression));
  cls.def(
      "value",
      [](Gradient<double>& self) {
        return Eigen::SparseMatrix<double>{self.value()};
      },
      DOC(slp, Gradient, value));
}

}  // namespace slp
