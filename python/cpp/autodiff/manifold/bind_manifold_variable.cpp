// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>

#include <Eigen/Core>
#include <sleipnir/autodiff/manifold/manifold_point.hpp>
#include <sleipnir/autodiff/manifold/manifold_variable.hpp>

#include "docstrings.hpp"
#include "py_manifold.hpp"

namespace nb = nanobind;

namespace slp {

void bind_manifold_variable(
    nb::class_<ManifoldVariable<PyManifoldRef>, ManifoldPoint<double>>& cls) {
  using namespace nb::literals;

  using V = ManifoldVariable<PyManifoldRef>;

  cls.def("rows", &V::rows, DOC(slp, ManifoldVariable, rows));
  cls.def("cols", &V::cols, DOC(slp, ManifoldVariable, cols));
  cls.def("expression", &V::expression, nb::rv_policy::reference_internal,
          DOC(slp, ManifoldVariable, expression));
  cls.def("value", &V::value, DOC(slp, ManifoldVariable, value));
  cls.def(
      "set_value",
      [](V& self, const Eigen::MatrixXd& values) { self.set_value(values); },
      "values"_a, DOC(slp, ManifoldVariable, set_value));
}

}  // namespace slp
