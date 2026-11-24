// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>

#include <Eigen/Core>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/optimization/manifold/manifold_point.hpp>

#include "docstrings.hpp"

namespace nb = nanobind;

namespace slp {

void bind_manifold_point(nb::class_<ManifoldPoint<double>>& cls) {
  using namespace nb::literals;

  using P = ManifoldPoint<double>;

  cls.def("rows", &P::rows, DOC(slp, ManifoldPoint, rows));
  cls.def("cols", &P::cols, DOC(slp, ManifoldPoint, cols));
  cls.def("local_parameterization", &P::local_parameterization,
          nb::rv_policy::reference_internal,
          DOC(slp, ManifoldPoint, local_parameterization));
  cls.def("value", &P::value, DOC(slp, ManifoldPoint, value));
  cls.def(
      "set_value",
      [](ManifoldPoint<double>& self, const Eigen::MatrixXd& values) {
        self.set_value(values);
      },
      "values"_a, DOC(slp, ManifoldPoint, set_value));
}

}  // namespace slp
