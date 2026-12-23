// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>

#include <Eigen/Core>
#include <sleipnir/autodiff/manifold/manifold.hpp>

#include "docstrings.hpp"
#include "py_manifold.hpp"
#include "real_vector_caster.hpp"  // IWYU pragma: keep

namespace nb = nanobind;

namespace slp {

void bind_manifold(nb::class_<Manifold<double>, PyManifold>& cls) {
  using namespace nb::literals;

  using Base = Manifold<double>;

  cls.def(nb::init<Eigen::MatrixXd, int>(), "initial_value"_a, "tangent_size"_a,
          DOC(slp, Manifold, Manifold));

  cls.def("rows", &Base::rows, DOC(slp, Manifold, rows));
  cls.def("cols", &Base::cols, DOC(slp, Manifold, cols));
  cls.def("tangent_size", &Base::tangent_size,
          DOC(slp, Manifold, tangent_size));
  // The initial value is returned by value so Python code can't modify the
  // manifold's copy
  cls.def("initial_value", &Base::initial_value, nb::rv_policy::copy,
          DOC(slp, Manifold, initial_value));
  cls.def(
      "projection",
      [](const Base& self, const Eigen::MatrixXd& M) {
        return self.projection(M);
      },
      "M"_a, DOC(slp, Manifold, projection));
  cls.def(
      "retraction",
      [](const Base& self, const Eigen::MatrixXd& x, double α,
         const Eigen::VectorXd& p) { return self.retraction(x, α, p); },
      "x"_a, "α"_a, "p"_a, DOC(slp, Manifold, retraction));
  cls.def(
      "log",
      [](const Base& self, const Eigen::MatrixXd& x, const Eigen::MatrixXd& y) {
        return self.log(x, y);
      },
      "x"_a, "y"_a, DOC(slp, Manifold, log));
  cls.def("retraction_taylor", &Base::retraction_taylor, "x"_a, "p"_a,
          DOC(slp, Manifold, retraction_taylor));
}

}  // namespace slp
