// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>

#include <Eigen/Core>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/optimization/manifold/manifold.hpp>

#include "docstrings.hpp"
#include "py_manifold.hpp"
#include "real_vector_caster.hpp"  // IWYU pragma: keep

namespace nb = nanobind;

namespace slp {

void bind_manifold(nb::class_<Manifold<double>, PyManifold>& cls) {
  using namespace nb::literals;

  using M = Manifold<double>;

  cls.def(nb::init<>(), "Constructs the manifold.");

  cls.def("tangent_size", &M::tangent_size, "rows"_a, "cols"_a,
          DOC(slp, Manifold, tangent_size));
  cls.def(
      "retraction",
      [](const M& self, int rows, int cols, const Eigen::VectorXd& x, double α,
         const Eigen::VectorXd& p) {
        Eigen::VectorXd result{x.rows()};
        self.retraction(rows, cols, x, α, p, result);
        return result;
      },
      "rows"_a, "cols"_a, "x"_a, "α"_a, "p"_a,
      R"doc(Returns the retraction Rₓ(αp), which maps a step back onto the
manifold.

It must satisfy Rₓ(0) = x, and its Jacobian ∂R/∂p at p = 0 must have full
column rank. Rₓ(αp) should move x a distance proportional to α‖p‖, like an
exponential map.

Parameter ``rows``:
    The number of rows in the point's matrix.

Parameter ``cols``:
    The number of columns in the point's matrix.

Parameter ``x``:
    The point on the manifold.

Parameter ``α``:
    The step size [0, 1].

Parameter ``p``:
    The tangent vector.

Returns:
    The retracted point, whose entries are read in row-major order.)doc");
  cls.def(
      "log",
      [](const M& self, int rows, int cols, const Eigen::VectorXd& x,
         const Eigen::VectorXd& y) {
        Eigen::VectorXd result{self.tangent_size(rows, cols)};
        self.log(rows, cols, x, y, result);
        return result;
      },
      "rows"_a, "cols"_a, "x"_a, "y"_a,
      R"doc(Returns logₓ(y), a tangent vector at x that points from x toward y.

It must satisfy logₓ(Rₓ(p)) = p for p near 0. ‖logₓ(y)‖ should be the
geodesic distance from x to y.

Parameter ``rows``:
    The number of rows in the point's matrix.

Parameter ``cols``:
    The number of columns in the point's matrix.

Parameter ``x``:
    The point on the manifold the tangent space is at.

Parameter ``y``:
    The other point on the manifold.

Returns:
    The tangent vector.)doc");
  cls.def("retraction_taylor", &M::retraction_taylor, "x"_a, "p"_a,
          DOC(slp, Manifold, retraction_taylor));
}

}  // namespace slp
