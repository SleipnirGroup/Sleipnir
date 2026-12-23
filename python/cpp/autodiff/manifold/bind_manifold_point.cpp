// Copyright (c) Sleipnir contributors

#include <nanobind/nanobind.h>

#include <sleipnir/autodiff/manifold/manifold_point.hpp>

#include "docstrings.hpp"
#include "real_vector_caster.hpp"  // IWYU pragma: keep

namespace nb = nanobind;

namespace slp {

void bind_manifold_point(nb::class_<ManifoldPoint<double>>& cls) {
  using P = ManifoldPoint<double>;

  cls.def("tangent_displacement", &P::tangent_displacement,
          DOC(slp, ManifoldPoint, tangent_displacement));
  cls.def("tangent_variables", &P::tangent_variables,
          DOC(slp, ManifoldPoint, tangent_variables));
}

}  // namespace slp
