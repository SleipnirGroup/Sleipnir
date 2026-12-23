// Copyright (c) Sleipnir contributors

#pragma once

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/trampoline.h>

#include <Eigen/Core>
#include <sleipnir/autodiff/manifold/manifold.hpp>
#include <sleipnir/autodiff/matrix.hpp>

#include "real_vector_caster.hpp"  // IWYU pragma: keep

namespace nb = nanobind;

namespace slp {

/// Trampoline that lets Python classes derive from Manifold.
class PyManifold : public Manifold<double> {
 public:
  NB_TRAMPOLINE(Manifold<double>);

  // The overrides get copies of the arguments, so they can keep them

  DenseMatrix projection(Eigen::Ref<const DenseMatrix> M) const override {
    NB_OVERRIDE_PURE(projection, DenseMatrix{M});
  }

  DenseMatrix retraction(Eigen::Ref<const DenseMatrix> x, double α,
                         Eigen::Ref<const DenseVector> p) const override {
    NB_OVERRIDE_PURE(retraction, DenseMatrix{x}, α, DenseVector{p});
  }

  DenseVector log(Eigen::Ref<const DenseMatrix> x,
                  Eigen::Ref<const DenseMatrix> y) const override {
    NB_OVERRIDE_PURE(log, DenseMatrix{x}, DenseMatrix{y});
  }

  RealMatrix<double> retraction_taylor(
      const RealMatrix<double>& x, const RealVector<double>& p) const override {
    NB_OVERRIDE_PURE(retraction_taylor, x, p);
  }
};

/// A copyable manifold that forwards to a Python manifold and holds a reference
/// to it.
class PyManifoldRef final : public Manifold<double> {
 public:
  /// Constructs a reference to a Python manifold.
  ///
  /// @param manifold The manifold, which must be a Python object.
  explicit PyManifoldRef(const Manifold<double>& manifold)
      : Manifold<double>{manifold.initial_value(), manifold.tangent_size()},
        m_object{nb::borrow(nb::find(&manifold))},
        m_manifold{&manifold} {}

  DenseMatrix projection(Eigen::Ref<const DenseMatrix> M) const override {
    return m_manifold->projection(M);
  }

  DenseMatrix retraction(Eigen::Ref<const DenseMatrix> x, double α,
                         Eigen::Ref<const DenseVector> p) const override {
    return m_manifold->retraction(x, α, p);
  }

  DenseVector log(Eigen::Ref<const DenseMatrix> x,
                  Eigen::Ref<const DenseMatrix> y) const override {
    return m_manifold->log(x, y);
  }

  RealMatrix<double> retraction_taylor(
      const RealMatrix<double>& x, const RealVector<double>& p) const override {
    return m_manifold->retraction_taylor(x, p);
  }

 private:
  nb::object m_object;
  const Manifold<double>* m_manifold;
};

}  // namespace slp
