// Copyright (c) Sleipnir contributors

#pragma once

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/trampoline.h>

#include <utility>

#include <Eigen/Core>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/optimization/manifold/manifold.hpp>
#include <sleipnir/optimization/manifold/manifold_point.hpp>

#include "real_vector_caster.hpp"  // IWYU pragma: keep

namespace nb = nanobind;

namespace slp {

/// Trampoline that lets Python classes derive from Manifold.
///
/// Python overrides of retraction() and log() return their result
/// instead of writing to an argument. The result may have any shape; its
/// entries are read in row-major order.
class PyManifold : public Manifold<double> {
 public:
  NB_TRAMPOLINE(Manifold<double>);

  int tangent_size(int rows, int cols) const override {
    NB_OVERRIDE_PURE(tangent_size, rows, cols);
  }

  void retraction(int rows, int cols, Eigen::Ref<const DenseVector> x, double α,
                  Eigen::Ref<const DenseVector> p,
                  Eigen::Ref<DenseVector> result) const override {
    result = call("retraction", rows, cols, DenseVector{x}, α, DenseVector{p});
  }

  void log(int rows, int cols, Eigen::Ref<const DenseVector> x,
           Eigen::Ref<const DenseVector> y,
           Eigen::Ref<DenseVector> result) const override {
    result = call("log", rows, cols, DenseVector{x}, DenseVector{y});
  }

  RealMatrix<double> retraction_taylor(
      const RealMatrix<double>& x, const RealVector<double>& p) const override {
    NB_OVERRIDE_PURE(retraction_taylor, x, p);
  }

 private:
  /// Calls a Python override that returns an array, and returns the array's
  /// entries in row-major order.
  ///
  /// @param name The override's name.
  /// @param args The override's arguments.
  /// @return The array's entries.
  template <typename... Args>
  DenseVector call(const char* name, Args&&... args) const {
    // The ticket holds the GIL, so the result is converted within its scope
    nb::detail::ticket ticket{nb_trampoline, name, nb::detail::str_hash(name),
                              true};
    nb::object result =
        nb_trampoline.base().attr(ticket.key)(std::forward<Args>(args)...);
    return nb::cast<DenseVector>(
        nb::module_::import_("numpy").attr("ravel")(result));
  }
};

/// A copyable manifold that forwards to a Python manifold and holds a reference
/// to it.
class PyManifoldRef final : public Manifold<double> {
 public:
  /// Holds the manifold point that the binding constructs the Python manifold's
  /// point_type from.
  struct Point {
    /// Constructs the holder.
    ///
    /// @param manifold The manifold.
    /// @param point The manifold point.
    Point([[maybe_unused]]
          const PyManifoldRef& manifold,
          ManifoldPoint<double> point)
        : point{std::move(point)} {}

    /// The manifold point.
    ManifoldPoint<double> point;
  };

  /// Constructs a reference to a Python manifold.
  ///
  /// @param manifold The manifold, which must be a Python object.
  explicit PyManifoldRef(const Manifold<double>& manifold)
      : m_object{nb::borrow(nb::find(&manifold))}, m_manifold{&manifold} {}

  int tangent_size(int rows, int cols) const override {
    return m_manifold->tangent_size(rows, cols);
  }

  void retraction(int rows, int cols, Eigen::Ref<const DenseVector> x, double α,
                  Eigen::Ref<const DenseVector> p,
                  Eigen::Ref<DenseVector> result) const override {
    m_manifold->retraction(rows, cols, x, α, p, result);
  }

  void log(int rows, int cols, Eigen::Ref<const DenseVector> x,
           Eigen::Ref<const DenseVector> y,
           Eigen::Ref<DenseVector> result) const override {
    m_manifold->log(rows, cols, x, y, result);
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
