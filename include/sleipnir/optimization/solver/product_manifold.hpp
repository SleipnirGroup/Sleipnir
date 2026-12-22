// Copyright (c) Sleipnir contributors

#pragma once

#include <concepts>
#include <span>
#include <type_traits>
#include <utility>

#include <Eigen/Core>
#include <gch/small_vector.hpp>

#include "sleipnir/autodiff/manifold/manifold.hpp"
#include "sleipnir/optimization/solver/non_euclidean_segment.hpp"
#include "sleipnir/util/assert.hpp"
#include "sleipnir/util/detail/polymorphic.hpp"

// See docs/algorithms.md#Manifold_optimization for a derivation of the
// retractions and log maps used here.

namespace slp {

/// The manifold the decision variables lie on.
///
/// Decision variables outside every segment are Euclidean, so the manifold is a
/// product of the segments' manifolds and a Euclidean space. The manifold
/// starts empty, and append_euclidean() and append() add decision variables to
/// it.
///
/// A point x on the manifold is a vector of ambient_dimension() entries. Steps
/// p are tangent vectors with tangent_dimension() entries. Each tangent
/// coordinate of a Euclidean decision variable is that decision variable, so
/// Rₓ(p) = x + p in a Euclidean space.
///
/// Optimizing f(x) on the manifold optimizes f(Rₓ(p)) over p near p = 0, so
/// matrix callbacks take derivatives with respect to the tangent coordinates p
/// at p = 0.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class ProductManifold {
 public:
  /// Type alias for dense vector.
  using DenseVector = Eigen::VectorX<Scalar>;

  /// Appends Euclidean decision variables.
  ///
  /// @param dimension The number of decision variables.
  /// @pre dimension ≥ 0.
  void append_euclidean(int dimension) {
    slp_assert(dimension >= 0);

    if (dimension == 0) {
      return;
    }

    // Extend the last Euclidean run if it ends at the last decision variable
    if (!m_euclidean_runs.empty() &&
        m_euclidean_runs.back().ambient_offset + m_euclidean_runs.back().size ==
            m_ambient_dimension) {
      m_euclidean_runs.back().size += dimension;
    } else {
      m_euclidean_runs.push_back(
          {m_ambient_dimension, m_tangent_dimension, dimension});
    }
    m_ambient_dimension += dimension;
    m_tangent_dimension += dimension;
  }

  /// Appends a segment of decision variables constrained to a manifold.
  ///
  /// @tparam M The manifold's type.
  /// @param manifold The manifold. The product manifold stores a copy.
  /// @param dimensions The rows, then the columns, of the point's matrix,
  ///     omitting any the manifold fixes with ROWS or COLS.
  /// @pre manifold.tangent_size(rows, cols) ≥ 1 for the point's rows and
  ///     columns.
  template <typename M, std::same_as<int>... Dimensions>
    requires std::derived_from<std::remove_cvref_t<M>, Manifold<Scalar>> &&
             (sizeof...(Dimensions) ==
              detail::FREE_DIMENSIONS<std::remove_cvref_t<M>>)
  void append(M&& manifold, Dimensions... dimensions) {
    const auto [rows, cols] =
        detail::point_shape<std::remove_cvref_t<M>>(dimensions...);
    const auto& segment = m_non_euclidean_segments.emplace_back(
        detail::polymorphic<Manifold<Scalar>>{std::forward<M>(manifold)},
        m_ambient_dimension, m_tangent_dimension, rows, cols);
    slp_assert(segment.tangent_size() >= 1);

    m_ambient_dimension += segment.ambient_size();
    m_tangent_dimension += segment.tangent_size();
  }

  /// Returns the number of decision variables.
  ///
  /// @return The number of decision variables.
  int ambient_dimension() const { return m_ambient_dimension; }

  /// Returns the dimension of the tangent space.
  ///
  /// @return The dimension of the tangent space.
  int tangent_dimension() const { return m_tangent_dimension; }

  /// Returns the non-Euclidean segments in order of ambient offset.
  ///
  /// @return The non-Euclidean segments.
  std::span<const NonEuclideanSegment<Scalar>> non_euclidean_segments() const {
    return m_non_euclidean_segments;
  }

  /// Returns the retraction Rₓ(αp), which maps a step back onto the manifold.
  ///
  /// @param x The point on the manifold.
  /// @param α The step size [0, 1].
  /// @param p The tangent vector.
  /// @pre x.rows() = ambient_dimension().
  /// @pre p.rows() = tangent_dimension().
  /// @return The retracted point.
  DenseVector retraction(const DenseVector& x, Scalar α,
                         const DenseVector& p) const {
    slp_assert(x.rows() == m_ambient_dimension);
    slp_assert(p.rows() == m_tangent_dimension);

    DenseVector result{m_ambient_dimension};

    for (const auto& run : m_euclidean_runs) {
      result.segment(run.ambient_offset, run.size) =
          x.segment(run.ambient_offset, run.size) +
          α * p.segment(run.tangent_offset, run.size);
    }
    for (const auto& segment : m_non_euclidean_segments) {
      segment.type().retraction(
          segment.rows(), segment.cols(),
          x.segment(segment.ambient_offset(), segment.ambient_size()), α,
          p.segment(segment.tangent_offset(), segment.tangent_size()),
          result.segment(segment.ambient_offset(), segment.ambient_size()));
    }

    return result;
  }

  /// Returns logₓ(y), a tangent vector at x that points from x toward y.
  ///
  /// It satisfies logₓ(Rₓ(p)) = p for p near 0.
  ///
  /// @param x The point on the manifold the tangent space is at.
  /// @param y The other point on the manifold.
  /// @pre x.rows() = ambient_dimension().
  /// @pre y.rows() = ambient_dimension().
  /// @return The tangent vector.
  DenseVector log(const DenseVector& x, const DenseVector& y) const {
    slp_assert(x.rows() == m_ambient_dimension);
    slp_assert(y.rows() == m_ambient_dimension);

    DenseVector result{m_tangent_dimension};
    for (const auto& run : m_euclidean_runs) {
      result.segment(run.tangent_offset, run.size) =
          y.segment(run.ambient_offset, run.size) -
          x.segment(run.ambient_offset, run.size);
    }
    for (const auto& segment : m_non_euclidean_segments) {
      segment.type().log(
          segment.rows(), segment.cols(),
          x.segment(segment.ambient_offset(), segment.ambient_size()),
          y.segment(segment.ambient_offset(), segment.ambient_size()),
          result.segment(segment.tangent_offset(), segment.tangent_size()));
    }
    return result;
  }

  /// A run of consecutive Euclidean decision variables.
  struct EuclideanRun {
    /// Index of the run's first decision variable.
    int ambient_offset;
    /// Index of the run's first tangent coordinate.
    int tangent_offset;
    /// The number of decision variables in the run.
    int size;
  };

  /// Returns the runs of Euclidean decision variables in order of ambient
  /// offset.
  ///
  /// @return The runs of Euclidean decision variables.
  std::span<const EuclideanRun> euclidean_runs() const {
    return m_euclidean_runs;
  }

 private:
  int m_ambient_dimension = 0;
  int m_tangent_dimension = 0;
  gch::small_vector<EuclideanRun> m_euclidean_runs;
  gch::small_vector<NonEuclideanSegment<Scalar>> m_non_euclidean_segments;
};

}  // namespace slp
