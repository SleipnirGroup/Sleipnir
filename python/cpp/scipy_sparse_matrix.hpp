// Copyright (c) Sleipnir contributors

#pragma once

#include <nanobind/eigen/sparse.h>
#include <nanobind/nanobind.h>

#include <stdint.h>

#include <exception>
#include <utility>

#include <Eigen/SparseCore>

namespace slp {

/// A SciPy sparse matrix.
///
/// The caster only accepts SciPy sparse matrices and arrays. Eigen's sparse
/// caster also converts scalars and dense arrays, which would give products
/// with them the wrong shapes.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
struct SciPySparseMatrix {
  /// The matrix.
  Eigen::SparseMatrix<Scalar> value;
};

}  // namespace slp

namespace nanobind::detail {

/// Type caster for SciPySparseMatrix.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
struct type_caster<slp::SciPySparseMatrix<Scalar>> {
  using Caster = make_caster<Eigen::SparseMatrix<Scalar>>;

  NB_TYPE_CASTER(slp::SciPySparseMatrix<Scalar>, Caster::Name)

  /// Converts a SciPy sparse matrix to a SciPySparseMatrix.
  ///
  /// @param src The Python object.
  /// @param flags Cast flags.
  /// @param cleanup Cleanup list.
  /// @return True if src is a SciPy sparse matrix that converts to Scalar.
  bool from_python(handle src, uint32_t flags, cleanup_list* cleanup) noexcept {
    try {
      if (!cast<bool>(module_::import_("scipy.sparse").attr("issparse")(src))) {
        return false;
      }
    } catch (const std::exception&) {
      return false;
    }

    Caster caster;
    if (!caster.from_python(src, flags, cleanup)) {
      return false;
    }
    value.value = std::move(caster.value);
    return true;
  }
};

}  // namespace nanobind::detail
