// Copyright (c) Sleipnir contributors

#pragma once

#include <nanobind/nanobind.h>

#include <stdint.h>

#include <Eigen/Core>
#include <sleipnir/autodiff/matrix.hpp>

namespace nanobind::detail {

/// Type caster for Real matrices with a fixed number of rows or columns.
///
/// Python only has RealMatrix, so these convert to and from it.
///
/// @tparam Rows Number of rows at compile time.
/// @tparam Cols Number of columns at compile time.
template <int Rows, int Cols>
  requires(Rows != slp::Dynamic || Cols != slp::Dynamic)
struct type_caster<slp::Matrix<slp::Real<double>, Rows, Cols>> {
  using Shaped = slp::Matrix<slp::Real<double>, Rows, Cols>;
  using Caster = make_caster<slp::RealMatrix<double>>;

  NB_TYPE_CASTER(Shaped, Caster::Name)

  /// Converts a Python RealMatrix to a matrix with this shape.
  ///
  /// @param src The Python object.
  /// @param flags Cast flags.
  /// @param cleanup Cleanup list.
  /// @return True if src is a RealMatrix with a compatible shape.
  bool from_python(handle src, uint32_t flags, cleanup_list* cleanup) noexcept {
    Caster caster;
    if (!caster.from_python(src, flags, cleanup)) {
      return false;
    }

    const slp::RealMatrix<double>& matrix = caster;
    if ((Rows != slp::Dynamic && matrix.rows() != Rows) ||
        (Cols != slp::Dynamic && matrix.cols() != Cols)) {
      return false;
    }

    value = Value{matrix};
    return true;
  }

  /// Converts a matrix with this shape to a Python RealMatrix.
  ///
  /// @param value The matrix.
  /// @param cleanup Cleanup list.
  /// @return The Python RealMatrix.
  static handle from_cpp(const Value& value, rv_policy,
                         cleanup_list* cleanup) noexcept {
    return Caster::from_cpp(slp::RealMatrix<double>{value}, rv_policy::move,
                            cleanup);
  }
};

}  // namespace nanobind::detail
