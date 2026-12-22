// Copyright (c) Sleipnir contributors

#pragma once

#include <gch/small_vector.hpp>

#include "sleipnir/autodiff/detail/sleipnir_base.hpp"

namespace slp::detail {

/// The elements and dimensions of a matrix, independent of its compile-time
/// shape.
///
/// It's the base class of every Matrix with the same element type, so a
/// function parameter of this type can deduce the element type from matrices
/// with different compile-time shapes.
///
/// @tparam Element Element type.
template <typename Element>
class MatrixStorage : public SleipnirBase {
 protected:
  /// Constructs storage with no rows or columns.
  MatrixStorage() = default;

  /// Constructs storage with the given dimensions and no elements.
  ///
  /// @param rows The number of matrix rows.
  /// @param cols The number of matrix columns.
  MatrixStorage(int rows, int cols) : m_rows{rows}, m_cols{cols} {}

  /// The elements in row-major order.
  gch::small_vector<Element> m_storage;

  /// The number of rows.
  int m_rows = 0;

  /// The number of columns.
  int m_cols = 0;
};

}  // namespace slp::detail
