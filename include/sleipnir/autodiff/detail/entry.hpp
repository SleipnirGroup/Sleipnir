// Copyright (c) Sleipnir contributors

#pragma once

#include <utility>

#include "sleipnir/util/concepts.hpp"

namespace slp::detail {

/// Returns entry (row, col) of a matrix operand.
///
/// @tparam T Matrix operand type.
/// @param m The matrix operand.
/// @param row The entry's row.
/// @param col The entry's column.
/// @return The entry.
template <typename T>
decltype(auto) entry(const T& m, int row, int col) {
  if constexpr (EigenSparseMatrix<T>) {
    return m.coeff(row, col);
  } else if constexpr (EigenDiagonalMatrix<T>) {
    using Entry = typename T::Scalar;
    return row == col ? Entry(m.diagonal()[row]) : Entry(0);
  } else {
    return m[row, col];
  }
}

/// The type of a matrix operand's entries as entry() returns them.
///
/// @tparam T Matrix operand type.
template <typename T>
using entry_t = decltype(entry(std::declval<const T&>(), 0, 0));

}  // namespace slp::detail
