// Copyright (c) Sleipnir contributors

#pragma once

#include <stdexcept>
#include <tuple>

namespace slp {

/// Converts a Python element index, which may be negative, into a matrix's
/// storage index.
///
/// @tparam Mat Matrix type.
/// @param mat The matrix.
/// @param index The Python index.
/// @return The storage index.
/// @throws std::out_of_range if the index is out of bounds.
template <typename Mat>
int element_index(const Mat& mat, int index) {
  int size = static_cast<int>(mat.size());
  if (index < 0) {
    index += size;
  }
  if (index < 0 || index >= size) {
    throw std::out_of_range("Index out of bounds");
  }
  return index;
}

/// Converts a Python (row, col) index, whose elements may be negative, into a
/// matrix's row and column.
///
/// @tparam Mat Matrix type.
/// @param mat The matrix.
/// @param indices The Python (row, col) index.
/// @return The row and column.
/// @throws std::out_of_range if the index is out of bounds.
template <typename Mat>
std::tuple<int, int> element_index(const Mat& mat,
                                   std::tuple<int, int> indices) {
  auto [row, col] = indices;
  if (row < 0) {
    row += mat.rows();
  }
  if (col < 0) {
    col += mat.cols();
  }
  if (row < 0 || row >= mat.rows() || col < 0 || col >= mat.cols()) {
    throw std::out_of_range("Index out of bounds");
  }
  return {row, col};
}

}  // namespace slp
