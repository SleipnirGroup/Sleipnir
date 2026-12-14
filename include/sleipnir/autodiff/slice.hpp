// Copyright (c) Sleipnir contributors

#pragma once

#include <limits>

#include "sleipnir/util/assert.hpp"
#include "sleipnir/util/symbol_exports.hpp"

namespace slp {

namespace detail {

/// The indices a slice selects from a sequence of known length.
///
/// The selected indices are offset + i * stride for 0 ≤ i < extent.
struct ResolvedSlice {
  /// The first selected index.
  int offset;

  /// The number of selected indices.
  int extent;

  /// The signed distance between consecutive selected indices.
  int stride;

  /// Constructs a ResolvedSlice.
  ///
  /// @param offset The first selected index.
  /// @param extent The number of selected indices.
  /// @param stride The signed distance between consecutive selected indices.
  constexpr explicit ResolvedSlice(int offset, int extent, int stride)
      : offset{offset}, extent{extent}, stride{stride} {}

  /// Returns the indices that a slice of this slice's elements selects from the
  /// underlying sequence.
  ///
  /// @param inner The indices selected from this slice's elements.
  /// @return The indices selected from the underlying sequence.
  constexpr ResolvedSlice compose(const ResolvedSlice& inner) const {
    return ResolvedSlice{offset + inner.offset * stride, inner.extent,
                         inner.stride * stride};
  }
};

}  // namespace detail

/// A selection of elements from a sequence, such as the rows or columns of a
/// matrix.
///
/// Slices are made by all, first(), last(), from(), range(), or an int index,
/// then optionally strided with stride(). Negative indices count from the end
/// of the sequence.
class SLEIPNIR_DLLEXPORT Slice {
 public:
  /// Constructs a slice of one element.
  ///
  /// @param index The element's index.
  // NOLINTNEXTLINE(google-explicit-constructor)
  constexpr Slice(int index)
      : m_start{index},
        m_stop{index == -1 ? std::numeric_limits<int>::max() : index + 1} {}

  /// Returns every |stride|th element of this slice, starting from its last
  /// element if stride < 0.
  ///
  /// @param stride The distance between selected elements.
  /// @pre stride ≠ 0.
  /// @return The strided slice.
  constexpr Slice stride(int stride) const {
    slp_assert(stride != 0);

    Slice slice = *this;

    // Avoid UB for -stride if stride is INT_MIN. Both strides select one
    // element.
    if (stride == std::numeric_limits<int>::min()) {
      slice.m_stride = -std::numeric_limits<int>::max();
    } else {
      slice.m_stride = stride;
    }

    return slice;
  }

  /// Returns the indices this slice selects from a sequence of the given
  /// length.
  ///
  /// @param length The sequence length.
  /// @return The selected indices.
  constexpr detail::ResolvedSlice resolve(int length) const {
    auto clamp = [&](int index) {
      if (index < 0) {
        index += length;
        return index < 0 ? 0 : index;
      } else {
        return index > length ? length : index;
      }
    };

    int lower = clamp(m_start);
    int upper = clamp(m_stop);
    if (upper <= lower) {
      return detail::ResolvedSlice{lower, 0, m_stride};
    }

    int step = m_stride < 0 ? -m_stride : m_stride;
    int extent = (upper - lower - 1) / step + 1;
    return detail::ResolvedSlice{m_stride < 0 ? upper - 1 : lower, extent,
                                 m_stride};
  }

  friend constexpr Slice range(int start, int stop);

 private:
  int m_start = 0;
  int m_stop = 0;
  int m_stride = 1;

  constexpr Slice(int start, int stop) : m_start{start}, m_stop{stop} {}
};

/// Returns the elements from start to stop.
///
/// @param start The start index (inclusive).
/// @param stop The stop index (exclusive).
/// @return The slice.
constexpr Slice range(int start, int stop) {
  return Slice{start, stop};
}

/// All elements.
inline constexpr Slice all = range(0, std::numeric_limits<int>::max());

/// Returns the first n elements.
///
/// @param n The number of elements.
/// @pre n ≥ 0.
/// @return The slice.
constexpr Slice first(int n) {
  slp_assert(n >= 0);
  return range(0, n);
}

/// Returns the last n elements.
///
/// @param n The number of elements.
/// @pre n ≥ 0.
/// @return The slice.
constexpr Slice last(int n) {
  slp_assert(n >= 0);
  if (n == 0) {
    return range(std::numeric_limits<int>::max(),
                 std::numeric_limits<int>::max());
  } else {
    return range(-n, std::numeric_limits<int>::max());
  }
}

/// Returns the elements from start to the end.
///
/// @param start The start index (inclusive).
/// @return The slice.
constexpr Slice from(int start) {
  return range(start, std::numeric_limits<int>::max());
}

}  // namespace slp
