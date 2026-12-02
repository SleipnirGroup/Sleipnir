// Copyright (c) Sleipnir contributors

#pragma once

namespace slp {

/// The number of rows or columns of a Matrix whose size is only known at
/// runtime.
inline constexpr int Dynamic = -1;

template <typename Element, int Rows = Dynamic, int Cols = Dynamic>
  requires(Rows == 1 || Rows == Dynamic) && (Cols == 1 || Cols == Dynamic)
class Matrix;

}  // namespace slp
