// Copyright (c) Sleipnir contributors

#include <limits>

#include <catch2/catch_test_macros.hpp>
#include <sleipnir/autodiff/slice.hpp>

TEST_CASE("Slice - Index", "[Slice]") {
  // +
  {
    auto s = slp::Slice{1}.resolve(3);
    CHECK(s.offset == 1);
    CHECK(s.extent == 1);
    CHECK(s.stride == 1);
  }

  // -1
  {
    auto s = slp::Slice{-1}.resolve(3);
    CHECK(s.offset == 2);
    CHECK(s.extent == 1);
    CHECK(s.stride == 1);
  }

  // -2
  {
    auto s = slp::Slice{-2}.resolve(3);
    CHECK(s.offset == 1);
    CHECK(s.extent == 1);
    CHECK(s.stride == 1);
  }

  // Past end
  {
    auto s = slp::Slice{3}.resolve(3);
    CHECK(s.extent == 0);
  }
}

TEST_CASE("Slice - stride()", "[Slice]") {
  // +
  {
    auto s = slp::all.stride(2).resolve(3);
    CHECK(s.offset == 0);
    CHECK(s.extent == 2);
    CHECK(s.stride == 2);
  }

  // -1
  {
    auto s = slp::all.stride(-1).resolve(3);
    CHECK(s.offset == 2);
    CHECK(s.extent == 3);
    CHECK(s.stride == -1);
  }

  // -2 starts from the last element
  {
    auto s = slp::all.stride(-2).resolve(4);
    CHECK(s.offset == 3);
    CHECK(s.extent == 2);
    CHECK(s.stride == -2);
  }

  // - on a range starts from the range's last element
  {
    auto s = slp::range(1, 4).stride(-2).resolve(5);
    CHECK(s.offset == 3);
    CHECK(s.extent == 2);
    CHECK(s.stride == -2);
  }

  // - on an empty range
  {
    auto s = slp::first(0).stride(-1).resolve(3);
    CHECK(s.extent == 0);
  }

  // INT_MIN
  {
    auto s = slp::all.stride(std::numeric_limits<int>::min()).resolve(3);
    CHECK(s.offset == 2);
    CHECK(s.extent == 1);
    CHECK(s.stride == -std::numeric_limits<int>::max());
  }
}

TEST_CASE("Slice - range()", "[Slice]") {
  // +, +
  {
    auto s = slp::range(1, 2).resolve(3);
    CHECK(s.offset == 1);
    CHECK(s.extent == 1);
    CHECK(s.stride == 1);
  }

  // +, -
  {
    auto s = slp::range(1, -1).resolve(3);
    CHECK(s.offset == 1);
    CHECK(s.extent == 1);
    CHECK(s.stride == 1);
  }

  // -, -
  {
    auto s = slp::range(-2, -1).resolve(3);
    CHECK(s.offset == 1);
    CHECK(s.extent == 1);
    CHECK(s.stride == 1);
  }

  // Stop before start
  {
    auto s = slp::range(2, 1).resolve(3);
    CHECK(s.extent == 0);
  }
}

TEST_CASE("Slice - all", "[Slice]") {
  auto s = slp::all.resolve(3);
  CHECK(s.offset == 0);
  CHECK(s.extent == 3);
  CHECK(s.stride == 1);
}

TEST_CASE("Slice - first()", "[Slice]") {
  {
    auto s = slp::first(2).resolve(3);
    CHECK(s.offset == 0);
    CHECK(s.extent == 2);
    CHECK(s.stride == 1);
  }

  // Empty
  {
    auto s = slp::first(0).resolve(3);
    CHECK(s.extent == 0);
  }

  // Longer than sequence
  {
    auto s = slp::first(5).resolve(3);
    CHECK(s.offset == 0);
    CHECK(s.extent == 3);
  }
}

TEST_CASE("Slice - last()", "[Slice]") {
  {
    auto s = slp::last(2).resolve(3);
    CHECK(s.offset == 1);
    CHECK(s.extent == 2);
    CHECK(s.stride == 1);
  }

  // Empty
  {
    auto s = slp::last(0).resolve(3);
    CHECK(s.extent == 0);
  }

  // Longer than sequence
  {
    auto s = slp::last(5).resolve(3);
    CHECK(s.offset == 0);
    CHECK(s.extent == 3);
  }
}

TEST_CASE("Slice - from()", "[Slice]") {
  // +
  {
    auto s = slp::from(1).resolve(3);
    CHECK(s.offset == 1);
    CHECK(s.extent == 2);
    CHECK(s.stride == 1);
  }

  // -
  {
    auto s = slp::from(-1).resolve(3);
    CHECK(s.offset == 2);
    CHECK(s.extent == 1);
    CHECK(s.stride == 1);
  }

  // Past end
  {
    auto s = slp::from(5).resolve(3);
    CHECK(s.extent == 0);
  }
}

TEST_CASE("Slice - compose()", "[Slice]") {
  // Indices 1, 3, 5, 7 of the underlying sequence
  slp::detail::ResolvedSlice outer{1, 4, 2};

  // Elements 3, 2, 1 of outer
  auto s = outer.compose(slp::detail::ResolvedSlice{3, 3, -1});
  CHECK(s.offset == 7);
  CHECK(s.extent == 3);
  CHECK(s.stride == -2);
}
