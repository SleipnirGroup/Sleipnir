// Copyright (c) Sleipnir contributors

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/stl/detail/nb_list.h>

#include <gch/small_vector.hpp>

namespace nanobind::detail {

/// Type caster for gch::small_vector, which converts to and from a Python list.
///
/// @tparam T Element type.
/// @tparam InlineCapacity Number of elements stored inline.
/// @tparam Allocator Allocator type.
template <typename T, unsigned InlineCapacity, typename Allocator>
struct type_caster<gch::small_vector<T, InlineCapacity, Allocator>>
    : list_caster<gch::small_vector<T, InlineCapacity, Allocator>, T> {};

}  // namespace nanobind::detail
