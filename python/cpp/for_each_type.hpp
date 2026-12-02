// Copyright (c) Sleipnir contributors

#pragma once

namespace slp {

/// Iterates over a list of types and calls a function with each.
///
/// @tparam Ts The list of types.
/// @tparam F Callable type.
/// @param f The callable.
template <typename... Ts, typename F>
void for_each_type(F f) {
  (f.template operator()<Ts>(), ...);
}

/// A list of types.
///
/// @tparam Ts The types.
template <typename... Ts>
struct type_list {};

/// Calls a function with every combination of types that extends a prefix.
///
/// @tparam Prefix The types already chosen.
template <typename... Prefix>
struct type_product {
  /// Calls a function with the prefix.
  ///
  /// @tparam F Callable type.
  /// @param f The callable.
  template <typename F>
  static void call(F& f) {
    f.template operator()<Prefix...>();
  }

  /// Calls a function with the prefix extended by each type in the first list
  /// and every combination of types from the remaining lists.
  ///
  /// @tparam F Callable type.
  /// @tparam Ts The types in the first list.
  /// @tparam Lists The remaining type lists.
  /// @param f The callable.
  /// @param lists The remaining type lists.
  template <typename F, typename... Ts, typename... Lists>
  static void call(F& f, type_list<Ts...>, Lists... lists) {
    (type_product<Prefix..., Ts>::call(f, lists...), ...);
  }
};

/// Iterates over the Cartesian product of type lists and calls a function with
/// each combination.
///
/// @tparam Lists The type lists.
/// @tparam F Callable type.
/// @param f The callable.
template <typename... Lists, typename F>
void for_each_type_product(F f) {
  type_product<>::call(f, Lists{}...);
}

}  // namespace slp
