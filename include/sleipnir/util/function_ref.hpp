// Copyright (c) Sleipnir contributors

#pragma once

#include <functional>
#include <memory>
#include <type_traits>
#include <utility>

namespace slp {

template <class F>
class function_ref;

/// An implementation of std::function_ref, a lightweight non-owning reference
/// to a callable.
template <class R, class... Args>
class function_ref<R(Args...)> {
 public:
  /// Constructs a `function_ref` referring to the function `f`.
  ///
  /// @tparam F Function type.
  /// @param f Function to which to refer.
  template <class F>
    requires(std::is_function_v<F> && std::is_invocable_r_v<R, F*, Args...>)
  // NOLINTNEXTLINE(google-explicit-constructor)
  function_ref(F* f) noexcept
      : storage_{.function = reinterpret_cast<void (*)()>(f)},
        callback_{[](Storage storage, Args... args) -> R {
          return std::invoke_r<R>(reinterpret_cast<F*>(storage.function),
                                  std::forward<Args>(args)...);
        }} {}

  /// Constructs a `function_ref` referring to the callable `f`.
  ///
  /// @tparam F Callable type.
  /// @param f Callable to which to refer.
  template <class F>
    requires(!std::is_same_v<std::remove_cvref_t<F>, function_ref> &&
             !std::is_member_pointer_v<std::remove_reference_t<F>> &&
             std::is_invocable_r_v<R, std::remove_reference_t<F>&, Args...>)
  // NOLINTNEXTLINE(google-explicit-constructor)
  constexpr function_ref(F&& f) noexcept
      : callback_{[](Storage storage, Args... args) -> R {
          using T = std::remove_reference_t<F>;
          if constexpr (std::is_function_v<T>) {
            return std::invoke_r<R>(reinterpret_cast<T*>(storage.function),
                                    std::forward<Args>(args)...);
          } else {
            return std::invoke_r<R>(*static_cast<T*>(storage.object),
                                    std::forward<Args>(args)...);
          }
        }} {
    if constexpr (std::is_function_v<std::remove_reference_t<F>>) {
      storage_.function = reinterpret_cast<void (*)()>(f);
    } else {
      storage_.object = const_cast<void*>(
          static_cast<const volatile void*>(std::addressof(f)));
    }
  }

  /// Creates a `function_ref` which refers to the same callable as `rhs`.
  ///
  /// @param rhs Other `function_ref`.
  constexpr function_ref(const function_ref& rhs) noexcept = default;

  /// Makes `*this` refer to the same callable as `rhs`.
  ///
  /// @param rhs Other `function_ref`.
  /// @return `*this`
  constexpr function_ref& operator=(const function_ref& rhs) noexcept = default;

  /// Assignment from a callable other than a `function_ref` or function
  /// pointer is deleted.
  template <class T>
    requires(!std::is_same_v<T, function_ref> && !std::is_pointer_v<T>)
  function_ref& operator=(T) = delete;

  /// Calls the referred callable with the given arguments.
  ///
  /// @param args The arguments.
  /// @return The return value of the callable.
  R operator()(Args... args) const {
    return callback_(storage_, std::forward<Args>(args)...);
  }

 private:
  union Storage {
    void* object;
    void (*function)();
  };

  Storage storage_;
  R (*callback_)(Storage, Args...);
};

// @cond Suppress Doxygen
template <class F>
  requires std::is_function_v<F>
function_ref(F*) -> function_ref<F>;
// @endcond

}  // namespace slp
