// Copyright (c) Sleipnir contributors

#pragma once

#include <concepts>
#include <type_traits>
#include <utility>

namespace slp::detail {

/// An implementation of std::polymorphic, an owning wrapper for an object of a
/// type derived from T with value semantics.
///
/// Copying a polymorphic copies the owned object as its derived type.
///
/// @tparam T The base type.
template <typename T>
class polymorphic {
 public:
  /// Constructs a polymorphic that owns a copy of `u`, or `u` moved, as its
  /// derived type.
  ///
  /// @tparam U The derived type.
  /// @param u The object.
  template <typename U>
    requires(!std::same_as<std::remove_cvref_t<U>, polymorphic> &&
             std::derived_from<std::remove_cvref_t<U>, T> &&
             std::copy_constructible<std::remove_cvref_t<U>>)
  explicit polymorphic(U&& u)
      : m_ptr{new std::remove_cvref_t<U>(std::forward<U>(u))},
        m_ops{&OPS<std::remove_cvref_t<U>>} {}

  /// Constructs a polymorphic that owns a copy of `other`'s object.
  ///
  /// @param other The other polymorphic.
  polymorphic(const polymorphic& other)
      : m_ptr{other.m_ptr ? other.m_ops->copy(*other.m_ptr) : nullptr},
        m_ops{other.m_ops} {}

  /// Constructs a polymorphic that takes `other`'s object, leaving `other`
  /// valueless.
  ///
  /// @param other The other polymorphic.
  polymorphic(polymorphic&& other) noexcept
      : m_ptr{std::exchange(other.m_ptr, nullptr)}, m_ops{other.m_ops} {}

  /// Replaces the owned object with a copy of `other`'s object.
  ///
  /// @param other The other polymorphic.
  /// @return `*this`
  polymorphic& operator=(const polymorphic& other) {
    if (this != &other) {
      *this = polymorphic{other};
    }
    return *this;
  }

  /// Replaces the owned object with `other`'s object, leaving `other`
  /// valueless.
  ///
  /// @param other The other polymorphic.
  /// @return `*this`
  polymorphic& operator=(polymorphic&& other) noexcept {
    if (this != &other) {
      reset();
      m_ptr = std::exchange(other.m_ptr, nullptr);
      m_ops = other.m_ops;
    }
    return *this;
  }

  /// Destroys the owned object.
  ~polymorphic() { reset(); }

  /// Returns the owned object.
  ///
  /// @return The owned object.
  /// @pre `*this` isn't valueless.
  T& operator*() noexcept { return *m_ptr; }

  /// Returns the owned object.
  ///
  /// @return The owned object.
  /// @pre `*this` isn't valueless.
  const T& operator*() const noexcept { return *m_ptr; }

  /// Returns a pointer to the owned object.
  ///
  /// @return A pointer to the owned object.
  /// @pre `*this` isn't valueless.
  T* operator->() noexcept { return m_ptr; }

  /// Returns a pointer to the owned object.
  ///
  /// @return A pointer to the owned object.
  /// @pre `*this` isn't valueless.
  const T* operator->() const noexcept { return m_ptr; }

  /// Returns whether `*this` was moved from.
  ///
  /// @return Whether `*this` was moved from.
  bool valueless_after_move() const noexcept { return m_ptr == nullptr; }

 private:
  // Copies and destroys an owned object as its derived type
  struct Ops {
    T* (*copy)(const T& object);
    void (*destroy)(T* object);
  };

  template <typename U>
  static constexpr Ops OPS{[](const T& object) -> T* {
                             return new U(static_cast<const U&>(object));
                           },
                           [](T* object) { delete static_cast<U*>(object); }};

  T* m_ptr;
  const Ops* m_ops;

  void reset() noexcept {
    if (m_ptr != nullptr) {
      m_ops->destroy(m_ptr);
      m_ptr = nullptr;
    }
  }
};

}  // namespace slp::detail
