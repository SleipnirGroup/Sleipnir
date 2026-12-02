// Copyright (c) Sleipnir contributors

#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <format>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <catch2/catch_tostring.hpp>
#include <catch2/matchers/catch_matchers_templated.hpp>

/// Any scalar (i.e., not an Eigen type).
template <typename T>
concept NotEigen = !std::is_base_of_v<Eigen::EigenBase<T>, T>;

/// Converts a scalar to a string with std::format if it's formattable, or with
/// Catch2 otherwise (e.g., std::complex).
template <typename T>
std::string scalar_to_string(const T& value) {
  if constexpr (std::formattable<T, char>) {
    return std::format("{}", value);
  } else {
    return Catch::StringMaker<T>::convert(value);
  }
}

/// Scalar absolute tolerance matcher.
///
/// Matches if |target − matchee| ≤ margin, where |·| is the magnitude for
/// complex scalars.
template <NotEigen T>
struct ScalarWithinAbsMatcher : Catch::Matchers::MatcherGenericBase {
  ScalarWithinAbsMatcher(T target, typename Eigen::NumTraits<T>::Real margin)
      : target{std::move(target)}, margin{std::move(margin)} {}

  bool match(const T& matchee) const {
    using std::abs;
    return abs(target - matchee) <= margin;
  }

  std::string describe() const override {
    return std::format("is within {} of {}", margin, scalar_to_string(target));
  }

 private:
  T target;
  typename Eigen::NumTraits<T>::Real margin;
};

/// Creates a scalar absolute tolerance matcher.
template <NotEigen T>
ScalarWithinAbsMatcher<T> WithinAbs(T target,
                                    typename Eigen::NumTraits<T>::Real margin) {
  return {std::move(target), std::move(margin)};
}

/// Returns the relative error |a − b|/max(|a|, |b|) in units of machine
/// epsilon, or zero if a and b are equal.
template <typename T>
typename Eigen::NumTraits<T>::Real relative_error_in_eps(const T& a,
                                                         const T& b) {
  using R = typename Eigen::NumTraits<T>::Real;
  using std::abs;
  using std::max;

  if (a == b) {
    return R(0);
  }
  return abs(a - b) / max(abs(a), abs(b)) / std::numeric_limits<R>::epsilon();
}

/// Scalar relative tolerance matcher.
///
/// Matches if |target − matchee| ≤ epsilon · max(|target|, |matchee|), but for
/// any scalar type, where |·| is the magnitude for complex scalars.
template <NotEigen T>
struct ScalarWithinRelMatcher : Catch::Matchers::MatcherGenericBase {
  using R = typename Eigen::NumTraits<T>::Real;

  ScalarWithinRelMatcher(T target, R epsilon)
      : target{std::move(target)}, epsilon{std::move(epsilon)} {}

  bool match(const T& matchee) const {
    using std::isnan;

    error = relative_error_in_eps(target, matchee);
    return !isnan(error) &&
           error <= epsilon / std::numeric_limits<R>::epsilon();
  }

  std::string describe() const override {
    return std::format("is within {}ε relative of {} (error is {}ε)",
                       epsilon / std::numeric_limits<R>::epsilon(),
                       scalar_to_string(target), error);
  }

 private:
  T target;
  R epsilon;
  mutable R error{0};
};

/// Creates a scalar relative tolerance matcher.
template <NotEigen T>
ScalarWithinRelMatcher<T> WithinRel(
    T target, typename Eigen::NumTraits<T>::Real epsilon) {
  return {std::move(target), std::move(epsilon)};
}

/// Scalar equality matcher.
template <typename T>
struct ScalarEqualsMatcher : Catch::Matchers::MatcherGenericBase {
  explicit ScalarEqualsMatcher(T target) : target{std::move(target)} {}

  bool match(const T& matchee) const { return matchee == target; }

  std::string describe() const override { return std::format("== {}", target); }

 private:
  T target;
};

/// Creates a scalar equality matcher.
///
/// Rejects types convertible to std::string (e.g., const char*) so Catch2's
/// std::string equality matcher is chosen instead.
template <typename T>
  requires(!std::convertible_to<const T&, std::string>)
ScalarEqualsMatcher<T> Equals(T target) {
  return ScalarEqualsMatcher<T>{std::move(target)};
}

/// Any Eigen::Matrix (i.e., not an expression template).
template <typename T>
concept DenseMatrix = std::same_as<
    T, Eigen::Matrix<typename T::Scalar, T::RowsAtCompileTime,
                     T::ColsAtCompileTime, T::Options, T::MaxRowsAtCompileTime,
                     T::MaxColsAtCompileTime>>;

/// Any Eigen::SparseMatrix (i.e., not an expression template).
template <typename T>
concept SparseMatrix =
    std::same_as<T, Eigen::SparseMatrix<typename T::Scalar, T::Options,
                                        typename T::StorageIndex>>;

/// Matrix absolute tolerance matcher.
template <typename Matrix>
  requires DenseMatrix<Matrix> || SparseMatrix<Matrix>
struct MatrixWithinAbsMatcher : Catch::Matchers::MatcherGenericBase {
  using R = typename Eigen::NumTraits<typename Matrix::Scalar>::Real;

  MatrixWithinAbsMatcher(Matrix target, R margin)
      : target{std::move(target)}, margin{margin} {}

  bool match(const Matrix& matchee) const {
    using std::abs;
    using std::isnan;

    if (target.rows() != matchee.rows() || target.cols() != matchee.cols()) {
      return false;
    }

    Matrix error = target - matchee;

    if constexpr (DenseMatrix<Matrix>) {
      for (int row = 0; row < error.rows(); ++row) {
        for (int col = 0; col < error.cols(); ++col) {
          R elem_error = abs(error(row, col));
          if (isnan(elem_error) || elem_error > margin) {
            return false;
          }
        }
      }
    } else {
      for (int col = 0; col < error.outerSize(); ++col) {
        for (typename Matrix::InnerIterator it{error, col}; it; ++it) {
          R elem_error = abs(it.value());
          if (isnan(elem_error) || elem_error > margin) {
            return false;
          }
        }
      }
    }

    return true;
  }

  /// Prevents implicit sparse-to-dense conversion of matchee.
  template <typename Derived>
    requires DenseMatrix<Matrix>
  bool match(const Eigen::SparseMatrixBase<Derived>& matchee) const = delete;

  /// Prevents implicit dense-to-sparse conversion of matchee.
  template <typename Derived>
    requires SparseMatrix<Matrix>
  bool match(const Eigen::DenseBase<Derived>& matchee) const = delete;

  std::string describe() const override {
    return std::format("\nis within {} elementwise of\n{}", margin,
                       Catch::StringMaker<Matrix>::convert(target));
  }

 private:
  Matrix target;
  R margin;
};

/// Creates a dense matrix absolute tolerance matcher.
///
/// Uses a dynamic-size target so matchees with mismatched sizes fail the match
/// instead of Eigen producing a resize assertion.
template <typename Derived>
MatrixWithinAbsMatcher<Eigen::MatrixX<typename Derived::Scalar>> WithinAbs(
    const Eigen::DenseBase<Derived>& target,
    typename Eigen::NumTraits<typename Derived::Scalar>::Real margin) {
  return {target, margin};
}

/// Creates a sparse matrix absolute tolerance matcher.
template <typename Derived>
MatrixWithinAbsMatcher<Eigen::SparseMatrix<typename Derived::Scalar>> WithinAbs(
    const Eigen::SparseMatrixBase<Derived>& target,
    typename Eigen::NumTraits<typename Derived::Scalar>::Real margin) {
  return {target, margin};
}

/// Dense matrix relative tolerance matcher.
///
/// Matches if each element is within the scalar relative tolerance of the
/// corresponding target element. Zero target elements must match exactly, so
/// use WithinAbs() for matrices with zeros that have rounding error.
template <typename Matrix>
  requires DenseMatrix<Matrix>
struct MatrixWithinRelMatcher : Catch::Matchers::MatcherGenericBase {
  using R = typename Eigen::NumTraits<typename Matrix::Scalar>::Real;

  MatrixWithinRelMatcher(Matrix target, R epsilon)
      : target{std::move(target)}, epsilon{epsilon} {}

  bool match(const Matrix& matchee) const {
    using std::isnan;
    using std::max;

    if (target.rows() != matchee.rows() || target.cols() != matchee.cols()) {
      return false;
    }

    error = R(0);
    for (int row = 0; row < target.rows(); ++row) {
      for (int col = 0; col < target.cols(); ++col) {
        R elem_error =
            relative_error_in_eps(target(row, col), matchee(row, col));
        if (isnan(elem_error)) {
          error = elem_error;
          return false;
        }
        error = max(error, elem_error);
      }
    }

    return error <= epsilon / std::numeric_limits<R>::epsilon();
  }

  /// Prevents implicit sparse-to-dense conversion of matchee.
  template <typename Derived>
  bool match(const Eigen::SparseMatrixBase<Derived>& matchee) const = delete;

  std::string describe() const override {
    return std::format(
        "\nis within {}ε relative elementwise of\n{}\n(max error is {}ε)",
        epsilon / std::numeric_limits<R>::epsilon(),
        Catch::StringMaker<Matrix>::convert(target), error);
  }

 private:
  Matrix target;
  R epsilon;
  mutable R error{0};
};

/// Creates a dense matrix relative tolerance matcher.
///
/// Uses a dynamic-size target so matchees with mismatched sizes fail the match
/// instead of Eigen producing a resize assertion.
template <typename Derived>
MatrixWithinRelMatcher<Eigen::MatrixX<typename Derived::Scalar>> WithinRel(
    const Eigen::DenseBase<Derived>& target,
    typename Eigen::NumTraits<typename Derived::Scalar>::Real epsilon) {
  return {target, epsilon};
}
