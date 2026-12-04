// Copyright (c) Sleipnir contributors

#pragma once

#include <nanobind/nanobind.h>

#include <stdint.h>

#include <complex>

#include "real_scalar.hpp"

namespace nb = nanobind;

namespace slp {

/// A Python complex number, including subclasses like numpy.complex128.
///
/// The caster accepts complex instances during nanobind's first overload pass,
/// which doesn't apply implicit conversions, so a numpy.complex128 selects a
/// ComplexScalar overload before a float overload can convert it with
/// __float__(). The second pass also accepts complex NumPy scalars that don't
/// subclass complex (e.g., numpy.complex64) and complex 0D arrays.
struct ComplexScalar {
  /// The value.
  std::complex<double> value;
};

/// Returns the value of a ComplexScalar.
///
/// @param x The ComplexScalar.
/// @return Its value.
inline const std::complex<double>& unwrap_scalar(const ComplexScalar& x) {
  return x.value;
}

namespace detail {

/// Returns whether the object is a complex NumPy scalar or complex 0D array.
///
/// @param src The Python object.
/// @return True if src is a complex NumPy scalar or complex 0D array.
inline bool is_complex_numpy_scalar(nb::handle src) noexcept {
  if (!has_complex_dtype(src)) {
    return false;
  }
  PyObject* ndim = PyObject_GetAttrString(src.ptr(), "ndim");
  if (ndim == nullptr) {
    PyErr_Clear();
    return false;
  }
  bool is_0d = PyLong_Check(ndim) && PyLong_AsLong(ndim) == 0;
  Py_DECREF(ndim);
  return is_0d;
}

}  // namespace detail

}  // namespace slp

namespace nanobind::detail {

/// Type caster for ComplexScalar.
template <>
struct type_caster<slp::ComplexScalar> {
  NB_TYPE_CASTER(slp::ComplexScalar, const_name("complex"))

  /// Converts a Python complex number to a ComplexScalar.
  ///
  /// @param src The Python object.
  /// @param flags Cast flags.
  /// @return True if src is a complex number, or during the second overload
  ///     pass, a complex NumPy scalar or complex 0D array.
  bool from_python(handle src, uint32_t flags, cleanup_list*) noexcept {
    if (PyComplex_Check(src.ptr())) {
      value.value = {PyComplex_RealAsDouble(src.ptr()),
                     PyComplex_ImagAsDouble(src.ptr())};
      return true;
    }

    if (!(flags & cast_flags::convert) ||
        !slp::detail::is_complex_numpy_scalar(src)) {
      return false;
    }

    // The limited API lacks PyComplex_AsCComplex(), so this converts to a
    // Python complex first
    PyObject* z = PyObject_CallMethod(src.ptr(), "__complex__", nullptr);
    if (z == nullptr || !PyComplex_Check(z)) {
      Py_XDECREF(z);
      PyErr_Clear();
      return false;
    }
    value.value = {PyComplex_RealAsDouble(z), PyComplex_ImagAsDouble(z)};
    Py_DECREF(z);
    return true;
  }

  /// Converts a ComplexScalar to a Python complex number.
  ///
  /// @param value The ComplexScalar.
  /// @return The Python complex number.
  static handle from_cpp(const slp::ComplexScalar& value, rv_policy,
                         cleanup_list*) noexcept {
    return PyComplex_FromDoubles(value.value.real(), value.value.imag());
  }
};

}  // namespace nanobind::detail
