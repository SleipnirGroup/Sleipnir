// Copyright (c) Sleipnir contributors

#pragma once

#include <nanobind/nanobind.h>

#include <stdint.h>

namespace nb = nanobind;

namespace slp {

/// A Python real number.
///
/// Unlike double, whose caster converts anything with __float__(), this
/// rejects complex numbers, complex NumPy scalars, and complex NumPy arrays,
/// whose __float__() drops the imaginary part.
struct RealScalar {
  /// The value.
  double value;
};

/// Returns operands that aren't scalar wrappers unchanged.
///
/// @param x The operand.
/// @return The operand.
template <typename T>
const T& unwrap_scalar(const T& x) {
  return x;
}

/// Returns the value of a RealScalar.
///
/// @param x The RealScalar.
/// @return Its value.
inline const double& unwrap_scalar(const RealScalar& x) {
  return x.value;
}

namespace detail {

/// Returns whether the object has a complex NumPy dtype.
///
/// @param src The Python object.
/// @return True if src has a complex NumPy dtype.
inline bool has_complex_dtype(nb::handle src) noexcept {
  PyObject* dtype = PyObject_GetAttrString(src.ptr(), "dtype");
  if (dtype == nullptr) {
    PyErr_Clear();
    return false;
  }
  PyObject* kind = PyObject_GetAttrString(dtype, "kind");
  Py_DECREF(dtype);
  if (kind == nullptr) {
    PyErr_Clear();
    return false;
  }
  bool is_complex =
      PyUnicode_Check(kind) && PyUnicode_CompareWithASCIIString(kind, "c") == 0;
  Py_DECREF(kind);
  return is_complex;
}

}  // namespace detail

}  // namespace slp

namespace nanobind::detail {

/// Type caster for RealScalar.
template <>
struct type_caster<slp::RealScalar> {
  NB_TYPE_CASTER(slp::RealScalar, const_name("float"))

  /// Converts a Python real number to a RealScalar.
  ///
  /// @param src The Python object.
  /// @param flags Cast flags.
  /// @param cleanup Cleanup list.
  /// @return True if src converts to double and isn't complex.
  bool from_python(handle src, uint32_t flags, cleanup_list* cleanup) noexcept {
    // Without the convert flag, double's caster only accepts Python floats, so
    // only converting casts check for complex numbers. The check comes before
    // the cast because __float__() warns when it drops an imaginary part.
    if ((flags & static_cast<uint8_t>(cast_flags::convert)) &&
        !PyFloat_Check(src.ptr()) && !PyLong_Check(src.ptr()) &&
        (PyComplex_Check(src.ptr()) || slp::detail::has_complex_dtype(src))) {
      return false;
    }

    make_caster<double> caster;
    if (!caster.from_python(src, flags, cleanup)) {
      return false;
    }
    value.value = caster.value;
    return true;
  }

  /// Converts a RealScalar to a Python float.
  ///
  /// @param value The RealScalar.
  /// @return The Python float.
  static handle from_cpp(slp::RealScalar value, rv_policy,
                         cleanup_list*) noexcept {
    return PyFloat_FromDouble(value.value);
  }
};

}  // namespace nanobind::detail
