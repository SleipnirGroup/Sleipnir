// Copyright (c) Sleipnir contributors

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/stl/string_view.h>

#include <array>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

namespace nb = nanobind;

namespace slp {

namespace detail {

/// Binary ufuncs and the forward and reflected operators that compute them.
inline constexpr std::array<
    std::tuple<std::string_view, const char*, const char*>, 11>
    binary_operator_ufuncs{{{"add", "__add__", "__radd__"},
                            {"subtract", "__sub__", "__rsub__"},
                            {"multiply", "__mul__", "__rmul__"},
                            {"divide", "__truediv__", "__rtruediv__"},
                            {"matmul", "__matmul__", "__rmatmul__"},
                            {"power", "__pow__", "__rpow__"},
                            {"equal", "__eq__", "__eq__"},
                            {"less", "__lt__", "__gt__"},
                            {"less_equal", "__le__", "__ge__"},
                            {"greater", "__gt__", "__lt__"},
                            {"greater_equal", "__ge__", "__le__"}}};

/// Unary ufuncs and the operators that compute them.
inline constexpr std::array<std::pair<std::string_view, const char*>, 2>
    unary_operator_ufuncs{{{"positive", "__pos__"}, {"negative", "__neg__"}}};

/// Returns the name of the autodiff function that computes a NumPy ufunc.
///
/// @param ufunc The ufunc's name.
/// @return The autodiff function's name.
inline std::string autodiff_function_name(std::string_view ufunc) {
  if (ufunc == "absolute") {
    return "abs";
  } else if (ufunc == "conjugate") {
    return "conj";
  } else if (ufunc == "maximum") {
    return "max";
  } else if (ufunc == "minimum") {
    return "min";
  } else if (ufunc.starts_with("arc")) {
    return "a" + std::string{ufunc.substr(3)};
  } else {
    return std::string{ufunc};
  }
}

/// Calls the operand's method, or returns NotImplemented if it has none.
///
/// @param self The operand.
/// @param name The method's name.
/// @param args The method's arguments.
/// @return The method's result, or NotImplemented.
template <typename... Args>
nb::object call_method_or_not_implemented(nb::handle self, const char* name,
                                          Args&&... args) {
  nb::object method = nb::getattr(self, name, nb::none());
  if (method.is_none()) {
    return nb::not_implemented();
  }
  return method(std::forward<Args>(args)...);
}

}  // namespace detail

/// Binds __array_ufunc__, which NumPy calls for ufuncs with a Sleipnir
/// operand.
///
/// A ufunc returns the same result as the Python operator or autodiff function
/// that computes it (e.g., np.add(x, y) returns x + y, and np.arcsin(x)
/// returns asin(x)). NumPy raises TypeError for ufuncs without such an
/// operator or function, ufunc methods other than __call__, keyword arguments
/// like out, and operands the operator or function doesn't accept.
///
/// @tparam T The Sleipnir type.
/// @tparam Options nanobind class options.
/// @param cls The class.
/// @param functions The module containing the functions that compute ufuncs.
template <typename T, typename... Options>
void def_array_ufunc(nb::class_<T, Options...>& cls, nb::handle functions) {
  using namespace nb::literals;

  cls.def(
      "__array_ufunc__",
      [functions](nb::handle_t<T> self, nb::handle ufunc,
                  std::string_view method, nb::args inputs,
                  nb::kwargs kwargs) -> nb::object {
        // Returning NotImplemented makes NumPy raise TypeError
        if (method != "__call__" || kwargs.size() != 0) {
          return nb::not_implemented();
        }

        // Views the name string, which outlives this call's uses of it
        nb::str name_str = nb::borrow<nb::str>(ufunc.attr("__name__"));
        std::string_view name = name_str.c_str();

        // Operator ufuncs call the Sleipnir operand's forward or reflected
        // operator, whose overloads decide which operands are valid
        if (inputs.size() == 2) {
          for (const auto& [ufunc_name, forward, reflected] :
               detail::binary_operator_ufuncs) {
            if (name == ufunc_name) {
              if (inputs[0].is(self)) {
                return detail::call_method_or_not_implemented(self, forward,
                                                              inputs[1]);
              } else {
                return detail::call_method_or_not_implemented(self, reflected,
                                                              inputs[0]);
              }
            }
          }
        } else if (inputs.size() == 1) {
          for (const auto& [ufunc_name, op] : detail::unary_operator_ufuncs) {
            if (name == ufunc_name) {
              return detail::call_method_or_not_implemented(self, op);
            }
          }
        }

        // Other ufuncs call the autodiff function with the same name, spelled
        // the C++ way, whose overloads decide which operands are valid
        nb::object function =
            nb::getattr(functions, detail::autodiff_function_name(name).c_str(),
                        nb::none());
        if (function.is_none()) {
          return nb::not_implemented();
        }
        return function(*inputs);
      },
      // nanobind can't annotate nb::args or nb::kwargs, so the stub needs an
      // explicit signature
      nb::sig("def __array_ufunc__(self, ufunc: object, method: str, "
              "*inputs: object, **kwargs: object) -> object"),
      "ufunc"_a, "method"_a, "inputs"_a, "kwargs"_a);
}

}  // namespace slp
