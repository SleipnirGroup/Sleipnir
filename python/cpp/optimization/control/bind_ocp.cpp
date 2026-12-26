// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/chrono.h>
#include <nanobind/stl/function.h>

#include <chrono>
#include <format>
#include <functional>

#include <Eigen/Core>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/control/dynamics_type.hpp>
#include <sleipnir/optimization/control/ocp.hpp>
#include <sleipnir/optimization/control/timestep_method.hpp>
#include <sleipnir/optimization/control/transcription_method.hpp>
#include <sleipnir/optimization/problem.hpp>

#include "docstrings.hpp"
#include "real_vector_caster.hpp"
#include "small_vector_caster.hpp"

namespace nb = nanobind;

namespace nanobind::detail {

// nanobind's duration caster accepts a float in seconds as well as a
// timedelta, but its type annotation only advertises timedelta because float is
// an implicit conversion. Advertise float in the stub's input type so mypy
// accepts passing a float to the dt parameter of OCP's constructor,
// set_min_timestep(), and set_max_timestep().
template <>
class type_caster<std::chrono::duration<double>>
    : public duration_caster<std::chrono::duration<double>> {
 public:
  static constexpr auto Name =
      io_name("datetime.timedelta | float", "datetime.timedelta");
};

}  // namespace nanobind::detail

namespace slp {

void bind_ocp(nb::class_<OCP<double>, Problem<double>>& cls) {
  using namespace nb::literals;

  cls.def(
      nb::init<int, int, std::chrono::duration<double>, int,
               const std::function<RealVector<double>(
                   const RealVector<double>& x, const RealVector<double>& u)>&,
               DynamicsType, TimestepMethod, TranscriptionMethod>(),
      "num_states"_a, "num_inputs"_a, "dt"_a, "num_steps"_a, "dynamics"_a,
      "dynamics_type"_a = DynamicsType::EXPLICIT_ODE,
      "timestep_method"_a = TimestepMethod::FIXED,
      "transcription_method"_a = TranscriptionMethod::DIRECT_TRANSCRIPTION,
      DOC(slp, OCP, OCP));

  cls.def("constrain_initial_state",
          &OCP<double>::constrain_initial_state<double>, "initial_state"_a,
          DOC(slp, OCP, constrain_initial_state));
  cls.def("constrain_initial_state", &OCP<double>::constrain_initial_state<int>,
          "initial_state"_a, DOC(slp, OCP, constrain_initial_state));
  cls.def("constrain_initial_state",
          &OCP<double>::constrain_initial_state<Real<double>>,
          "initial_state"_a, DOC(slp, OCP, constrain_initial_state));
  cls.def(
      "constrain_initial_state",
      [](OCP<double>& self, nb::DRef<Eigen::MatrixXd> initial_state) {
        if (initial_state.cols() != 1) {
          throw nb::value_error(
              std::format("Expected a column vector, got a {}x{} matrix.",
                          initial_state.rows(), initial_state.cols())
                  .c_str());
        }
        self.constrain_initial_state(initial_state.col(0));
      },
      "initial_state"_a, DOC(slp, OCP, constrain_initial_state));
  cls.def("constrain_initial_state",
          &OCP<double>::constrain_initial_state<RealVector<double>>,
          "initial_state"_a, DOC(slp, OCP, constrain_initial_state));

  cls.def("constrain_final_state", &OCP<double>::constrain_final_state<double>,
          "final_state"_a, DOC(slp, OCP, constrain_final_state));
  cls.def("constrain_final_state", &OCP<double>::constrain_final_state<int>,
          "final_state"_a, DOC(slp, OCP, constrain_final_state));
  cls.def("constrain_final_state",
          &OCP<double>::constrain_final_state<Real<double>>, "final_state"_a,
          DOC(slp, OCP, constrain_final_state));
  cls.def(
      "constrain_final_state",
      [](OCP<double>& self, nb::DRef<Eigen::MatrixXd> final_state) {
        if (final_state.cols() != 1) {
          throw nb::value_error(
              std::format("Expected a column vector, got a {}x{} matrix.",
                          final_state.rows(), final_state.cols())
                  .c_str());
        }
        self.constrain_final_state(final_state.col(0));
      },
      "final_state"_a, DOC(slp, OCP, constrain_final_state));
  cls.def("constrain_final_state",
          &OCP<double>::constrain_final_state<RealVector<double>>,
          "final_state"_a, DOC(slp, OCP, constrain_final_state));

  cls.def(
      "for_each_step",
      [](OCP<double>& self,
         const std::function<void(const RealVector<double>& x,
                                  const RealVector<double>& u)>& callback) {
        self.for_each_step(callback);
      },
      "callback"_a, DOC(slp, OCP, for_each_step));

  cls.def("set_lower_input_bound", &OCP<double>::set_lower_input_bound<double>,
          "lower_bound"_a, DOC(slp, OCP, set_lower_input_bound));
  cls.def("set_lower_input_bound", &OCP<double>::set_lower_input_bound<int>,
          "lower_bound"_a, DOC(slp, OCP, set_lower_input_bound));
  cls.def("set_lower_input_bound",
          &OCP<double>::set_lower_input_bound<Real<double>>, "lower_bound"_a,
          DOC(slp, OCP, set_lower_input_bound));
  cls.def(
      "set_lower_input_bound",
      [](OCP<double>& self, nb::DRef<Eigen::MatrixXd> lower_bound) {
        if (lower_bound.cols() != 1) {
          throw nb::value_error(
              std::format("Expected a column vector, got a {}x{} matrix.",
                          lower_bound.rows(), lower_bound.cols())
                  .c_str());
        }
        self.set_lower_input_bound(lower_bound.col(0));
      },
      "lower_bound"_a, DOC(slp, OCP, set_lower_input_bound));
  cls.def("set_lower_input_bound",
          &OCP<double>::set_lower_input_bound<RealVector<double>>,
          "lower_bound"_a, DOC(slp, OCP, set_lower_input_bound));

  cls.def("set_upper_input_bound", &OCP<double>::set_upper_input_bound<double>,
          "upper_bound"_a, DOC(slp, OCP, set_upper_input_bound));
  cls.def("set_upper_input_bound", &OCP<double>::set_upper_input_bound<int>,
          "upper_bound"_a, DOC(slp, OCP, set_upper_input_bound));
  cls.def("set_upper_input_bound",
          &OCP<double>::set_upper_input_bound<Real<double>>, "upper_bound"_a,
          DOC(slp, OCP, set_upper_input_bound));
  cls.def(
      "set_upper_input_bound",
      [](OCP<double>& self, nb::DRef<Eigen::MatrixXd> upper_bound) {
        if (upper_bound.cols() != 1) {
          throw nb::value_error(
              std::format("Expected a column vector, got a {}x{} matrix.",
                          upper_bound.rows(), upper_bound.cols())
                  .c_str());
        }
        self.set_upper_input_bound(upper_bound.col(0));
      },
      "upper_bound"_a, DOC(slp, OCP, set_upper_input_bound));
  cls.def("set_upper_input_bound",
          &OCP<double>::set_upper_input_bound<RealVector<double>>,
          "upper_bound"_a, DOC(slp, OCP, set_upper_input_bound));

  cls.def("set_min_timestep", &OCP<double>::set_min_timestep, "min_timestep"_a,
          DOC(slp, OCP, set_min_timestep));
  cls.def("set_max_timestep", &OCP<double>::set_max_timestep, "max_timestep"_a,
          DOC(slp, OCP, set_max_timestep));

  cls.def("X", &OCP<double>::X, DOC(slp, OCP, X));
  cls.def("U", &OCP<double>::U, DOC(slp, OCP, U));
  cls.def("dt", &OCP<double>::dt, DOC(slp, OCP, dt));
  cls.def("initial_state", &OCP<double>::initial_state,
          DOC(slp, OCP, initial_state));
  cls.def("final_state", &OCP<double>::final_state, DOC(slp, OCP, final_state));
}

}  // namespace slp
