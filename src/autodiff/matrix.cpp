// Copyright (c) Sleipnir contributors

#include "sleipnir/autodiff/matrix.hpp"

#include "sleipnir/autodiff/complex.hpp"
#include "sleipnir/autodiff/matrix_fwd.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/util/symbol_exports.hpp"

template class EXPORT_TEMPLATE_DEFINE(SLEIPNIR_DLLEXPORT)
slp::Matrix<slp::Real<double>>;
template class EXPORT_TEMPLATE_DEFINE(SLEIPNIR_DLLEXPORT)
slp::Matrix<slp::Real<double>, slp::Dynamic, 1>;
template class EXPORT_TEMPLATE_DEFINE(SLEIPNIR_DLLEXPORT)
slp::Matrix<slp::Real<double>, 1, slp::Dynamic>;
template class EXPORT_TEMPLATE_DEFINE(SLEIPNIR_DLLEXPORT)
slp::Matrix<slp::Real<double>, 1, 1>;

template slp::RealMatrix<double> slp::solve(const slp::RealMatrix<double>& A,
                                            const slp::RealMatrix<double>& B);
template slp::RealVector<double> slp::solve(const slp::RealMatrix<double>& A,
                                            const slp::RealVector<double>& B);

template class EXPORT_TEMPLATE_DEFINE(SLEIPNIR_DLLEXPORT)
slp::Matrix<slp::Complex<double>>;
template class EXPORT_TEMPLATE_DEFINE(SLEIPNIR_DLLEXPORT)
slp::Matrix<slp::Complex<double>, slp::Dynamic, 1>;
template class EXPORT_TEMPLATE_DEFINE(SLEIPNIR_DLLEXPORT)
slp::Matrix<slp::Complex<double>, 1, slp::Dynamic>;
template class EXPORT_TEMPLATE_DEFINE(SLEIPNIR_DLLEXPORT)
slp::Matrix<slp::Complex<double>, 1, 1>;

template slp::ComplexMatrix<double> slp::solve(
    const slp::ComplexMatrix<double>& A, const slp::ComplexMatrix<double>& B);
template slp::ComplexVector<double> slp::solve(
    const slp::ComplexMatrix<double>& A, const slp::ComplexVector<double>& B);
