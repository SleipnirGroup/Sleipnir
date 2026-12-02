// Copyright (c) Sleipnir contributors

#include "sleipnir/autodiff/matrix.hpp"

#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/util/symbol_exports.hpp"

template class EXPORT_TEMPLATE_DEFINE(SLEIPNIR_DLLEXPORT)
slp::Matrix<slp::Real<double>>;

template slp::RealMatrix<double> slp::solve(const slp::RealMatrix<double>& A,
                                            const slp::RealMatrix<double>& B);
