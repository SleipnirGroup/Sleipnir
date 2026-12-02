// Copyright (c) Sleipnir contributors

#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/matrix_fwd.hpp>
#include <sleipnir/autodiff/real.hpp>

#include "explicit_double.hpp"

template class slp::Matrix<slp::Real<ExplicitDouble>>;
template class slp::Matrix<slp::Real<ExplicitDouble>, slp::Dynamic, 1>;
template class slp::Matrix<slp::Real<ExplicitDouble>, 1, slp::Dynamic>;
template class slp::Matrix<slp::Real<ExplicitDouble>, 1, 1>;

template slp::RealMatrix<ExplicitDouble> slp::solve(
    const slp::RealMatrix<ExplicitDouble>& A,
    const slp::RealMatrix<ExplicitDouble>& B);
template slp::RealVector<ExplicitDouble> slp::solve(
    const slp::RealMatrix<ExplicitDouble>& A,
    const slp::RealVector<ExplicitDouble>& B);
