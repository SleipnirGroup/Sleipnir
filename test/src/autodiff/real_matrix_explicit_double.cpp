// Copyright (c) Sleipnir contributors

#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>

#include "explicit_double.hpp"

template class slp::Matrix<slp::Real<ExplicitDouble>>;

template slp::RealMatrix<ExplicitDouble> slp::solve(
    const slp::RealMatrix<ExplicitDouble>& A,
    const slp::RealMatrix<ExplicitDouble>& B);
