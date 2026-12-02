// Copyright (c) Sleipnir contributors

#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>

template class slp::Matrix<slp::Real<float>>;

template slp::RealMatrix<float> slp::solve(const slp::RealMatrix<float>& A,
                                           const slp::RealMatrix<float>& B);
