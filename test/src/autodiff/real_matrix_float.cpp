// Copyright (c) Sleipnir contributors

#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/matrix_fwd.hpp>
#include <sleipnir/autodiff/real.hpp>

template class slp::Matrix<slp::Real<float>>;
template class slp::Matrix<slp::Real<float>, slp::Dynamic, 1>;
template class slp::Matrix<slp::Real<float>, 1, slp::Dynamic>;
template class slp::Matrix<slp::Real<float>, 1, 1>;

template slp::RealMatrix<float> slp::solve(const slp::RealMatrix<float>& A,
                                           const slp::RealMatrix<float>& B);
template slp::RealVector<float> slp::solve(const slp::RealMatrix<float>& A,
                                           const slp::RealVector<float>& B);
