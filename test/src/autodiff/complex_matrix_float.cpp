// Copyright (c) Sleipnir contributors

#include <sleipnir/autodiff/complex.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/matrix_fwd.hpp>

template class slp::Matrix<slp::Complex<float>>;
template class slp::Matrix<slp::Complex<float>, slp::Dynamic, 1>;
template class slp::Matrix<slp::Complex<float>, 1, slp::Dynamic>;
template class slp::Matrix<slp::Complex<float>, 1, 1>;

template slp::ComplexMatrix<float> slp::solve(
    const slp::ComplexMatrix<float>& A, const slp::ComplexMatrix<float>& B);
template slp::ComplexVector<float> slp::solve(
    const slp::ComplexMatrix<float>& A, const slp::ComplexVector<float>& B);
