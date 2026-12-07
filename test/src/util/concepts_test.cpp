// Copyright (c) Sleipnir contributors

#include <Eigen/Core>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/submatrix.hpp>
#include <sleipnir/util/concepts.hpp>

using EigMatrix = Eigen::MatrixXd;
using EigBlock = Eigen::Block<Eigen::MatrixXd>;
using EigComplexMatrix = Eigen::MatrixXcd;

using SlpReal = slp::Real<double>;
using SlpRealMatrix = slp::RealMatrix<double>;
using SlpRealSubmatrix = slp::Submatrix<slp::RealMatrix<double>>;
using SlpComplexMatrix = slp::ComplexMatrix<double>;

// SleipnirType
static_assert(!slp::SleipnirType<EigBlock>);
static_assert(!slp::SleipnirType<EigMatrix>);
static_assert(!slp::SleipnirType<double>);
static_assert(!slp::SleipnirType<int>);
static_assert(slp::SleipnirType<SlpRealSubmatrix>);
static_assert(slp::SleipnirType<SlpRealMatrix>);
static_assert(slp::SleipnirType<SlpReal>);

// MatrixLike
static_assert(slp::MatrixLike<EigBlock>);
static_assert(slp::MatrixLike<EigMatrix>);
static_assert(!slp::MatrixLike<double>);
static_assert(!slp::MatrixLike<int>);
static_assert(slp::MatrixLike<SlpRealSubmatrix>);
static_assert(slp::MatrixLike<SlpRealMatrix>);
static_assert(!slp::MatrixLike<SlpReal>);
static_assert(slp::MatrixLike<EigComplexMatrix>);
static_assert(slp::MatrixLike<SlpComplexMatrix>);

// RealMatrixLike
static_assert(slp::RealMatrixLike<EigBlock>);
static_assert(slp::RealMatrixLike<EigMatrix>);
static_assert(!slp::RealMatrixLike<double>);
static_assert(!slp::RealMatrixLike<int>);
static_assert(slp::RealMatrixLike<SlpRealSubmatrix>);
static_assert(slp::RealMatrixLike<SlpRealMatrix>);
static_assert(!slp::RealMatrixLike<SlpReal>);
static_assert(!slp::RealMatrixLike<EigComplexMatrix>);
static_assert(!slp::RealMatrixLike<SlpComplexMatrix>);

// RealScalarLike
static_assert(!slp::RealScalarLike<EigBlock>);
static_assert(!slp::RealScalarLike<EigMatrix>);
static_assert(slp::RealScalarLike<double>);
static_assert(slp::RealScalarLike<int>);
static_assert(!slp::RealScalarLike<SlpRealSubmatrix>);
static_assert(!slp::RealScalarLike<SlpRealMatrix>);
static_assert(slp::RealScalarLike<SlpReal>);

// EigenMatrixLike
static_assert(slp::EigenMatrixLike<EigBlock>);
static_assert(slp::EigenMatrixLike<EigMatrix>);
static_assert(!slp::EigenMatrixLike<double>);
static_assert(!slp::EigenMatrixLike<int>);
static_assert(!slp::EigenMatrixLike<SlpRealSubmatrix>);
static_assert(!slp::EigenMatrixLike<SlpRealMatrix>);
static_assert(!slp::EigenMatrixLike<SlpReal>);
static_assert(slp::EigenMatrixLike<EigComplexMatrix>);
static_assert(!slp::EigenMatrixLike<SlpComplexMatrix>);

// EigenRealMatrixLike
static_assert(slp::EigenRealMatrixLike<EigBlock>);
static_assert(slp::EigenRealMatrixLike<EigMatrix>);
static_assert(!slp::EigenRealMatrixLike<double>);
static_assert(!slp::EigenRealMatrixLike<int>);
static_assert(!slp::EigenRealMatrixLike<SlpRealSubmatrix>);
static_assert(!slp::EigenRealMatrixLike<SlpRealMatrix>);
static_assert(!slp::EigenRealMatrixLike<SlpReal>);
static_assert(!slp::EigenRealMatrixLike<EigComplexMatrix>);

// SleipnirRealMatrixLike
static_assert(!slp::SleipnirRealMatrixLike<EigBlock, double>);
static_assert(!slp::SleipnirRealMatrixLike<EigMatrix, double>);
static_assert(!slp::SleipnirRealMatrixLike<double, double>);
static_assert(!slp::SleipnirRealMatrixLike<int, double>);
static_assert(slp::SleipnirRealMatrixLike<SlpRealSubmatrix, double>);
static_assert(slp::SleipnirRealMatrixLike<SlpRealMatrix, double>);
static_assert(!slp::SleipnirRealMatrixLike<SlpReal, double>);

// SleipnirRealScalarLike
static_assert(!slp::SleipnirRealScalarLike<EigBlock, double>);
static_assert(!slp::SleipnirRealScalarLike<EigMatrix, double>);
static_assert(!slp::SleipnirRealScalarLike<double, double>);
static_assert(!slp::SleipnirRealScalarLike<int, double>);
static_assert(!slp::SleipnirRealScalarLike<SlpRealSubmatrix, double>);
static_assert(!slp::SleipnirRealScalarLike<SlpRealMatrix, double>);
static_assert(slp::SleipnirRealScalarLike<SlpReal, double>);
