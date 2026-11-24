import numpy as np
import pytest
from sleipnir.autodiff import Similarity2, SimilarityTwist2
from sleipnir.optimization import ExitStatus, Problem
from tolerance import solution_tolerance


def test_similarity_twist2_between_two_similarity_transforms() -> None:
    v_true = np.array([1.0, -2.0])
    θ_true = 2.0
    σ_true = -0.4

    start = Similarity2(np.array([-1.0, 0.5]), 1.0, 1.5)
    end = start * SimilarityTwist2(v_true, θ_true, σ_true).exp()

    problem = Problem()
    twist = SimilarityTwist2(
        problem.real_decision_variable(2),
        problem.real_decision_variable(),
        problem.real_decision_variable(),
    )
    problem.subject_to(start * twist.exp() == end)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert twist.linear().value().ravel() == pytest.approx(
        v_true, abs=solution_tolerance(1)
    )
    assert twist.angular().value() == pytest.approx(θ_true, abs=solution_tolerance(1))
    assert twist.log_scale().value() == pytest.approx(σ_true, abs=solution_tolerance(1))
