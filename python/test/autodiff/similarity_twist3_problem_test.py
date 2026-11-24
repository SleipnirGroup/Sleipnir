import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from sleipnir.autodiff import Rotation3, Similarity3, SimilarityTwist3
from sleipnir.optimization import ExitStatus, Problem
from tolerance import solution_tolerance


def test_similarity_twist3_between_two_similarity_transforms() -> None:
    v_true = np.array([1.0, -2.0, 0.5])
    ω_true = np.array([0.3, -1.2, 2.0])
    σ_true = -0.4

    q = Rotation.from_rotvec(np.array([0.0, 1.0, 1.0]) / np.sqrt(2.0))
    start = Similarity3(
        np.array([-1.0, 0.5, 2.0]),
        Rotation3(*q.as_quat(scalar_first=True)),
        np.log(1.5),
    )
    end = start * SimilarityTwist3(v_true, ω_true, σ_true).exp()

    problem = Problem()
    twist = SimilarityTwist3(
        problem.real_decision_variable(3),
        problem.real_decision_variable(3),
        problem.real_decision_variable(),
    )
    problem.subject_to(start * twist.exp() == end)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert twist.linear().value().ravel() == pytest.approx(
        v_true, abs=solution_tolerance(1)
    )
    assert twist.angular().value().ravel() == pytest.approx(
        ω_true, abs=solution_tolerance(1)
    )
    assert twist.log_scale().value() == pytest.approx(σ_true, abs=solution_tolerance(1))
