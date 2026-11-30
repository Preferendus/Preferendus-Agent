"""Tests for objective action handling in PreferenceState."""

from src.domain.optimization_problem import (
    ObjectiveFunction,
    ObjectiveFunctionAssumption,
    ObjectiveFunctionInput,
    PreferenceState,
)


def _preference_state_with_objectives() -> PreferenceState:
    """Create explicit objective fixtures for action tests."""
    preference_state = PreferenceState(id="test", name="Test", description="Test")
    preference_state.apply_objective_added_action(
        {
            "objective_id": "objective_1",
            "name": "Objective 1",
            "weight": 0.5,
            "curve_points": [
                {"x": 0, "y": 0},
                {"x": 200, "y": 100},
                {"x": 400, "y": 0},
            ],
        }
    )
    preference_state.apply_objective_added_action(
        {
            "objective_id": "objective_2",
            "name": "Objective 2",
            "weight": 0.5,
            "curve_points": [
                {"x": -200, "y": 0},
                {"x": 200, "y": 100},
                {"x": 400, "y": 0},
            ],
        }
    )
    return preference_state


def test_objective_function_metadata_has_described_defaults() -> None:
    """Objective-model metadata parses nested inputs and applies defaults."""
    objective_function = ObjectiveFunction(
        inputs=[
            {
                "symbol": "width",
                "meaning": "Deck width",
                "role": "decision_variable",
                "unit": "m",
                "value": 10,
                "bounds": {"min": 1, "max": 20},
                "source": "stakeholder_input",
            }
        ],
        assumptions=[{"description": "Uniform cross-section"}],
        excluded_dependencies=["temperature"],
        applicable_constraints=["width must be positive"],
    )

    assert objective_function.model_kind == "level_1_approximation"
    assert objective_function.inputs[0].unit == "m"
    assert objective_function.inputs[0].bounds == {"min": 1.0, "max": 20.0}
    assert objective_function.inputs[0].source == "stakeholder_input"
    assert objective_function.assumptions[0].source == "proposed_model_assumption"
    assert objective_function.excluded_dependencies == ["temperature"]
    assert objective_function.applicable_constraints == ["width must be positive"]
    assert all(field.description for field in ObjectiveFunction.model_fields.values())
    assert all(field.description for field in ObjectiveFunctionInput.model_fields.values())
    assert all(
        field.description for field in ObjectiveFunctionAssumption.model_fields.values()
    )


def test_preference_state_fields_start_empty_except_identity() -> None:
    """New sessions start without demo objectives or decision-variable bounds."""
    preference_state = PreferenceState(id="test", name="Test", description="Test")

    assert preference_state.objectives == []
    assert preference_state.decision_variables == []
    assert preference_state.static_variables == []
    assert preference_state.constraints == {}
    assert preference_state.created_at is None
    assert preference_state.updated_at is None


def test_preference_state_parses_decision_and_static_variables() -> None:
    """Variable dictionaries are validated and stored as Pydantic objects."""
    preference_state = PreferenceState(
        id="test",
        name="Test",
        description="Test",
        decision_variables=[
            {
                "name": "width",
                "description": "Deck width in meters",
                "value": 10,
                "minimum": 1,
                "maximum": 20,
            }
        ],
        static_variables=[
            {
                "name": "density",
                "description": "Material density in tonnes per cubic meter",
                "value": 7.85,
            }
        ],
    )

    decision_variable = preference_state.decision_variables[0]
    static_variable = preference_state.static_variables[0]
    assert decision_variable.name == "width"
    assert decision_variable.description == "Deck width in meters"
    assert decision_variable.value == 10
    assert decision_variable.minimum == 1
    assert decision_variable.maximum == 20
    assert static_variable.name == "density"
    assert static_variable.description == "Material density in tonnes per cubic meter"
    assert static_variable.value == 7.85


def test_apply_objective_action_accepts_string_objective_id_for_curve_update() -> None:
    """Copilot payloads with objective_id='objective_1' update curve data."""
    problem = _preference_state_with_objectives()

    payload = {
        "objective_id": "objective_1",
        "preference_curve": {
            "type": "linear",
            "points": [{"x": 0, "y": 100}, {"x": 400, "y": 0}],
        },
        "input_range": {"min": 0, "max": 400},
    }

    problem.apply_objective_action(payload)

    objective = next(obj for obj in problem.objectives if obj.id == "objective_1")
    assert objective.curve_type == "ai"
    assert objective.ai_curve_type == "linear"
    assert objective.minimum == 0
    assert objective.maximum == 400
    assert [(p.x, p.y) for p in objective.curve_points] == [(0.0, 100.0), (400.0, 0.0)]


def test_apply_objective_action_preserves_underlying_ai_curve_type() -> None:
    """AI objective updates keep discrete underlying curve family metadata."""
    problem = _preference_state_with_objectives()

    payload = {
        "objective_id": "objective_1",
        "preference_curve": {
            "type": "beta_pert",
            "points": [
                {"x": 0, "y": 0},
                {"x": 200, "y": 100},
                {"x": 400, "y": 0},
            ],
        },
        "input_range": {"min": 0, "max": 400},
    }

    problem.apply_objective_action(payload)

    objective = next(obj for obj in problem.objectives if obj.id == "objective_1")
    assert objective.curve_type == "ai"
    assert objective.ai_curve_type == "beta_pert"
    assert len(objective.curve_points) == 300
    mid_point = objective.curve_points[len(objective.curve_points) // 2]
    assert 0.0 <= mid_point.y <= 100.0
    assert mid_point.y != objective.curve_points[0].y


def test_apply_objective_action_accepts_string_objective_id_for_weight_update() -> None:
    """Accept flow payloads with objective_id+weight update objective weight."""
    problem = _preference_state_with_objectives()

    problem.apply_objective_action({"objective_id": "objective_2", "weight": 0.73})

    objective = next(obj for obj in problem.objectives if obj.id == "objective_2")
    assert objective.weight == 0.73


def test_apply_objective_action_accepts_renamed_objective_for_updates() -> None:
    """Suggested changes resolve a current display name to the stable objective id."""
    problem = _preference_state_with_objectives()
    problem.apply_objective_added_action(
        {
            "objective_id": "objective_3",
            "name": "Objective 3",
            "weight": 0.1,
            "curve_points": [{"x": 0, "y": 100}, {"x": 100, "y": 0}],
        }
    )
    problem.apply_state_patch(
        {"objectives": [{"id": "objective_3", "name": "Ballast GM"}]}
    )
    objective = next(obj for obj in problem.objectives if obj.id == "objective_3")
    assert "goal" not in objective.model_dump()

    problem.apply_objective_action({"objective_id": "ballast gm", "weight": 0.73})
    problem.apply_objective_action(
        {
            "objective_id": "Ballast GM",
            "preference_curve": {
                "type": "linear",
                "points": [{"x": 10, "y": 100}, {"x": 80, "y": 0}],
            },
            "input_range": {"min": 10, "max": 80},
        }
    )

    assert objective.weight == 0.73
    assert objective.minimum == 10
    assert objective.maximum == 80


def test_apply_objective_action_renames_objective_using_its_stable_id() -> None:
    """A rename action updates the display name without changing the id."""
    problem = _preference_state_with_objectives()

    problem.apply_objective_action(
        {"objective_id": "objective_1", "name": "Ballast GM"}
    )

    objective = next(obj for obj in problem.objectives if obj.id == "objective_1")
    assert objective.name == "Ballast GM"


def test_apply_state_patch_sets_discrete_ai_curve_type() -> None:
    """state_update can carry ai_curve_type without changing UI mode semantics."""
    problem = _preference_state_with_objectives()

    problem.apply_state_patch(
        {
            "objectives": [
                {
                    "id": "objective_2",
                    "curve_type": "ai",
                    "ai_curve_type": "exponential",
                }
            ]
        }
    )

    objective = next(obj for obj in problem.objectives if obj.id == "objective_2")
    assert objective.curve_type == "ai"
    assert objective.ai_curve_type == "exponential"


def test_apply_objective_action_applies_non_linear_family_for_dense_points() -> None:
    """AI payloads with many points fall back to linear-style explicit points."""
    problem = _preference_state_with_objectives()

    dense_points = [
        {"x": 0, "y": 10},
        {"x": 50, "y": 10},
        {"x": 100, "y": 10},
        {"x": 150, "y": 10},
        {"x": 200, "y": 10},
        {"x": 250, "y": 10},
        {"x": 300, "y": 10},
    ]
    payload = {
        "objective_id": "objective_1",
        "preference_curve": {
            "type": "exponential",
            "points": dense_points,
        },
        "input_range": {"min": 0, "max": 300},
    }

    problem.apply_objective_action(payload)

    objective = next(obj for obj in problem.objectives if obj.id == "objective_1")
    assert objective.curve_type == "ai"
    assert objective.ai_curve_type == "linear"
    assert len(objective.curve_points) == len(dense_points)
    assert [point.x for point in objective.curve_points] == [
        float(point["x"]) for point in dense_points
    ]
    assert [point.y for point in objective.curve_points] == [
        float(point["y"]) for point in dense_points
    ]


def test_apply_objective_action_four_points_generate_dense_exponential_curve() -> None:
    """Four-point non-linear payloads fall back to linear-style explicit points."""
    problem = _preference_state_with_objectives()

    control_points = [
        {"x": 0, "y": 0},
        {"x": 100, "y": 35},
        {"x": 200, "y": 100},
        {"x": 400, "y": 0},
    ]
    payload = {
        "objective_id": "objective_1",
        "preference_curve": {
            "type": "exponential",
            "points": control_points,
        },
        "input_range": {"min": 0, "max": 400},
    }

    problem.apply_objective_action(payload)

    objective = next(obj for obj in problem.objectives if obj.id == "objective_1")
    assert objective.ai_curve_type == "linear"
    assert len(objective.curve_points) == len(control_points)
    assert [(point.x, point.y) for point in objective.curve_points] == [
        (float(point["x"]), float(point["y"])) for point in control_points
    ]


def test_apply_objective_action_three_points_generate_dense_exponential_curve() -> None:
    """Exactly three non-linear control points trigger generated smooth curve."""
    problem = _preference_state_with_objectives()

    control_points = [
        {"x": 0, "y": 0},
        {"x": 200, "y": 100},
        {"x": 400, "y": 0},
    ]
    payload = {
        "objective_id": "objective_1",
        "preference_curve": {
            "type": "exponential",
            "points": control_points,
        },
        "input_range": {"min": 0, "max": 400},
    }

    problem.apply_objective_action(payload)

    objective = next(obj for obj in problem.objectives if obj.id == "objective_1")
    assert objective.ai_curve_type == "exponential"
    assert len(objective.curve_points) == 300
    assert abs(objective.curve_points[0].x - 0.0) < 1e-6
    assert abs(objective.curve_points[-1].x - 400.0) < 1e-6
    assert abs(objective.curve_points[0].y) < 1e-6
    assert abs(objective.curve_points[-1].y) < 1e-6
