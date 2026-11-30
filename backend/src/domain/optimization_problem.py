"""Optimization-problem models mirrored from editable frontend controls."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.domain.preference_curve import (
    CurvePoint,
    _build_ai_curve_points,
    _curve_point_from_payload,
)
from src.utils.latex_to_funciton import ParsedFormula


class PreferenceCurve(BaseModel):
    """Represent stakeholder desirability over ODESYS/FIVES performance outcomes."""

    id: str | None = Field(
        default=None,
        description=(
            "Stable identifier linking this stakeholder preference curve to its "
            "performance objective across updates. Null when not yet assigned."
        ),
    )
    name: str | None = Field(
        default=None,
        description=(
            "Human-readable name of the performance objective whose outcomes "
            "the stakeholder evaluates. Null when not yet identified."
        ),
    )
    weight: float | None = Field(
        default=None,
        description=(
            "Relative importance assigned to this preference in IMAP aggregation; "
            "not a performance value or a feasibility constraint. "
            "Null when no weight has been elicited."
        ),
    )
    minimum: float | None = Field(
        default=None,
        description=(
            "Lower performance outcome bound of the preference curve's domain, "
            "in the objective's unit. Not automatically a hard feasibility or "
            "soft acceptability limit. Null when unknown."
        ),
    )
    maximum: float | None = Field(
        default=None,
        description=(
            "Upper performance outcome bound of the preference curve's domain, "
            "in the objective's unit. Not automatically a hard feasibility or "
            "soft acceptability limit. Null when unknown."
        ),
    )
    curve_type: Literal[
        "linear",
        "beta_pert",
        "parabolic",
        "normal",
        "exponential",
        "custom",
        "ai",
    ] | None = Field(
        default=None,
        description=(
            "Curve family or editing mode mapping performance to stakeholder "
            "desirability: a named preset, custom points, or an AI-managed curve. "
            "This is not the physical objective-function model. Null when unknown."
        ),
    )
    ai_curve_type: Literal[
        "linear",
        "beta_pert",
        "parabolic",
        "normal",
        "exponential",
    ] | None = Field(
        default=None,
        description=(
            "Underlying desirability curve family when curve_type is ai. "
            "Null when unknown or when the curve is not AI-managed."
        ),
    )
    curve_points: list[CurvePoint] | None = Field(
        default=None,
        description=(
            "Points ordered by performance outcome x that define or sample the "
            "stakeholder preference P_k,i(F_i). Reference intervals may encode "
            "soft acceptability when explicitly elicited; do not infer hard "
            "feasibility constraints from these points. Null when unavailable."
        ),
    )
    preset_lower: float | None = Field(
        default=None,
        description=(
            "Lower performance reference used to generate the preset preference "
            "curve. Only an acceptability boundary if explicitly elicited as "
            "such. Null when unknown."
        ),
    )
    preset_mode: float | None = Field(
        default=None,
        description=(
            "Performance outcome at the preset curve's preference peak; may lie "
            "at either endpoint for monotonic preferences. Not the optimizer's "
            "chosen design or aggregated best-fit solution. Null when unknown."
        ),
    )
    preset_upper: float | None = Field(
        default=None,
        description=(
            "Upper performance reference used to generate the preset preference "
            "curve. Only an acceptability boundary if explicitly elicited as "
            "such. Null when unknown."
        ),
    )
    draw_minimum: float | None = Field(
        default=None,
        description=(
            "Lower performance value displayed in the curve drawing area; a UI "
            "range setting, not a feasibility or acceptability constraint. "
            "Null when unspecified."
        ),
    )
    draw_maximum: float | None = Field(
        default=None,
        description=(
            "Upper performance value displayed in the curve drawing area; a UI "
            "range setting, not a feasibility or acceptability constraint. "
            "Null when unspecified."
        ),
    )

class ObjectiveFunctionInput(BaseModel):
    """An input used by an objective-function model."""

    symbol: str = Field(default="", description="The input's formula symbol.")
    meaning: str = Field(default="", description="What the input represents.")
    role: str = Field(
        default="unknown",
        description="How the input is used, such as decision_variable or fixed_input.",
    )
    unit: str = Field(default="", description="The input's measurement unit.")
    value: Any = Field(default=None, description="The known value, if available.")
    bounds: dict[str, float] | None = Field(
        default=None,
        description="Optional numeric bounds for the input, such as min and max.",
    )
    source: str = Field(
        default="unknown",
        description="Where the input value came from, or why it is unknown.",
    )


class ObjectiveFunctionAssumption(BaseModel):
    """An assumption made when proposing an objective-function model."""

    description: str = Field(
        default="", description="The assumption and its relevance to the model."
    )
    source: str = Field(
        default="proposed_model_assumption",
        description="How this assumption was introduced or sourced.",
    )


class ObjectiveFunction(BaseModel):
    """Objective function and metadata needed to interpret its expression."""

    name: str = Field(default="", description="A concise name for the model.")
    description: str = Field(
        default="", description="What the objective function represents."
    )
    function: ParsedFormula = Field(
        default_factory=ParsedFormula,
        description="The parsed expression and callable evaluator.",
    )
    model_kind: str = Field(
        default="level_1_approximation",
        description="The kind of model used to produce this objective function.",
    )
    inputs: list[ObjectiveFunctionInput] = Field(
        default_factory=list,
        description="Inputs required by the model, including units and value sources.",
    )
    assumptions: list[ObjectiveFunctionAssumption] = Field(
        default_factory=list,
        description="Assumptions made when defining or simplifying the model.",
    )
    excluded_dependencies: list[str] = Field(
        default_factory=list,
        description="Dependencies deliberately omitted from the model.",
    )
    applicable_constraints: list[str] = Field(
        default_factory=list,
        description="Constraints that apply to this model or its inputs.",
    )


class DecisionVariable(BaseModel):
    """A decision variable and its optional numeric bounds."""

    name: str
    abbreviation: str
    description: str = ""
    value: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    integer: bool = Field(
        default=False, description="True when only whole numbers are allowed, e.g. a vessel count."
    )


class StaticVariable(BaseModel):
    """A named fixed variable value supplied to the optimization problem."""

    name: str
    abbreviation: str
    description: str = ""
    value: float


class PreferenceUpdate(BaseModel):
    """LLM-proposed preference updates, with None indicating no update."""

    id: str | None = Field(
        default=None,
        description="Updated identifier for the preference state, if changed.",
    )
    name: str | None = Field(
        default=None,
        description="Updated name for the decision or optimization problem.",
    )
    description: str | None = Field(
        default=None,
        description="Updated description of the problem, its context, or its goals.",
    )
    objectives: list[PreferenceCurve] | None = Field(
        default=None,
        description="New or updated preference curves defining stakeholder objectives.",
    )
    objective_functions: list[ObjectiveFunction] | None = Field(
        default=None,
        description="New or updated objective-function models and their metadata.",
    )
    decision_variables: list[DecisionVariable] | None = Field(
        default=None,
        description="New or updated variables the optimizer can choose and their bounds.",
    )
    static_variables: list[StaticVariable] | None = Field(
        default=None,
        description="New or updated fixed inputs and their known values.",
    )
    constraints: dict[str, Any] | None = Field(
        default=None,
        description="New or updated restrictions that feasible solutions must satisfy.",
    )


class PreferenceState(BaseModel):
    """Stakeholder-defined preferences and model settings for a decision."""

    id: str | None = None
    name: str | None = None
    description: str | None = None
    objectives: list[PreferenceCurve] = Field(default_factory=list)
    objective_functions: list[ObjectiveFunction] = Field(default_factory=list)
    decision_variables: list[DecisionVariable] = Field(default_factory=list)
    static_variables: list[StaticVariable] = Field(default_factory=list)
    constraints: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None
    updated_at: datetime | None = None

    # ------------------------------------------------------------------
    # State-mutation helpers (used by the WS endpoint)
    # ------------------------------------------------------------------

    def apply_objective_action(self, payload: dict[str, Any]) -> None:
        """Apply an ``objective_updated`` action payload in place.

        Handles two payload shapes:

        * **AI/Copilot** shape (numeric ``objective_id`` + ``preference_curve``
          + ``input_range``):

          .. code-block:: json

              {
                  "objective_id": 1,
                  "preference_curve": {
                      "type": "linear",
                      "points": [{"x": 0, "y": 100}, {"x": 400, "y": 0}]
                  },
                  "input_range": {"min": 0, "max": 400}
              }

        * **Weight-only** shape (keys ``weight_objective_1`` /
          ``weight_objective_2``):

          .. code-block:: json

              {"weight_objective_1": 0.6, "weight_objective_2": 0.4}
        """
        now = datetime.now(UTC)

        def resolve_objective_key(raw_id: Any) -> str | None:
            """Map incoming objective ids, ordinals, or names to internal ids."""
            if isinstance(raw_id, int) and 1 <= raw_id <= len(self.objectives):
                return self.objectives[raw_id - 1].id
            if isinstance(raw_id, str):
                normalized = raw_id.strip().lower()
                if normalized in {
                    objective.id.strip().lower()
                    for objective in self.objectives
                    if objective.id is not None
                }:
                    return next(
                        objective.id
                        for objective in self.objectives
                        if objective.id is not None
                        and objective.id.strip().lower() == normalized
                    )
                if normalized.isdigit():
                    ordinal = int(normalized)
                    if 1 <= ordinal <= len(self.objectives):
                        return self.objectives[ordinal - 1].id
                for objective in self.objectives:
                    if objective.name is not None and objective.name.strip().lower() == normalized:
                        return objective.id
            return None

        def normalize_ai_curve_type(raw_type: Any) -> Literal[
            "linear",
            "beta_pert",
            "parabolic",
            "normal",
            "exponential",
        ]:
            if isinstance(raw_type, str):
                normalized = raw_type.strip().lower()
                if normalized in {
                    "linear",
                    "beta_pert",
                    "parabolic",
                    "normal",
                    "exponential",
                }:
                    return normalized  # type: ignore[return-value]
            return "linear"

        def resolve_mode(
            raw_points: list[Any],
            lower: float,
            upper: float,
            preference_curve: dict[str, Any],
        ) -> float:
            """Resolve curve mode from payload, control points, or midpoint."""
            raw_mode = preference_curve.get("mode")
            if isinstance(raw_mode, (int, float)):
                return float(raw_mode)
            candidate_points = [point for point in raw_points if isinstance(point, dict)]
            if len(candidate_points) >= 3:
                max_point = max(
                    candidate_points,
                    key=lambda point: float(point.get("y", 0.0)),
                )
                max_x = max_point.get("x")
                if isinstance(max_x, (int, float)):
                    return float(max_x)
            return (lower + upper) / 2.0

        # --- Weight-only shape -----------------------------------------------
        obj_by_id: dict[str, PreferenceCurve] = {
            o.id: o for o in self.objectives if o.id is not None
        }
        if "weight_objective_1" in payload and "objective_1" in obj_by_id:
            obj_by_id["objective_1"].weight = float(payload["weight_objective_1"])
            self.updated_at = now
        if "weight_objective_2" in payload and "objective_2" in obj_by_id:
            obj_by_id["objective_2"].weight = float(payload["weight_objective_2"])
            self.updated_at = now

        # Frontend/Copilot weight shape: {"objective_id": "objective_1", "weight": 0.6}
        objective_key = resolve_objective_key(payload.get("objective_id"))
        if objective_key is not None and isinstance(payload.get("name"), str):
            name = payload["name"].strip()
            obj = obj_by_id.get(objective_key)
            if obj is not None and name:
                obj.name = name
                self.updated_at = now
        if objective_key is not None and "weight" in payload:
            obj = obj_by_id.get(objective_key)
            if obj is not None:
                obj.weight = float(payload["weight"])
                self.updated_at = now

        # --- AI/Copilot shape -------------------------------------------------
        if objective_key is None:
            return
        obj = obj_by_id.get(objective_key)
        if obj is None:
            return

        preference_curve = payload.get("preference_curve")
        input_range = payload.get("input_range")
        if not isinstance(preference_curve, dict) or not isinstance(input_range, dict):
            return

        underlying_curve_type = normalize_ai_curve_type(preference_curve.get("type"))

        raw_points = preference_curve.get("points", [])
        if not isinstance(raw_points, list) or len(raw_points) < 2:
            return

        new_points: list[CurvePoint] = []
        for pt in raw_points:
            point = _curve_point_from_payload(pt)
            if point is not None:
                new_points.append(point)

        if len(new_points) < 2:
            return

        x_min = input_range.get("min")
        x_max = input_range.get("max")
        if isinstance(x_min, (int, float)) and isinstance(x_max, (int, float)):
            new_points[0] = CurvePoint(x=float(x_min), y=new_points[0].y)
            new_points[-1] = CurvePoint(x=float(x_max), y=new_points[-1].y)
            obj.minimum = float(x_min)
            obj.maximum = float(x_max)
            obj.draw_minimum = float(x_min)
            obj.draw_maximum = float(x_max)

        if (
            obj.minimum is not None
            and obj.maximum is not None
            and obj.minimum < obj.maximum
        ) and underlying_curve_type in {
            "beta_pert",
            "parabolic",
            "normal",
            "exponential",
        }:
            if len(new_points) == 3:
                mode = resolve_mode(raw_points, obj.minimum, obj.maximum, preference_curve)
                new_points = _build_ai_curve_points(
                    underlying_curve_type,
                    obj.minimum,
                    mode,
                    obj.maximum,
                )
            else:
                # For non-3-point inputs, keep explicit points and treat as linear-style.
                underlying_curve_type = "linear"

        obj.curve_points = new_points
        obj.curve_type = "ai"
        obj.ai_curve_type = underlying_curve_type
        self.updated_at = now

    @staticmethod
    def _extract_curve_points(payload: dict[str, Any]) -> list[CurvePoint] | None:
        """Parse curve points from a flat or nested ``preference_curve`` payload."""
        raw_points = payload.get("curve_points")
        if not isinstance(raw_points, list):
            preference_curve = payload.get("preference_curve")
            if isinstance(preference_curve, dict):
                raw_points = preference_curve.get("points")
        if not isinstance(raw_points, list):
            return None
        points: list[CurvePoint] = []
        for pt in raw_points:
            try:
                point = _curve_point_from_payload(pt)
            except (TypeError, ValueError):
                continue
            if point is not None:
                points.append(point)
        return points if len(points) >= 2 else None

    def apply_objective_added_action(self, payload: dict[str, Any]) -> None:
        """Append a new objective from an ``objective_added`` action payload.

        Ignored when the id is missing, blank, or already in use. Falls back
        to a linear starter curve spanning ``minimum``/``maximum`` when no
        curve points are supplied.
        """
        raw_id = payload.get("objective_id") or payload.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            return
        objective_id = raw_id.strip()
        if any(o.id == objective_id for o in self.objectives):
            return

        raw_name = payload.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else objective_id

        try:
            weight = float(payload.get("weight", 0.0))
        except (TypeError, ValueError):
            weight = 0.0

        points = self._extract_curve_points(payload)
        if points is None:
            try:
                minimum = float(payload.get("minimum", 0.0))
                maximum = float(payload.get("maximum", 100.0))
            except (TypeError, ValueError):
                minimum, maximum = 0.0, 100.0
            if maximum <= minimum:
                maximum = minimum + 1.0
            points = [CurvePoint(x=minimum, y=100.0), CurvePoint(x=maximum, y=0.0)]

        minimum = points[0].x
        maximum = points[-1].x
        if minimum is None or maximum is None:
            return
        self.objectives.append(
            PreferenceCurve(
                id=objective_id,
                name=name,
                weight=weight,
                minimum=minimum,
                maximum=maximum,
                curve_type="linear",
                ai_curve_type=None,
                curve_points=points,
                preset_lower=minimum,
                preset_mode=(minimum + maximum) / 2.0,
                preset_upper=maximum,
                draw_minimum=minimum,
                draw_maximum=maximum,
            )
        )
        self.updated_at = datetime.now(UTC)

    def apply_objective_removed_action(self, payload: dict[str, Any]) -> None:
        """Remove one objective by id; a problem must keep at least one."""
        raw_id = payload.get("objective_id") or payload.get("id")
        if not isinstance(raw_id, str) or len(self.objectives) <= 1:
            return
        objective_id = raw_id.strip()
        remaining = [o for o in self.objectives if o.id != objective_id]
        if len(remaining) == len(self.objectives):
            return
        self.objectives = remaining
        self.updated_at = datetime.now(UTC)

    def apply_state_patch(self, patch: dict[str, Any]) -> None:
        """Apply a partial state patch sent by the frontend (``state_update``).

        Accepted keys (all optional):

        * ``objectives`` - list of partial objective dicts (matched by ``id``).
          Recognised sub-keys: ``weight``, ``minimum``, ``maximum``,
          ``curve_type``, ``curve_points``.
        * ``objectives_added`` - list of new objective payloads (see
          :meth:`apply_objective_added_action`).
        * ``objectives_removed`` - list of objective ids to drop.
        """
        now = datetime.now(UTC)

        for raw_new_obj in patch.get("objectives_added", []):
            if isinstance(raw_new_obj, dict):
                self.apply_objective_added_action(raw_new_obj)

        for raw_removed_id in patch.get("objectives_removed", []):
            if isinstance(raw_removed_id, str):
                self.apply_objective_removed_action({"objective_id": raw_removed_id})

        obj_by_id = {o.id: o for o in self.objectives}

        for raw_obj in patch.get("objectives", []):
            if not isinstance(raw_obj, dict):
                continue
            obj = obj_by_id.get(raw_obj.get("id", ""))
            if obj is None:
                continue
            if "name" in raw_obj and isinstance(raw_obj["name"], str):
                name = raw_obj["name"].strip()
                if name:
                    obj.name = name
                    self.updated_at = now
            if "weight" in raw_obj:
                obj.weight = float(raw_obj["weight"])
                self.updated_at = now
            if "minimum" in raw_obj:
                obj.minimum = float(raw_obj["minimum"])
                self.updated_at = now
            if "maximum" in raw_obj:
                obj.maximum = float(raw_obj["maximum"])
                self.updated_at = now
            if "curve_type" in raw_obj:
                obj.curve_type = raw_obj["curve_type"]
                if obj.curve_type != "ai":
                    obj.ai_curve_type = None
                self.updated_at = now
            if "ai_curve_type" in raw_obj and isinstance(raw_obj["ai_curve_type"], str):
                candidate = raw_obj["ai_curve_type"].strip().lower()
                if candidate in {
                    "linear",
                    "beta_pert",
                    "parabolic",
                    "normal",
                    "exponential",
                }:
                    obj.ai_curve_type = candidate
                    self.updated_at = now
            raw_pts = raw_obj.get("curve_points")
            if isinstance(raw_pts, list):
                new_pts: list[CurvePoint] = []
                for pt in raw_pts:
                    point = _curve_point_from_payload(pt)
                    if point is not None:
                        new_pts.append(point)
                if len(new_pts) >= 2:
                    obj.curve_points = new_pts
                    self.updated_at = now
