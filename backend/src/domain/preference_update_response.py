"""Strict LLM response schema converted into flexible domain preference updates."""

import json
from typing import Any, List

from pydantic import BaseModel, Field

from src.domain.optimization_problem import (
    DecisionVariable,
    ObjectiveFunctionAssumption,
    PreferenceCurve,
    PreferenceUpdate,
)
from src.utils.latex_to_funciton import ParsedFormula


class InputBoundsResponse(BaseModel):
    """Explicit numeric bounds supported by structured LLM output."""

    min: float | None = Field(default=None, description="Known lower bound.")
    max: float | None = Field(default=None, description="Known upper bound.")


class ObjectiveFunctionInputResponse(BaseModel):
    """Objective input with a JSON-encoded value instead of an untyped schema."""

    symbol: str = Field(default="", description="The input's formula symbol.")
    meaning: str = Field(default="", description="What the input represents.")
    role: str = Field(
        default="unknown", description="Decision variable or fixed input."
    )
    unit: str = Field(default="", description="Measurement unit.")
    value_json: str | None = Field(
        default=None,
        description="Known value encoded as valid JSON text; null when unknown.",
    )
    bounds: InputBoundsResponse | None = Field(
        default=None, description="Numeric bounds."
    )
    source: str = Field(default="unknown", description="Source of the input value.")


class ObjectiveFunctionResponse(BaseModel):
    """Objective function with strictly typed LLM input metadata."""

    name: str = Field(default="", description="Concise objective-function name.")
    description: str = Field(default="", description="What the function represents.")
    function: ParsedFormula = Field(
        default_factory=ParsedFormula, description="LaTeX expression to evaluate."
    )
    model_kind: str = Field(
        default="level_1_approximation", description="Kind of objective model."
    )
    inputs: List[ObjectiveFunctionInputResponse] = Field(
        default_factory=list, description="Inputs with units, sources, and JSON values."
    )
    assumptions: List[ObjectiveFunctionAssumption] = Field(
        default_factory=list, description="Model assumptions and sources."
    )
    excluded_dependencies: List[str] = Field(
        default_factory=list, description="Deliberately omitted dependencies."
    )
    applicable_constraints: List[str] = Field(
        default_factory=list, description="Applicable constraints."
    )


class StaticVariableResponse(BaseModel):
    """A fixed input whose flexible value is transported as JSON text."""

    name: str = Field(description="Fixed input name.")
    abbreviation: str = Field(description="Formula symbol for the fixed input.")
    description: str = Field(default="", description="Meaning of the fixed input.")
    value_json: str = Field(description="Fixed value encoded as valid JSON text.")

class PreferencesUpdateCurvesResponse(BaseModel):
    """OpenAI-compatible output structure for objectives/preference curves."""

    objectives: List[PreferenceCurve] | None = Field(
        default=None, description="Updated objective collection, if changed."
    )
    warnings: List[str] = Field(
        default_factory=list,
        description="Requested curve changes omitted or not saved, with reasons.",
    )

class PreferenceUpdateResponse(BaseModel):
    """OpenAI-compatible transport for updates with flexible application values."""

    warnings: List[str] = Field(
        default_factory=list,
        description="Requested model changes omitted or not saved, with reasons.",
    )
    id: str | None = Field(
        default=None, description="And unique id for the preference state"
    )
    name: str | None = Field(default=None, description="An name for the preference state")
    description: str | None = Field(
        default=None, description="objective descriptions of the current preference state"
    )
    objective_functions: List[ObjectiveFunctionResponse] | None = Field(
        default=None, description="Complete updated objective-function collection."
    )
    decision_variables: List[DecisionVariable] | None = Field(
        default=None, description="Updated decision-variable collection."
    )
    static_variables: List[StaticVariableResponse] | None = Field(
        default=None, description="Complete updated fixed-input collection."
    )
    constraints_json: str | None = Field(
        default=None,
        description=(
            "Complete updated constraints dictionary encoded as valid JSON object text. "
            "Use null for no update and '{}' to clear constraints."
        ),
    )

    def to_preference_update(self, curves: PreferencesUpdateCurvesResponse) -> PreferenceUpdate:
        """Decode flexible JSON values and validate the existing domain update."""
        payload: dict[str, Any] = self.model_dump(
            exclude_none=True, exclude={"warnings"}
        )
        payload["objectives"] = curves.objectives
        constraints_json = payload.pop("constraints_json", None)
        if constraints_json is not None:
            constraints = json.loads(constraints_json)
            if not isinstance(constraints, dict):
                raise ValueError("constraints_json must encode a JSON object.")
            payload["constraints"] = constraints
        for variable in payload.get("static_variables", []):
            variable["value"] = json.loads(variable.pop("value_json"))
        for objective, response_objective in zip(
            payload.get("objective_functions", []),
            self.objective_functions or [],
            strict=True,
        ):
            objective["function"] = response_objective.function
            for model_input in objective.get("inputs", []):
                value_json = model_input.pop("value_json", None)
                model_input["value"] = (
                    json.loads(value_json) if value_json is not None else None
                )
        return PreferenceUpdate.model_validate(payload)
