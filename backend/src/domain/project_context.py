"""Structured interview context returned by the elicitation context builder."""

from typing import List, Literal

from pydantic import BaseModel, Field

EvidenceSource = Literal[
    "stakeholder", "assistant_example", "schematic_anchor", "application_state"
]


class WorkflowStatus(BaseModel):
    """Progress through the preference interview."""

    current_step: str = Field(default="", description="Current interview step.")
    completed_steps: List[str] = Field(
        default_factory=list, description="Completed steps."
    )
    remaining_steps: List[str] = Field(
        default_factory=list, description="Remaining steps."
    )


class QualitativeShape(BaseModel):
    """Evidence-grounded description of how desirability changes."""

    description: str | None = Field(
        default=None, description="Shape in ordinary language."
    )
    pattern: str | None = Field(
        default=None, description="Observed qualitative pattern."
    )
    status: str = Field(
        default="unknown", description="Expressed, tentative, or unknown."
    )
    evidence: List[str] = Field(
        default_factory=list, description="Supporting statements."
    )


class QuantitativeEvidence(BaseModel):
    """A quantitative statement preserved with its provenance."""

    description: str = Field(
        description="Quantitative information, including units and qualifications."
    )
    source: EvidenceSource = Field(
        description="Origin of the information, not its presumed validity."
    )


class SchematicAnchor(BaseModel):
    """A graph anchor that must not be mistaken for a confirmed preference."""

    description: str = Field(description="Meaning and qualifications of the anchor.")
    source: EvidenceSource = Field(description="Origin of the anchor.")
    x: float | None = Field(
        default=None, description="Explicit x-coordinate, if known."
    )
    y: float | None = Field(
        default=None, description="Explicit y-coordinate, if known."
    )


class ObjectivePreference(BaseModel):
    """Qualitative preferences and explicitly available quantitative evidence."""

    more_desirable: List[str] = Field(
        default_factory=list, description="Preferred outcomes."
    )
    less_desirable: List[str] = Field(
        default_factory=list, description="Less preferred outcomes."
    )
    acceptable: List[str] = Field(
        default_factory=list, description="Acceptable outcomes."
    )
    unacceptable: List[str] = Field(
        default_factory=list, description="Unacceptable outcomes."
    )
    reasons: List[str] = Field(
        default_factory=list, description="Reasons behind preferences."
    )
    qualifications: List[str] = Field(
        default_factory=list, description="Conditions affecting preferences."
    )
    qualitative_shape: QualitativeShape = Field(
        default_factory=QualitativeShape, description="Qualitative desirability shape."
    )
    quantitative_evidence: List[QuantitativeEvidence] = Field(
        default_factory=list, description="Numeric statements with their sources."
    )
    schematic_anchors: List[SchematicAnchor] = Field(
        default_factory=list,
        description="Illustrative graph anchors with their sources.",
    )


class ContextObjective(BaseModel):
    """An objective identified in the stakeholder conversation."""

    name: str = Field(default="", description="Concise objective name.")
    stakeholder_wording: List[str] = Field(
        default_factory=list, description="Stakeholder's own words."
    )
    outcome: str = Field(default="", description="Outcome the stakeholder cares about.")
    why_it_matters: str | None = Field(
        default=None, description="Why the outcome matters."
    )
    status: str = Field(
        default="tentative",
        description="Whether the objective is tentative or confirmed.",
    )
    evidence: List[str] = Field(
        default_factory=list, description="Statements supporting the objective."
    )
    preference: ObjectivePreference = Field(
        default_factory=ObjectivePreference,
        description="Preferences concerning this objective.",
    )
    relationships: List[str] = Field(
        default_factory=list, description="Relationships with other objectives."
    )
    confidence: str | None = Field(
        default=None, description="Qualitative confidence and its basis."
    )
    open_questions: List[str] = Field(
        default_factory=list, description="Unresolved ambiguities about the objective."
    )


class ProjectContext(BaseModel):
    """Structured interview context, separate from preference-model updates."""

    workflow_status: WorkflowStatus = Field(
        default_factory=WorkflowStatus, description="Interview progress."
    )
    user_intent: str = Field(default="", description="Stakeholder's current intent.")
    project_context: str = Field(default="", description="Relevant project background.")
    objectives: List[ContextObjective] = Field(
        default_factory=list, description="Tentative and confirmed objectives."
    )
    supporting_concerns: List[str] = Field(
        default_factory=list, description="Concerns that are not separate objectives."
    )
    requirements_and_limits: List[str] = Field(
        default_factory=list, description="Known preference requirements and restrictions."
    )
    tradeoffs: List[str] = Field(
        default_factory=list, description="Emerging trade-offs between outcomes."
    )
    open_topics: List[str] = Field(
        default_factory=list,
        description="Unresolved topics, including state mismatches.",
    )
    recent_summary: str = Field(
        default="", description="Concise summary of the latest discussion."
    )
