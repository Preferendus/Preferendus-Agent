import CurveCard, { type CurveCardHandle } from "@/components/CurveCard";
import ResultPanel from "@/components/ResultPanel";
import type { WidgetProps, WidgetType } from "@/lib/workspaceTypes";
import type { CurveState, ObjectiveState, OptimizationResult } from "@/lib/types";

interface PreferenceCurvesData {
  variant: "preference_curves";
  objectives: ObjectiveState[];
  cardRefs: React.MutableRefObject<Record<string, CurveCardHandle | null>>;
  objectiveToRenderPoints: (objective: ObjectiveState) => [number, number][];
  onStateChange: (objectiveId: string, state: CurveState) => void;
  onRemoveObjective: (objectiveId: string) => void;
  onAddObjective: () => void;
}

interface WeightsData {
  variant: "weights";
  objectives: ObjectiveState[];
  weightHintClass: string;
  weightHintText: string;
  onWeightChange: (objectiveId: string, weight: number) => void;
}

interface RunOutputData {
  variant: "run_output";
  result: OptimizationResult | null;
  curveStates: Record<string, CurveState>;
  curveRanges: Record<string, { xMin: number; xMax: number }>;
  onReset: () => void;
}

interface GraphData {
  id: string;
  x_axis?: string;
  y_axis?: string;
  x_min?: number;
  x_max?: number;
  y_min?: number;
  y_max?: number;
  points: Array<{ x: number; y: number } | [number, number]>;
  interpretation?: string;
  marker_on_trace?: {
    x: number
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function EmptyWidget({ type }: { type: string }) {
  return (
    <div className="widget-empty-state">
      <strong>{type}</strong>
      <span>Ready for AI-provided data.</span>
    </div>
  );
}

function GraphWidget({ data }: WidgetProps) {
  if (!isRecord(data) || !Array.isArray(data.points)) {
    return <EmptyWidget type="Graph widget" />;
  }

  const graph = data as unknown as GraphData;
  const points = graph.points
    .map((point) => {
      if (Array.isArray(point)) return { x: Number(point[0]), y: Number(point[1]) };
      if (isRecord(point)) return { x: Number(point.x), y: Number(point.y) };
      return { x: Number.NaN, y: Number.NaN };
    })
    .filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y));
  if (points.length < 2) return <EmptyWidget type="Graph widget" />;

  const xValues = points.map((point) => point.x);
  const yValues = points.map((point) => point.y);
  const hasXMin = Number.isFinite(graph.x_min);
  const hasXMax = Number.isFinite(graph.x_max);
  const hasYMin = Number.isFinite(graph.y_min);
  const hasYMax = Number.isFinite(graph.y_max);
  const xMin = hasXMin ? Number(graph.x_min) : Math.min(...xValues);
  const xMax = hasXMax ? Number(graph.x_max) : Math.max(...xValues);
  const yMin = hasYMin ? Number(graph.y_min) : Math.min(...yValues);
  const yMax = hasYMax ? Number(graph.y_max) : Math.max(...yValues);
  const xSpan = xMax - xMin || 1;
  const ySpan = yMax - yMin || 1;
  const plotPoints = points
    .map((point) => `${((point.x - xMin) / xSpan) * 100},${100 - ((point.y - yMin) / ySpan) * 100}`)
    .join(" ");
  const formatTick = (value: number) =>
    value.toLocaleString(undefined, { maximumFractionDigits: 2 });

  // Interpolate the line's y at the marker's x value.
  let markerPosition: { x: number; y: number } | null = null;
  const markerX = Number(graph.marker_on_trace?.x);
  if (graph.marker_on_trace && Number.isFinite(markerX)) {
    for (let i = 1; i < points.length; i += 1) {
      const a = points[i - 1];
      const b = points[i];
      if (markerX < Math.min(a.x, b.x) || markerX > Math.max(a.x, b.x)) continue;
      const t = b.x === a.x ? 0 : (markerX - a.x) / (b.x - a.x);
      const markerY = a.y + t * (b.y - a.y);
      markerPosition = {
        x: ((markerX - xMin) / xSpan) * 100,
        y: 100 - ((markerY - yMin) / ySpan) * 100,
      };
      break;
    }
  }

  return (
    <div className="workspace-stack graph-widget">
      <div className="graph-widget-plot">
        <span className="graph-widget-y-name">{graph.y_axis ?? "Y"}</span>
        {(hasYMin || hasYMax) && (
          <div className="graph-widget-y-ticks">
            <span>{hasYMax ? formatTick(yMax) : ""}</span>
            <span>{hasYMin ? formatTick(yMin) : ""}</span>
          </div>
        )}
        <svg viewBox="0 0 100 100" role="img" aria-label={graph.id} preserveAspectRatio="none">
          <polyline points={plotPoints} fill="none" stroke="currentColor" strokeWidth="2" vectorEffect="non-scaling-stroke" />
          {markerPosition && (
            // Zero-length round-capped line renders a dot unaffected by the stretched viewBox.
            <line
              x1={markerPosition.x}
              y1={markerPosition.y}
              x2={markerPosition.x}
              y2={markerPosition.y}
              stroke="currentColor"
              strokeWidth="10"
              strokeLinecap="round"
              vectorEffect="non-scaling-stroke"
            />
          )}
        </svg>
        <div className="graph-widget-x-ticks">
          <span>{formatTick(xMin)}</span>
          <span>{formatTick(xMax)}</span>
        </div>
        <div className="graph-widget-x-name">{graph.x_axis ?? "X"}</div>
      </div>
      {graph.interpretation && <p className="hint">{graph.interpretation}</p>}
    </div>
  );
}

function ChartWidget({ data }: WidgetProps) {
  if (!isRecord(data) || data.variant !== "preference_curves") {
    return <EmptyWidget type="Chart widget" />;
  }

  const curvesData = data as unknown as PreferenceCurvesData;
  return (
    <div className="workspace-stack">
      <p className="hint">
        Define the preference for each objective with a preset shape or a custom drawing.
      </p>
      <div className="curve-editor-grid">
        {curvesData.objectives.map((objective) => (
          <CurveCard
            key={objective.id}
            ref={(element) => { curvesData.cardRefs.current[objective.id] = element; }}
            objective={objective.id}
            title={objective.name}
            initialPoints={curvesData.objectiveToRenderPoints(objective)}
            onStateChange={(state) => curvesData.onStateChange(objective.id, state)}
            onRemove={
              curvesData.objectives.length > 1
                ? () => curvesData.onRemoveObjective(objective.id)
                : undefined
            }
          />
        ))}
      </div>
      <div className="action-row">
        <button
          id="add-objective-btn"
          className="btn btn-secondary"
          type="button"
          onClick={curvesData.onAddObjective}
        >
          Add Objective
        </button>
      </div>
    </div>
  );
}

function FormWidget({ data }: WidgetProps) {
  if (!isRecord(data)) return <EmptyWidget type="Form widget" />;

  if (data.variant === "weights") {
    const weightsData = data as unknown as WeightsData;
    return (
      <div className="workspace-stack">
        <p className="hint">Objective weights are normalized before IMAP ranking.</p>
        {weightsData.objectives.map((objective) => (
          <div className="form-row" key={objective.id}>
            <label htmlFor={`weight-${objective.id}`}>{objective.name} Weight</label>
            <input
              id={`weight-${objective.id}`}
              type="number"
              min="0"
              step="0.01"
              value={objective.weight}
              onChange={(event) => weightsData.onWeightChange(objective.id, Number(event.target.value))}
            />
          </div>
        ))}
        <p id="weight-check" className={weightsData.weightHintClass}>
          {weightsData.weightHintText}
        </p>
      </div>
    );
  }

  return <EmptyWidget type="Form widget" />;
}

function WorkflowWidget({ data }: WidgetProps) {
  if (!isRecord(data) || data.variant !== "run_output") {
    return <EmptyWidget type="Workflow widget" />;
  }

  const outputData = data as unknown as RunOutputData;
  return (
    <div className="workspace-stack">
      <div className="action-row action-row-tight">
        <button
          id="run-btn"
          className="btn"
          type="button"
          disabled
          title="Optimization runs are disabled while objectives are dynamically managed."
        >
          Run Optimization
        </button>
        <button
          id="reset-btn"
          className="btn btn-secondary"
          type="button"
          onClick={outputData.onReset}
        >
          Reset
        </button>
      </div>
      <p id="run-status" className="hint warn" aria-live="polite">
        Optimization runs are disabled while objectives are dynamically managed.
      </p>
      <ResultPanel
        result={outputData.result}
        curveStates={outputData.curveStates}
        curveRanges={outputData.curveRanges}
      />
    </div>
  );
}

function MapWidget() {
  return <EmptyWidget type="Map widget" />;
}

function TableWidget() {
  return <EmptyWidget type="Table widget" />;
}

function PdfWidget() {
  return <EmptyWidget type="PDF widget" />;
}

function DocumentWidget() {
  return <EmptyWidget type="Document widget" />;
}

export const widgetRegistry: Record<WidgetType, React.ComponentType<WidgetProps>> = {
  graph: GraphWidget,
  chart: ChartWidget,
  map: MapWidget,
  table: TableWidget,
  pdf: PdfWidget,
  form: FormWidget,
  workflow: WorkflowWidget,
  document: DocumentWidget,
};
