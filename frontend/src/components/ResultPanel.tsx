"use client";

import { useRef, useEffect } from "react";
import {
  drawCurveBackground,
  drawCurveLine,
  curvePixelPoint,
  drawResultMarker,
} from "@/lib/curveUtils";
import type { OptimizationResult, CurveState } from "@/lib/types";

interface ResultPanelProps {
  result: OptimizationResult | null;
  curveStates: Record<string, CurveState>;
  curveRanges: Record<string, { xMin: number; xMax: number }>;
}

const RESULT_CURVE_DETAILS: Record<
  string,
  { label: string; preferenceKey: keyof OptimizationResult; objectiveKey: keyof OptimizationResult }
> = {
  objective_1: {
    label: "Objective 1",
    preferenceKey: "preference_1",
    objectiveKey: "objective_1",
  },
  objective_2: {
    label: "Objective 2",
    preferenceKey: "preference_2",
    objectiveKey: "objective_2",
  },
};

function resultNumber(value: number): string {
  return Number(value).toFixed(3);
}

interface ResultCurveFigureProps {
  objective: string;
  result: OptimizationResult;
  curveState: CurveState;
  xMin: number;
  xMax: number;
}

function ResultCurveFigure({
  objective,
  result,
  curveState,
  xMin,
  xMax,
}: ResultCurveFigureProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const details = RESULT_CURVE_DETAILS[objective];

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    drawCurveBackground(canvas, xMin, xMax);
    const context = canvas.getContext("2d");
    if (!context) return;
    const points = (curveState.renderPoints ?? []).map((p) =>
      curvePixelPoint(canvas, p, xMin, xMax),
    );
    drawCurveLine(context, points, "#003c64");
    drawResultMarker(
      canvas,
      result[details.objectiveKey] as number,
      result[details.preferenceKey] as number,
      xMin,
      xMax,
    );
  }, [result, curveState, xMin, xMax, details]);

  const objValue = result[details.objectiveKey] as number;
  const prefValue = result[details.preferenceKey] as number;
  const inRange = objValue >= xMin && objValue <= xMax;
  const markerText = `O = ${resultNumber(objValue)} | P = ${resultNumber(inRange ? Math.max(0, Math.min(100, prefValue)) : 0)}`;
  const pointDescription = inRange ? markerText : `${markerText} outside configured range`;

  return (
    <figure className="result-curve" data-result-objective={objective}>
      <figcaption>
        <span className="result-curve-title">{details.label} Preference Curve</span>
        <span className="result-curve-point">{pointDescription}</span>
      </figcaption>
      <canvas
        className="result-curve-canvas"
        ref={canvasRef}
        width={520}
        height={280}
        aria-label={`${details.label} preference curve. Selected result: ${pointDescription}.`}
      />
    </figure>
  );
}

export default function ResultPanel({
  result,
  curveStates,
  curveRanges,
}: ResultPanelProps) {
  if (!result) {
    return (
      <section className="panel" aria-labelledby="result-heading">
        <h2 id="result-heading">Optimization Result</h2>
        <p className="hint">Run an optimization to see the selected candidate.</p>
      </section>
    );
  }

  return (
    <section className="panel" aria-labelledby="result-heading">
      <h2 id="result-heading">Optimization Result</h2>
      <p className="hint">
        The selected candidate has the highest IMAP rank in the final
        population.
      </p>
      <table className="summary-table">
        <tbody>
          <tr>
            <th>x1</th>
            <td>{resultNumber(result.x1)}</td>
          </tr>
          <tr>
            <th>x2</th>
            <td>{resultNumber(result.x2)}</td>
          </tr>
          <tr>
            <th>Objective 1</th>
            <td>{resultNumber(result.objective_1)}</td>
          </tr>
          <tr>
            <th>Objective 2</th>
            <td>{resultNumber(result.objective_2)}</td>
          </tr>
          <tr>
            <th>Objective 1 Preference</th>
            <td>{resultNumber(result.preference_1)}</td>
          </tr>
          <tr>
            <th>Objective 2 Preference</th>
            <td>{resultNumber(result.preference_2)}</td>
          </tr>
          <tr>
            <th>IMAP Score</th>
            <td>{resultNumber(result.imap_score)}</td>
          </tr>
        </tbody>
      </table>
      <div className="result-curves">
        {Object.entries(RESULT_CURVE_DETAILS).map(([key]) => (
          <ResultCurveFigure
            key={key}
            objective={key}
            result={result}
            curveState={curveStates[key]}
            xMin={curveRanges[key]?.xMin ?? 0}
            xMax={curveRanges[key]?.xMax ?? 1}
          />
        ))}
      </div>
    </section>
  );
}
