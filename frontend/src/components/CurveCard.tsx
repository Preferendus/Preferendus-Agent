"use client";

import {
  useRef,
  useEffect,
  useCallback,
  forwardRef,
  useImperativeHandle,
} from "react";
import {
  curvePixelPoint,
  drawCurveBackground,
  drawCurveLine,
  sampleRange,
  presetValue,
} from "@/lib/curveUtils";
import type { CurveState } from "@/lib/types";

export type CurveType =
  | "linear"
  | "beta_pert"
  | "parabolic"
  | "normal"
  | "exponential"
  | "ai";

type PresetCurveType = Exclude<CurveType, "ai">;

interface CurveCardProps {
  objective: string;
  title: string;
  equation?: React.ReactNode;
  initialPoints: [number, number][];
  onStateChange: (state: CurveState) => void;
  onRemove?: () => void;
}

export interface CurveCardHandle {
  getState: () => CurveState;
  getCurveType: () => CurveType;
  getEffectiveCurveType: () => PresetCurveType;
  reset: (points: [number, number][]) => void;
  /**
   * Apply an AI-suggested curve: switch the dropdown to "AI suggestion",
   * update the range and render points, and set the status message.
   */
  resetFromAI: (
    points: [number, number][],
    min: number,
    max: number,
    aiCurveType?: string,
  ) => void;
}

const CurveCard = forwardRef<CurveCardHandle, CurveCardProps>(
  function CurveCard(
    { objective, title, equation, initialPoints, onStateChange, onRemove },
    ref,
  ) {
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const stateRef = useRef<CurveState>({
      renderPoints: initialPoints,
    });
    const xMinRef = useRef<number>(initialPoints[0][0]);
    const xMaxRef = useRef<number>(initialPoints[initialPoints.length - 1][0]);
    const curveTypeRef = useRef<CurveType>("linear");
    const aiCurveTypeRef = useRef<PresetCurveType>("linear");
    const statusRef = useRef<HTMLSpanElement>(null);
    const rangeLabelRef = useRef<HTMLSpanElement>(null);
    const lowerInputRef = useRef<HTMLInputElement>(null);
    const modeInputRef = useRef<HTMLInputElement>(null);
    const upperInputRef = useRef<HTMLInputElement>(null);
    const selectRef = useRef<HTMLSelectElement>(null);
    const presetControlsRef = useRef<HTMLDivElement>(null);

    const setStatus = (text: string) => {
      if (statusRef.current) statusRef.current.textContent = text;
    };

    const updateState = useCallback(
      (partial: Partial<CurveState>) => {
        stateRef.current = { ...stateRef.current, ...partial };
        onStateChange(stateRef.current);
      },
      [onStateChange],
    );

    const drawCurve = useCallback(() => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const state = stateRef.current;
      drawCurveBackground(canvas, xMinRef.current, xMaxRef.current);
      const context = canvas.getContext("2d")!;
      const points = (state.renderPoints ?? []).map((point) =>
        curvePixelPoint(canvas, point, xMinRef.current, xMaxRef.current),
      );
      drawCurveLine(context, points, "#003c64");
    }, []);

    useEffect(() => {
      drawCurve();
    }, [drawCurve]);

    const updateCurveMode = useCallback(() => {
      presetControlsRef.current?.classList.toggle(
        "hidden",
        curveTypeRef.current === "ai",
      );
    }, []);

    const setCurveRange = useCallback(
      (min: number, max: number) => {
        xMinRef.current = min;
        xMaxRef.current = max;
        if (rangeLabelRef.current)
          rangeLabelRef.current.textContent = `${min} to ${max}`;
      },
      [],
    );

    const handleGenerate = useCallback(() => {
      const lower = Number(lowerInputRef.current?.value);
      const mode = Number(modeInputRef.current?.value);
      const upper = Number(upperInputRef.current?.value);
      if (
        ![lower, mode, upper].every(Number.isFinite) ||
        lower >= upper ||
        mode < lower ||
        mode > upper
      ) {
        setStatus("Require lower \u2264 mode \u2264 upper, with lower less than upper");
        return;
      }
      setCurveRange(lower, upper);
      const type = curveTypeRef.current;
      const points: [number, number][] = sampleRange(lower, upper).map((x) => [
        x,
        Math.max(0, Math.min(100, presetValue(type, x, lower, mode, upper))),
      ]);
      if (type === "beta_pert") {
        const maximum = Math.max(...points.map((p) => p[1]));
        points.forEach((p) => (p[1] = maximum ? (p[1] / maximum) * 100 : 0));
      }
      updateState({ renderPoints: points });
      setStatus(
        `${selectRef.current?.selectedOptions[0]?.text ?? type} curve generated`,
      );
      drawCurve();
    }, [setCurveRange, updateState, drawCurve]);

    const handleClear = useCallback(() => {
      updateState({ renderPoints: null });
      setStatus("Curve cleared");
      drawCurve();
    }, [updateState, drawCurve]);

    useImperativeHandle(
      ref,
      () => ({
        getState: () => stateRef.current,
        getCurveType: () => curveTypeRef.current,
        getEffectiveCurveType: () =>
          curveTypeRef.current === "ai" ? aiCurveTypeRef.current : curveTypeRef.current,
        reset: (points: [number, number][]) => {
          xMinRef.current = points[0][0];
          xMaxRef.current = points[points.length - 1][0];
          setCurveRange(points[0][0], points[points.length - 1][0]);
          curveTypeRef.current = "linear";
          aiCurveTypeRef.current = "linear";
          if (selectRef.current) selectRef.current.value = "linear";
          if (lowerInputRef.current)
            lowerInputRef.current.value = String(points[0][0]);
          if (modeInputRef.current)
            modeInputRef.current.value = String(points[1][0]);
          if (upperInputRef.current)
            upperInputRef.current.value = String(points[points.length - 1][0]);
          updateState({
            renderPoints: points,
          });
          setStatus("Starter curve loaded");
          updateCurveMode();
          drawCurve();
        },
        resetFromAI: (
          points: [number, number][],
          min: number,
          max: number,
          aiCurveType?: string,
        ) => {
          const underlyingType = (() => {
            if (typeof aiCurveType !== "string") return "linear" as PresetCurveType;
            const normalized = aiCurveType.trim().toLowerCase();
            if (
              normalized === "linear"
              || normalized === "beta_pert"
              || normalized === "parabolic"
              || normalized === "normal"
              || normalized === "exponential"
            ) {
              return normalized as PresetCurveType;
            }
            return "linear" as PresetCurveType;
          })();
          xMinRef.current = min;
          xMaxRef.current = max;
          setCurveRange(min, max);
          curveTypeRef.current = "ai";
          aiCurveTypeRef.current = underlyingType;
          if (selectRef.current) selectRef.current.value = "ai";
          updateState({
            renderPoints: points,
          });
          setStatus(`✦ AI suggested curve (${underlyingType})`);
          updateCurveMode();
          drawCurve();
        },
      }),
      [setCurveRange, updateState, updateCurveMode, drawCurve],
    );

    const defaultXMin = initialPoints[0][0];
    const defaultXMax = initialPoints[initialPoints.length - 1][0];
    const defaultMode = initialPoints[1][0];

    return (
      <article className="curve-card" data-objective={objective}>
        <div className="curve-card-head">
          <h3>{title}</h3>
          <span className="curve-range-label" ref={rangeLabelRef}>
            {defaultXMin} to {defaultXMax}
          </span>
          {onRemove && (
            <button
              type="button"
              className="btn btn-secondary curve-remove-btn"
              onClick={onRemove}
              aria-label={`Remove ${title}`}
            >
              Remove
            </button>
          )}
        </div>
        <p className="equation">{equation}</p>
        <div className="curve-controls">
          <label>
            Curve type
            <select
              className="curve-type"
              ref={selectRef}
              onChange={(e) => {
                curveTypeRef.current = e.target.value as CurveType;
                if (curveTypeRef.current !== "ai") {
                  aiCurveTypeRef.current = curveTypeRef.current;
                }
                updateCurveMode();
              }}
            >
              <option value="linear">Linear</option>
              <option value="beta_pert">Beta PERT</option>
              <option value="parabolic">Parabolic</option>
              <option value="normal">Normal</option>
              <option value="exponential">Exponential</option>
              <option value="ai">AI suggestion</option>
            </select>
          </label>
          <div className="curve-preset-controls" ref={presetControlsRef}>
            <label>
              Lower{" "}
              <input
                className="curve-lower"
                ref={lowerInputRef}
                type="number"
                step="any"
                defaultValue={defaultXMin}
              />
            </label>
            <label>
              Mode{" "}
              <input
                className="curve-mode"
                ref={modeInputRef}
                type="number"
                step="any"
                defaultValue={defaultMode}
              />
            </label>
            <label>
              Upper{" "}
              <input
                className="curve-upper"
                ref={upperInputRef}
                type="number"
                step="any"
                defaultValue={defaultXMax}
              />
            </label>
            <button
              className="btn btn-secondary curve-generate"
              type="button"
              onClick={handleGenerate}
            >
              Generate
            </button>
          </div>
        </div>
        <canvas
          className="curve-canvas"
          ref={canvasRef}
          width={520}
          height={280}
        />
        <div className="curve-footer">
          <button
            className="btn btn-secondary curve-clear"
            type="button"
            onClick={handleClear}
          >
            Clear
          </button>
          <span className="curve-status" ref={statusRef}>
            Starter curve loaded
          </span>
        </div>
      </article>
    );
  },
);

export default CurveCard;
