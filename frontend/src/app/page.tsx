"use client";

import { useRef, useState, useCallback } from "react";
import { type CurveCardHandle } from "@/components/CurveCard";
import CopilotPanel, { type CopilotPanelHandle } from "@/components/CopilotPanel";
import WorkspacePanel from "@/components/workspace/WorkspacePanel";
import { processWorkspaceActions } from "@/lib/workspaceActions";
import type { WidgetDefinition } from "@/lib/workspaceTypes";
import { useWorkspaceStore } from "@/stores/workspaceStore";
import type { OptimizationResult, CurveState, ObjectiveState } from "@/lib/types";

/** Convert an objective's curve_points array (from backend state) into render points. */
function backendPointsToRender(
  raw: { x: number; y: number }[],
): [number, number][] {
  return raw.map((p) => [p.x, p.y]);
}

function objectiveToRenderPoints(obj: ObjectiveState): [number, number][] {
  return backendPointsToRender(obj.curve_points);
}

export default function Home() {
  const [objectiveList, setObjectiveList] = useState<ObjectiveState[]>([]);
  const [result] = useState<OptimizationResult | null>(null);
  const [curveStates, setCurveStates] = useState<Record<string, CurveState>>({});
  const [curveRanges, setCurveRanges] = useState<
    Record<string, { xMin: number; xMax: number }>
  >({});
  const workspaceLayout = useWorkspaceStore((state) => state.layout);
  const setWorkspaceLayout = useWorkspaceStore((state) => state.setLayout);

  const cardRefs = useRef<Record<string, CurveCardHandle | null>>({});
  const copilotRef = useRef<CopilotPanelHandle | null>(null);
  const pendingLocalStateSyncAcksRef = useRef(0);
  // Snapshot of the first-loaded problem, used to restore state on Reset.
  const initialSnapshotRef = useRef<{ objectives: ObjectiveState[] }>({ objectives: [] });

  // Debounce timer for state_update pushes triggered by curve drawing.
  const stateUpdateTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  /** Push the current local state as a state_update to the backend. */
  const pushStateUpdate = useCallback(
    (patch: Record<string, unknown>) => {
      pendingLocalStateSyncAcksRef.current += 1;
      copilotRef.current?.sendStateUpdate(patch);
    },
    [],
  );

  const buildCurrentStatePatch = useCallback((): Record<string, unknown> => {
    const objectives = objectiveList.map((obj) => {
      const ref = cardRefs.current[obj.id];
      const curveType = ref?.getCurveType() ?? obj.curve_type;
      const effectiveCurveType = ref?.getEffectiveCurveType() ?? obj.curve_type;
      const points = curveStates[obj.id]?.renderPoints ?? objectiveToRenderPoints(obj);
      const minimum = points[0][0];
      const maximum = points[points.length - 1][0];

      return {
        id: obj.id,
        curve_points: points.map(([x, y]) => ({ x, y })),
        minimum,
        maximum,
        curve_type: curveType,
        ai_curve_type: curveType === "ai" ? effectiveCurveType : null,
        weight: obj.weight,
      };
    });

    return { objectives };
  }, [objectiveList, curveStates]);

  /** Debounced variant – used for high-frequency events like curve drawing. */
  const pushStateUpdateDebounced = useCallback(
    (patch: Record<string, unknown>, delayMs = 300) => {
      if (stateUpdateTimerRef.current !== null) {
        clearTimeout(stateUpdateTimerRef.current);
      }
      stateUpdateTimerRef.current = setTimeout(() => {
        stateUpdateTimerRef.current = null;
        pushStateUpdate(patch);
      }, delayMs);
    },
    [pushStateUpdate],
  );

  const handleStateChange = useCallback(
    (objective: string, state: CurveState) => {
      setCurveStates((prev) => ({ ...prev, [objective]: state }));
      const pts = state.renderPoints;
      if (pts && pts.length >= 2) {
        setCurveRanges((prev) => ({
          ...prev,
          [objective]: { xMin: pts[0][0], xMax: pts[pts.length - 1][0] },
        }));
        // Push curve update to backend (debounced for drawing speed).
        const curveType =
          cardRefs.current[objective]?.getEffectiveCurveType() ?? "linear";
        pushStateUpdateDebounced({
          objectives: [
            {
              id: objective,
              curve_points: pts.map(([x, y]) => ({ x, y })),
              minimum: pts[0][0],
              maximum: pts[pts.length - 1][0],
              curve_type: curveType,
            },
          ],
        });
      }
    },
    [pushStateUpdateDebounced],
  );

  const weightSum = objectiveList.reduce((sum, obj) => sum + obj.weight, 0);
  const weightsValid =
    Number.isFinite(weightSum) &&
    objectiveList.every((obj) => obj.weight >= 0) &&
    weightSum > 0;
  const weightHintClass = `hint${weightsValid ? " ok" : " warn"}`;
  const weightHintText = weightsValid
    ? `Weight sum: ${weightSum.toFixed(2)} (normalized for IMAP)`
    : "Use nonnegative weights with a positive total";

  const handleAddObjective = useCallback(() => {
    const name = window.prompt(
      "Name for the new objective:",
      `Objective ${objectiveList.length + 1}`,
    );
    if (!name || !name.trim()) return;
    const newObjective: ObjectiveState = {
      id: `objective_${crypto.randomUUID()}`,
      name: name.trim(),
      weight: 0,
      minimum: 0,
      maximum: 100,
      curve_type: "linear",
      ai_curve_type: null,
      curve_points: [
        { x: 0, y: 100 },
        { x: 100, y: 0 },
      ],
    };
    setObjectiveList((prev) => [...prev, newObjective]);
    pushStateUpdate({ objectives_added: [newObjective] });
  }, [objectiveList.length, pushStateUpdate]);

  const handleRemoveObjective = useCallback(
    (id: string) => {
      if (objectiveList.length <= 1) return;
      setObjectiveList((prev) => prev.filter((obj) => obj.id !== id));
      delete cardRefs.current[id];
      setCurveStates((prev) => {
        const next = { ...prev };
        delete next[id];
        return next;
      });
      pushStateUpdate({ objectives_removed: [id] });
    },
    [objectiveList.length, pushStateUpdate],
  );

  const handleReset = useCallback(() => {
    const snapshot = initialSnapshotRef.current;
    if (!snapshot) return;
    setObjectiveList(snapshot.objectives);
    for (const obj of snapshot.objectives) {
      cardRefs.current[obj.id]?.reset(objectiveToRenderPoints(obj));
    }
    // Push the reset state to backend.
    pushStateUpdate({
      objectives: snapshot.objectives.map((obj) => ({
        id: obj.id,
        curve_points: obj.curve_points,
        minimum: obj.minimum,
        maximum: obj.maximum,
        curve_type: "linear",
        weight: obj.weight,
      })),
    });
  }, [pushStateUpdate]);

  const handleWeightChange = useCallback(
    (objectiveId: string, weight: number) => {
      setObjectiveList((prev) =>
        prev.map((objective) =>
          objective.id === objectiveId ? { ...objective, weight } : objective,
        ),
      );
      pushStateUpdate({ objectives: [{ id: objectiveId, weight }] });
    },
    [pushStateUpdate],
  );

  const getWidgetData = useCallback(
    (widget: WidgetDefinition) => {
      const variant = widget.props?.variant;
      if (variant === "preference_curves") {
        return {
          variant,
          objectives: objectiveList,
          cardRefs,
          objectiveToRenderPoints,
          onStateChange: handleStateChange,
          onRemoveObjective: handleRemoveObjective,
          onAddObjective: handleAddObjective,
        };
      }
      if (variant === "weights") {
        return {
          variant,
          objectives: objectiveList,
          weightHintClass,
          weightHintText,
          onWeightChange: handleWeightChange,
        };
      }
      if (variant === "run_output") {
        return {
          variant,
          result,
          curveStates,
          curveRanges,
          onReset: handleReset,
        };
      }
      return widget.props ?? {};
    },
    [
      curveRanges,
      curveStates,
      handleAddObjective,
      handleRemoveObjective,
      handleReset,
      handleStateChange,
      handleWeightChange,
      objectiveList,
      result,
      weightHintClass,
      weightHintText,
    ],
  );

  /**
   * Apply the authoritative state broadcast from the backend.
   * Called on every ``state_synced`` event.
   */
  const handleStateSynced = useCallback(
    (state: Record<string, unknown> | null) => {
      if (pendingLocalStateSyncAcksRef.current > 0) {
        pendingLocalStateSyncAcksRef.current -= 1;
        return;
      }
      if (state === null) {
        setObjectiveList([]);
        initialSnapshotRef.current = { objectives: [] };
        return;
      }
      const objectives = state.objectives as ObjectiveState[] | undefined;
      if (Array.isArray(objectives)) {
        setObjectiveList(objectives);
        for (const obj of objectives) {
          const pts = backendPointsToRender(obj.curve_points ?? []);
          if (pts.length < 2) continue;
          // A newly added objective has no mounted card yet; its initial
          // render already reflects the synced curve.
          const ref = cardRefs.current[obj.id];
          if (!ref) continue;
          if (obj.curve_type === "ai") {
            ref.resetFromAI(pts, obj.minimum, obj.maximum, obj.ai_curve_type ?? undefined);
          } else {
            ref.reset(pts);
          }
        }
      }
      initialSnapshotRef.current = {
        objectives: Array.isArray(objectives) ? objectives : [],
      };
    },
    [],
  );

  const handleStateSyncRequested = useCallback(() => {
    pushStateUpdate(buildCurrentStatePatch());
  }, [pushStateUpdate, buildCurrentStatePatch]);

  const copilotDock = workspaceLayout === "bottom" || workspaceLayout === "hidden" ? "bottom" : "side";
  const effectiveCopilotOpen = workspaceLayout !== "full";
  const handleCopilotToggle = useCallback(() => {
    setWorkspaceLayout(effectiveCopilotOpen ? "full" : "side");
  }, [effectiveCopilotOpen, setWorkspaceLayout]);

  return (
    <div className={`app-layout workspace-layout-${workspaceLayout}`}>
      <div className={`app-main${effectiveCopilotOpen ? " panel-open" : ""}`}>
        <div className="wrap">
          <WorkspacePanel getWidgetData={getWidgetData} />
        </div>{/* .wrap */}
      </div>{/* .app-main */}

      <CopilotPanel
        ref={copilotRef}
        open={effectiveCopilotOpen}
        dock={copilotDock}
        onToggle={handleCopilotToggle}
        onWorkspaceAction={processWorkspaceActions}
        onStateSyncRequested={handleStateSyncRequested}
        onStateSynced={handleStateSynced}
      />
    </div>
  );
}

