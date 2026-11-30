import type { WidgetDefinition, WidgetType, WorkspaceLayout } from "@/lib/workspaceTypes";
import { useWorkspaceStore } from "@/stores/workspaceStore";

const WIDGET_TYPES = new Set<WidgetType>([
  "graph",
  "chart",
  "map",
  "table",
  "pdf",
  "form",
  "workflow",
  "document",
]);

const WORKSPACE_LAYOUTS = new Set<WorkspaceLayout>(["hidden", "side", "bottom", "full"]);

type WorkspaceAction =
  | { type: "create_graph_widget"; payload?: unknown }
  | { type: "remove_graph_widget"; id?: unknown; widgetId?: unknown; payload?: unknown }
  | { type: "change_layout"; layout: unknown }
  | { type: "focus_widget"; id?: unknown; widgetId?: unknown }
  | { type: "reset_workspace"};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function widgetIdFromAction(action: { id?: unknown; widgetId?: unknown; payload?: unknown }): string | null {
  const payload = isRecord(action.payload) ? action.payload : undefined;
  const id = payload?.id;
  return typeof id === "string" && id.trim() ? id : null;
}

function coerceWidget(value: unknown): WidgetDefinition | null {
  if (!isRecord(value)) return null;
  const id = typeof value.id === "string" && value.id.trim() ? value.id : null;
  const rawType = value.type ?? value.widgetType;
  const type = typeof rawType === "string" && WIDGET_TYPES.has(rawType as WidgetType)
    ? (rawType as WidgetType)
    : null;
  if (!id || !type) return null;

  const layout = isRecord(value.layout)
    ? value.layout
    : { x: 0, y: Infinity, w: 4, h: 4, minW: 2, minH: 2 };

  return {
    id,
    type,
    title: typeof value.title === "string" ? value.title : undefined,
    props: isRecord(value.props) ? value.props : {},
    layout: {
      i: id,
      x: typeof layout.x === "number" ? layout.x : 0,
      y: typeof layout.y === "number" ? layout.y : Infinity,
      w: typeof layout.w === "number" ? layout.w : 4,
      h: typeof layout.h === "number" ? layout.h : 4,
      minW: typeof layout.minW === "number" ? layout.minW : 2,
      minH: typeof layout.minH === "number" ? layout.minH : 2,
    },
  };
}

function normalizeAction(action: unknown): WorkspaceAction | null {
  if (!isRecord(action) || typeof action.type !== "string") return null;
  const type = action.type.toLowerCase();
  switch (type) {
    case "create_graph_widget":
    case "remove_graph_widget":
    case "change_layout":
    case "focus_widget":
    case "reset_workspace":
      return { ...action, type } as WorkspaceAction;
    default:
      return null;
  }
}

export function processWorkspaceAction(action: unknown): boolean {
  const workspaceAction = normalizeAction(action);
  if (!workspaceAction) return false;

  const store = useWorkspaceStore.getState();
  switch (workspaceAction.type) {
    case "create_graph_widget": {
      if (!isRecord(workspaceAction.payload)) return false;
      const graph = workspaceAction.payload;
      const id = typeof graph.id === "string" && graph.id.trim() ? graph.id : null;
      if (!id) return false;
      const nextY = store.widgets.length * 7;
      const widget: WidgetDefinition = {
        id,
        type: "graph",
        title: typeof graph.title === "string" ? graph.title : "Graph",
        props: graph,
        layout: {
          i: id,
          x: 0,
          y: nextY,
          w: 4,
          h: 6,
          minW: 4,
          minH: 6,
        },
      };
      if (store.widgets.some((existing) => existing.id === id)) {
        store.replaceWidget(id, widget);
      } else {
        store.addWidget(widget);
      }
      return true;
    }
    case "remove_graph_widget": {
      const id = widgetIdFromAction(workspaceAction);
      if (!id) return false;
      store.removeWidget(id);
      return true;
    }
    case "change_layout": {
      if (typeof workspaceAction.layout !== "string") return false;
      if (!WORKSPACE_LAYOUTS.has(workspaceAction.layout as WorkspaceLayout)) return false;
      store.setLayout(workspaceAction.layout as WorkspaceLayout);
      return true;
    }
    case "focus_widget": {
      const id = widgetIdFromAction(workspaceAction);
      store.focusWidget(id);
      return true;
    }
    case "reset_workspace": {
      store.resetWorkspace()
      return true;
    }
  }
}

export function processWorkspaceActions(payload: unknown): boolean {
  if (isRecord(payload) && Array.isArray(payload.actions)) {
    return payload.actions.map(processWorkspaceAction).some(Boolean);
  }
  return processWorkspaceAction(payload);
}
