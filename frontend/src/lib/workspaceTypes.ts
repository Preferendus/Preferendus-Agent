import type { LayoutItem } from "react-grid-layout";

export type WorkspaceLayout = "hidden" | "side" | "bottom" | "full";

export type WidgetType =
  | "graph"
  | "chart"
  | "map"
  | "table"
  | "pdf"
  | "form"
  | "workflow"
  | "document";

export interface WidgetDefinition {
  id: string;
  type: WidgetType;
  title?: string;
  props?: Record<string, unknown>;
  layout: LayoutItem;
  focused?: boolean;
}

export interface WidgetProps {
  width: number;
  height: number;
  data: unknown;
}

export interface SavedWorkspaceLayout {
  name: string;
  widgets: WidgetDefinition[];
}
