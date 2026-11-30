import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { Layout } from "react-grid-layout";
import type {
  SavedWorkspaceLayout,
  WidgetDefinition,
  WorkspaceLayout,
} from "@/lib/workspaceTypes";

function normalizeWidget(widget: WidgetDefinition): WidgetDefinition {
  return {
    ...widget,
    layout: {
      ...widget.layout,
      i: widget.id,
    },
  };
}

export interface WorkspaceState {
  layout: WorkspaceLayout;
  widgets: WidgetDefinition[];
  savedLayouts: Record<string, SavedWorkspaceLayout>;
  focusedWidgetId: string | null;
  addWidget: (widget: WidgetDefinition) => void;
  updateWidget: (id: string, changes: Partial<WidgetDefinition>) => void;
  removeWidget: (id: string) => void;
  replaceWidget: (id: string, widget: WidgetDefinition) => void;
  focusWidget: (id: string | null) => void;
  setLayout: (layout: WorkspaceLayout) => void;
  setGridLayout: (layout: Layout) => void;
  saveLayout: (name: string) => void;
  loadLayout: (name: string) => void;
  resetWorkspace: () => void;
}

export const useWorkspaceStore = create<WorkspaceState>()(
  persist(
    (set, get) => ({
      layout: "hidden",
      widgets: [],
      savedLayouts: {},
      focusedWidgetId: null,
      addWidget(widget) {
        set((state) => {
          if (state.widgets.some((existing) => existing.id === widget.id)) return state;
          return {
            widgets: [...state.widgets, normalizeWidget(widget)],
            layout: state.layout === "hidden" ? "side" : state.layout
          };
        });
      },
      updateWidget(id, changes) {
        set((state) => ({
          widgets: state.widgets.map((widget) =>
            widget.id === id
              ? normalizeWidget({
                  ...widget,
                  ...changes,
                  props: { ...widget.props, ...changes.props },
                  layout: { ...widget.layout, ...changes.layout, i: id },
                })
              : widget,
          ),
        }));
      },
      removeWidget(id) {
        set((state) => {
          const new_widget_state = state.widgets.filter((widget) => widget.id !== id);
          return {
            widgets: new_widget_state,
            layout: new_widget_state.length === 0 ? "hidden" : state.layout,
            focusedWidgetId: state.focusedWidgetId === id ? null : state.focusedWidgetId
          }
        });
      },
      replaceWidget(id, widget) {
        set((state) => ({
          widgets: state.widgets.map((existing) =>
            existing.id === id ? normalizeWidget(widget) : existing,
          ),
          layout: state.layout === "hidden" ? "side" : state.layout,
          focusedWidgetId: state.focusedWidgetId === id ? widget.id : state.focusedWidgetId,
        }));
      },
      focusWidget(id) {
        set((state) => ({
          focusedWidgetId: id,
          widgets: state.widgets.map((widget) => ({
            ...widget,
            focused: widget.id === id,
          })),
        }));
      },
      setLayout(layout) {
        set({ layout });
      },
      setGridLayout(layout) {
        set((state) => {
          let changed = false;
          const widgets = state.widgets.map((widget) => {
            const nextLayout = layout.find((item) => item.i === widget.id);
            if (
              !nextLayout ||
              (widget.layout.x === nextLayout.x &&
                widget.layout.y === nextLayout.y &&
                widget.layout.w === nextLayout.w &&
                widget.layout.h === nextLayout.h)
            ) {
              return widget;
            }
            changed = true;
            return { ...widget, layout: { ...widget.layout, ...nextLayout } };
          });
          return changed ? { widgets } : state;
        });
      },
      saveLayout(name) {
        const trimmedName = name.trim();
        if (!trimmedName) return;
        const widgets = get().widgets;
        set((state) => ({
          savedLayouts: {
            ...state.savedLayouts,
            [trimmedName]: { name: trimmedName, widgets },
          },
        }));
      },
      loadLayout(name) {
        const saved = get().savedLayouts[name];
        if (!saved) return;
        set({ widgets: saved.widgets.map(normalizeWidget) });
      },
      resetWorkspace() {
        set({ widgets: [], layout: "hidden", focusedWidgetId: null, savedLayouts: {} });
      },
    }),
    {
      name: "pfm-ai-workspace",
      partialize: (state) => ({
        layout: state.layout,
        widgets: state.widgets,
        savedLayouts: state.savedLayouts,
        focusedWidgetId: state.focusedWidgetId,
      }),
    },
  ),
);
