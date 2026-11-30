"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ResponsiveGridLayout, type ResponsiveLayouts } from "react-grid-layout";
import { useWorkspaceStore } from "@/stores/workspaceStore";
import type { WidgetDefinition } from "@/lib/workspaceTypes";
import WidgetContainer, {
  GRID_MARGIN,
  GRID_ROW_HEIGHT,
} from "@/components/workspace/WidgetContainer";
import { widgetRegistry } from "@/components/workspace/widgetRegistry";

interface WorkspacePanelProps {
  getWidgetData: (widget: WidgetDefinition) => unknown;
}

export default function WorkspacePanel({ getWidgetData }: WorkspacePanelProps) {
  const gridWrapRef = useRef<HTMLDivElement | null>(null);
  const [gridWidth, setGridWidth] = useState(1);
  const workspaceLayout = useWorkspaceStore((state) => state.layout);
  const widgets = useWorkspaceStore((state) => state.widgets);

  useEffect(() => {
    if (workspaceLayout === "hidden") return;
    const element = gridWrapRef.current;
    if (!element) return;

    const observer = new ResizeObserver(([entry]) => {
      setGridWidth(Math.max(1, entry.contentRect.width));
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, [workspaceLayout]);

  
  const layouts: ResponsiveLayouts = {
    lg: widgets.map((widget) => widget.layout),
    md: widgets.map((widget) => ({ ...widget.layout, w: Math.min(widget.layout.w, 6) })),
    sm: widgets.map((widget) => ({ ...widget.layout, x: 0, w: 6 })),
  };
  if (workspaceLayout === "hidden") return null;
  
  return (
    <section className="workspace-shell" aria-label="AI controlled workspace">
      <div className="workspace-grid-wrap" ref={gridWrapRef}>
        <ResponsiveGridLayout
          className="workspace-grid"
          width={gridWidth}
          layouts={layouts}
          breakpoints={{ lg: 1100, md: 760, sm: 0 }}
          cols={{ lg: 12, md: 6, sm: 6 }}
          rowHeight={GRID_ROW_HEIGHT}
          margin={[GRID_MARGIN, GRID_MARGIN]}
          containerPadding={[0, 0]}
          dragConfig={{ enabled: true }}
          resizeConfig={{ enabled: false }}
          // onLayoutChange={(layout) => useWorkspaceStore.getState().setGridLayout(layout)}
        >
          {widgets.map((widget) => {
            const Component = widgetRegistry[widget.type];
            return (
              <article
                key={widget.id}
                className={`workspace-widget${widget.focused ? " focused" : ""}`}
                data-widget-id={widget.id}
              >
                <header className="workspace-widget-header">
                  <h3>{widget.title ?? widget.type}</h3>
                </header>
                <WidgetContainer widgetId={widget.id}>
                  {({ width, height }) => (
                    <Component width={width} height={height} data={getWidgetData(widget)} />
                  )}
                </WidgetContainer>
              </article>
            );
          })}
        </ResponsiveGridLayout>
      </div>
    </section>
  );
}
