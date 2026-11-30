"use client";

import { useEffect, useRef, useState } from "react";
import { useWorkspaceStore } from "@/stores/workspaceStore";

export const GRID_ROW_HEIGHT = 64;
export const GRID_MARGIN = 12;

interface WidgetContainerProps {
  widgetId: string;
  children: (dimensions: { width: number; height: number }) => React.ReactNode;
}

export default function WidgetContainer({ widgetId, children }: WidgetContainerProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const contentRef = useRef<HTMLDivElement | null>(null);
  const [dimensions, setDimensions] = useState({ width: 0, height: 0 });
  const dimensionsRef = useRef(dimensions);
  const updateWidget = useWorkspaceStore((state) => state.updateWidget);

  useEffect(() => {
    const container = containerRef.current;
    const content = contentRef.current;
    const widgetElement = container?.parentElement;
    if (!container || !content || !widgetElement) return;

    const observer = new ResizeObserver(() => {
      const style = getComputedStyle(container);
      const paddingX = parseFloat(style.paddingLeft) + parseFloat(style.paddingRight);
      const paddingY = parseFloat(style.paddingTop) + parseFloat(style.paddingBottom);
      const width = container.clientWidth - paddingX;
      const height = container.clientHeight - paddingY;
      if (dimensionsRef.current.width !== width || dimensionsRef.current.height !== height) {
        const nextDimensions = { width, height };
        dimensionsRef.current = nextDimensions;
        setDimensions(nextDimensions);
      }

      // Header and borders: everything in the widget besides this container.
      const chrome = widgetElement.offsetHeight - container.offsetHeight;
      const needed = chrome + paddingY + content.offsetHeight;
      const rows = Math.max(
        2,
        Math.ceil((needed + GRID_MARGIN) / (GRID_ROW_HEIGHT + GRID_MARGIN)),
      );

      const current = useWorkspaceStore.getState().widgets.find((w) => w.id === widgetId);
      if (!current || current.layout.h === rows) return;
      updateWidget(widgetId, {
        layout: {
          ...current.layout,
          h: rows,
          minH: Math.min(current.layout.minH ?? rows, rows),
        },
      });
    });
    observer.observe(container);
    observer.observe(content);
    return () => observer.disconnect();
  }, [widgetId, updateWidget]);

  return (
    <div className="widget-container" ref={containerRef}>
      <div className="widget-content" ref={contentRef}>
        {children(dimensions)}
      </div>
    </div>
  );
}
