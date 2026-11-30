/**
 * Canvas drawing utilities – ported from the original Flask template.
 */

import { CURVE_MARGIN } from "./types";

export interface PlotSize {
  width: number;
  height: number;
}

export function curvePlotSize(canvas: HTMLCanvasElement): PlotSize {
  return {
    width: canvas.width - CURVE_MARGIN.left - CURVE_MARGIN.right,
    height: canvas.height - CURVE_MARGIN.top - CURVE_MARGIN.bottom,
  };
}

export function curvePixelPoint(
  canvas: HTMLCanvasElement,
  point: [number, number],
  xMin: number,
  xMax: number,
): [number, number] {
  const size = curvePlotSize(canvas);
  return [
    CURVE_MARGIN.left + ((point[0] - xMin) / (xMax - xMin)) * size.width,
    CURVE_MARGIN.top + (1 - point[1] / 100) * size.height,
  ];
}

export function drawCurveBackground(
  canvas: HTMLCanvasElement,
  xMin: number,
  xMax: number,
) {
  const context = canvas.getContext("2d");
  if (!context) return;
  const size = curvePlotSize(canvas);
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = "#f4f8fa";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = "#ffffff";
  context.fillRect(CURVE_MARGIN.left, CURVE_MARGIN.top, size.width, size.height);
  context.strokeStyle = "#d7e0e5";
  for (const fraction of [0.25, 0.5, 0.75]) {
    context.beginPath();
    context.moveTo(
      CURVE_MARGIN.left,
      CURVE_MARGIN.top + fraction * size.height,
    );
    context.lineTo(
      CURVE_MARGIN.left + size.width,
      CURVE_MARGIN.top + fraction * size.height,
    );
    context.moveTo(
      CURVE_MARGIN.left + fraction * size.width,
      CURVE_MARGIN.top,
    );
    context.lineTo(
      CURVE_MARGIN.left + fraction * size.width,
      CURVE_MARGIN.top + size.height,
    );
    context.stroke();
  }
  context.strokeStyle = "#90a7b5";
  context.strokeRect(CURVE_MARGIN.left, CURVE_MARGIN.top, size.width, size.height);
  context.fillStyle = "#4f6b79";
  context.font = "10px Segoe UI";
  context.textAlign = "right";
  context.textBaseline = "middle";
  for (const value of [100, 75, 50, 25, 0]) {
    context.fillText(
      String(value),
      CURVE_MARGIN.left - 5,
      CURVE_MARGIN.top + (1 - value / 100) * size.height,
    );
  }
  context.textBaseline = "top";
  context.textAlign = "left";
  context.fillText(
    String(xMin),
    CURVE_MARGIN.left,
    CURVE_MARGIN.top + size.height + 5,
  );
  context.textAlign = "center";
  context.fillText(
    String(Number(((xMin + xMax) / 2).toFixed(3))),
    CURVE_MARGIN.left + size.width / 2,
    CURVE_MARGIN.top + size.height + 5,
  );
  context.textAlign = "right";
  context.fillText(
    String(xMax),
    CURVE_MARGIN.left + size.width,
    CURVE_MARGIN.top + size.height + 5,
  );
}

export function drawCurveLine(
  context: CanvasRenderingContext2D,
  points: [number, number][],
  color: string,
) {
  if (!points.length) return;
  context.beginPath();
  context.strokeStyle = color;
  context.lineWidth = 2.5;
  context.lineCap = "round";
  context.lineJoin = "round";
  points.forEach((point, index) =>
    index
      ? context.lineTo(point[0], point[1])
      : context.moveTo(point[0], point[1]),
  );
  context.stroke();
}

export function sampleRange(min: number, max: number, count = 300): number[] {
  return Array.from(
    { length: count },
    (_, index) => min + ((max - min) * index) / (count - 1),
  );
}

export function presetValue(
  type: string,
  x: number,
  lower: number,
  mode: number,
  upper: number,
): number {
  if (x < lower || x > upper) return 0;
  if (type === "linear") {
    if (mode <= lower) return (100 * (upper - x)) / (upper - lower);
    if (mode >= upper) return (100 * (x - lower)) / (upper - lower);
    return x <= mode
      ? (100 * (x - lower)) / (mode - lower)
      : (100 * (upper - x)) / (upper - mode);
  }
  if (type === "parabolic")
    return Math.max(
      0,
      100 *
        (1 -
          Math.pow(
            (x - mode) / Math.max(mode - lower, upper - mode),
            2,
          )),
    );
  if (type === "normal")
    return (
      100 *
      Math.exp(
        -0.5 *
          Math.pow((x - mode) / Math.max((upper - lower) / 6, 0.001), 2),
      )
    );
  if (type === "exponential")
    return x <= mode
      ? 100 *
          (1 -
            Math.exp(
              (-5 * (x - lower)) / Math.max(mode - lower, 0.001),
            ))
      : 100 *
          Math.exp(
            (-5 * (x - mode)) / Math.max(upper - mode, 0.001),
          );
  // beta_pert
  const t = (x - lower) / (upper - lower);
  const alpha = 1 + (4 * (mode - lower)) / (upper - lower);
  const beta = 1 + (4 * (upper - mode)) / (upper - lower);
  return (
    Math.pow(Math.max(t, 0.0001), alpha - 1) *
    Math.pow(Math.max(1 - t, 0.0001), beta - 1)
  );
}

export function drawResultLabel(
  canvas: HTMLCanvasElement,
  context: CanvasRenderingContext2D,
  text: string,
  preferredX: number,
  preferredY: number,
  align: "left" | "right" = "left",
) {
  const padding = 4;
  const height = 18;
  const size = curvePlotSize(canvas);
  context.save();
  context.font = "600 10px Segoe UI";
  const width = context.measureText(text).width + 2 * padding;
  let x = align === "right" ? preferredX - width : preferredX;
  x = Math.max(
    CURVE_MARGIN.left + 2,
    Math.min(x, canvas.width - CURVE_MARGIN.right - width - 2),
  );
  const y = Math.max(
    CURVE_MARGIN.top + 2,
    Math.min(preferredY, CURVE_MARGIN.top + size.height - height - 2),
  );
  context.fillStyle = "#fff7ed";
  context.strokeStyle = "#d05237";
  context.lineWidth = 1;
  context.fillRect(x, y, width, height);
  context.strokeRect(x, y, width, height);
  context.fillStyle = "#6f2c1c";
  context.textAlign = "left";
  context.textBaseline = "middle";
  context.fillText(text, x + padding, y + height / 2);
  context.restore();
}

export function drawResultMarker(
  canvas: HTMLCanvasElement,
  objectiveValue: number,
  preferenceValue: number,
  xMin: number,
  xMax: number,
): { inRange: boolean; markerText: string } {
  const context = canvas.getContext("2d");
  if (!context) return { inRange: false, markerText: "" };
  const size = curvePlotSize(canvas);
  const inRange = objectiveValue >= xMin && objectiveValue <= xMax;
  const preference = inRange
    ? Math.max(0, Math.min(100, preferenceValue))
    : 0;
  const markerText = `O = ${objectiveValue.toFixed(3)} | P = ${preference.toFixed(3)}`;

  context.save();
  context.strokeStyle = "#d05237";
  context.fillStyle = "#d05237";
  context.lineWidth = 1.5;

  if (inRange) {
    const [x, y] = curvePixelPoint(canvas, [objectiveValue, preference], xMin, xMax);
    context.setLineDash([4, 4]);
    context.beginPath();
    context.moveTo(x, CURVE_MARGIN.top + size.height);
    context.lineTo(x, y);
    context.moveTo(CURVE_MARGIN.left, y);
    context.lineTo(x, y);
    context.stroke();
    context.setLineDash([]);
    context.beginPath();
    context.arc(x, y, 5, 0, 2 * Math.PI);
    context.fill();
    context.restore();
    drawResultLabel(canvas, context, markerText, x + 8, y - 22);
    return { inRange, markerText };
  }

  const direction = objectiveValue < xMin ? -1 : 1;
  const edgeX =
    direction < 0 ? CURVE_MARGIN.left : CURVE_MARGIN.left + size.width;
  const y = CURVE_MARGIN.top + size.height - 7;
  context.beginPath();
  context.moveTo(edgeX - direction * 18, y);
  context.lineTo(edgeX, y);
  context.stroke();
  context.beginPath();
  context.moveTo(edgeX, y);
  context.lineTo(edgeX - direction * 8, y - 5);
  context.lineTo(edgeX - direction * 8, y + 5);
  context.closePath();
  context.fill();
  context.restore();
  const boundary = direction < 0 ? "below range" : "above range";
  drawResultLabel(
    canvas,
    context,
    `${markerText} (${boundary})`,
    edgeX + (direction < 0 ? 4 : -4),
    y - 24,
    direction < 0 ? "left" : "right",
  );
  return { inRange, markerText };
}
