/**
 * Shared types for the IMAP showcase frontend.
 */

export interface OptimizationResult {
  x1: number;
  x2: number;
  objective_1: number;
  objective_2: number;
  preference_1: number;
  preference_2: number;
  imap_score: number;
}

export interface CurveState {
  renderPoints: [number, number][] | null;
}

export interface ObjectiveDescriptor {
  id: string;
  name: string;
}

export interface CurveDescriptor {
  name: string;
  type: string;
  points: [number, number][];
}

export interface GaConfig {
  population_size: number | null;
  generations: number | null;
  mutation_rate: number | null;
}

export interface ObjectiveState {
  id: string;
  name: string;
  weight: number;
  minimum: number;
  maximum: number;
  curve_type: string;
  ai_curve_type: string | null;
  curve_points: { x: number; y: number }[];
}

export const CURVE_MARGIN = { left: 42, top: 8, right: 8, bottom: 24 } as const;
