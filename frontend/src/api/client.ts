import type {
  AuditHistoryResponse,
  BenchmarkReport,
  CausalNode,
  CounterfactualSimResult,
  ScenarioSummary,
  TwinAnalysisPayload,
} from '../types/causaltwin';

const API_BASE =
  import.meta.env.VITE_API_BASE ||
  (typeof window !== 'undefined' &&
  (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1')
    ? 'http://127.0.0.1:8000/api/v1'
    : '/api/v1');

export class ApiClientError extends Error {
  readonly status: number;

  constructor(message: string, status = 0) {
    super(message);
    this.name = 'ApiClientError';
    this.status = status;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      headers: {
        'Content-Type': 'application/json',
        ...(init?.headers || {}),
      },
      ...init,
    });
  } catch (err) {
    if ((err as Error)?.name === 'AbortError') {
      throw err;
    }
    throw new ApiClientError(
      'String is tangled. Control desk lost wire connection to backend.',
      0
    );
  }

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: unknown };
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore non-json error body
    }
    throw new ApiClientError(detail, res.status);
  }

  return (await res.json()) as Promise<T>;
}

export interface TimedWhatIfResponse {
  result: CounterfactualSimResult;
  latencyMs: number;
}

export const apiClient = {
  getHealth: (signal?: AbortSignal) =>
    requestJson<{
      status: string;
      service: string;
      version: string;
      active_twins: string[];
      llm_enrichment_configured: boolean;
      benchmark_cached: boolean;
    }>('/health', { signal }),

  listScenarios: (signal?: AbortSignal) =>
    requestJson<ScenarioSummary[]>('/scenarios', { signal }),

  analyzeScenario: (
    scenarioId: string,
    forceReset = false,
    horizon = 20,
    signal?: AbortSignal
  ) =>
    requestJson<TwinAnalysisPayload>(`/analyze/${encodeURIComponent(scenarioId)}`, {
      method: 'POST',
      body: JSON.stringify({ force_reset: forceReset, horizon, target_risk: 0.045 }),
      signal,
    }),

  simulateDoTimed: async (
    scenarioId: string,
    interventions: Record<string, number>,
    horizon = 20,
    signal?: AbortSignal
  ): Promise<TimedWhatIfResponse> => {
    const t0 = performance.now();
    const result = await requestJson<CounterfactualSimResult>('/simulate-do', {
      method: 'POST',
      body: JSON.stringify({ scenario_id: scenarioId, interventions, horizon }),
      signal,
    });
    const latencyMs = Number((performance.now() - t0).toFixed(1));
    // Required performance measurement logging in dev console
    console.info(
      `[CausalTwin /whatif] scenario=${scenarioId} keys=${Object.keys(interventions).join(',') || 'baseline'} rtt=${latencyMs}ms`
    );
    return { result, latencyMs };
  },

  streamStep: (
    scenarioId: string,
    nTicks = 4,
    applyInterventions?: Record<string, number>,
    signal?: AbortSignal
  ) =>
    requestJson<TwinAnalysisPayload>(`/stream-step/${encodeURIComponent(scenarioId)}`, {
      method: 'POST',
      body: JSON.stringify({
        n_ticks: nTicks,
        apply_interventions: applyInterventions || null,
      }),
      signal,
    }),

  ingestCustomCsv: (
    payload: {
      csv_text: string;
      name: string;
      domain: string;
      target_var?: string;
      controllable_vars?: string[];
    },
    signal?: AbortSignal
  ) =>
    requestJson<TwinAnalysisPayload>('/ingest-custom', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  getBenchmarks: (refresh = false, signal?: AbortSignal) =>
    requestJson<BenchmarkReport>(`/benchmarks?refresh=${refresh}`, { signal }),

  downloadBenchmarkMarkdown: async (): Promise<string> => {
    const res = await fetch(`${API_BASE}/benchmarks/report.md`);
    if (!res.ok) {
      throw new ApiClientError(`Report download failed (${res.status})`, res.status);
    }
    return res.text();
  },

  getAuditHistory: (signal?: AbortSignal) =>
    requestJson<AuditHistoryResponse>('/audit-history', { signal }),
};

/**
 * Deterministic PRNG (Mulberry32) used ONLY when crafting a repeatable sensor-noise
 * fault trace to send to the backend's /ingest-custom discovery engine.
 */
function seededNoise(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Converts a slice of real backend `telemetry_window` rows into CSV for live
 * windowed discovery or sensor-sabotage re-discovery on the backend (`POST /ingest-custom`).
 */
export function serializeTelemetrySliceToCsv(options: {
  rows: Array<Record<string, number | string>>;
  nodes: CausalNode[];
  sabotage?: { variable: string; mode: 'kill' | 'noise' };
}): string {
  const { rows, nodes, sabotage } = options;
  const cols = nodes.map((n) => n.id);
  const header = ['timestamp', ...cols].join(',');
  const rand = seededNoise(90210);

  // Compute empirical std for noise sabotage if requested
  let targetStd = 1;
  let stuckVal = 0;
  if (sabotage) {
    const vals = rows.map((r) => Number(r[sabotage.variable] ?? 0));
    const mean = vals.reduce((acc, v) => acc + v, 0) / Math.max(1, vals.length);
    const variance =
      vals.reduce((acc, v) => acc + (v - mean) ** 2, 0) / Math.max(1, vals.length);
    targetStd = Math.sqrt(variance) || 1;
    stuckVal = vals[0] ?? mean;
  }

  const lines = rows.map((row, idx) => {
    const ts = String(row.timestamp || `2026-12-02T08:00:${String(idx % 60).padStart(2, '0')}Z`);
    const values = cols.map((col) => {
      const raw = Number(row[col] ?? 0);
      if (sabotage && col === sabotage.variable) {
        if (sabotage.mode === 'kill') {
          // Stuck dead transducer (tiny quantization step prevents 0-variance singular division)
          return (stuckVal + (idx % 2 === 0 ? 0.0001 : -0.0001)).toFixed(4);
        }
        // Heavy 2.8x sigma zero-mean Gaussian-like static via Box-Muller
        const u1 = Math.max(1e-6, rand());
        const u2 = rand();
        const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
        return (raw + z * targetStd * 2.8).toFixed(4);
      }
      return raw.toFixed(4);
    });
    return [ts, ...values].join(',');
  });

  return [header, ...lines].join('\n');
}
