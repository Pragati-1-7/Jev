/* eslint-disable @typescript-eslint/no-explicit-any */
export type Results = any

export async function api<T = any>(path: string, body?: unknown): Promise<T> {
  let res: Response
  try {
    res = await fetch(path, {
      method: body === undefined ? 'GET' : 'POST',
      headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  } catch {
    // The browser could not reach the server at all (stopped, restarting, or wrong port).
    throw new Error(
      'Cannot reach the JEV Lab server. Make sure it is still running (uv run jev-lab, or .\\start.ps1), then try again.',
    )
  }
  if (!res.ok) {
    let detail = res.statusText
    try {
      const j = await res.json()
      detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail ?? j)
    } catch {
      /* not JSON */
    }
    throw new Error(res.status === 429 ? `Too many requests: ${detail}` : `${res.status}: ${detail}`)
  }
  return res.json()
}

export const COND_COLORS: Record<string, string> = {
  vanilla: '#64748b',
  selfgate: '#f5a524',
  jevgate: '#34d399',
  jev_escalate: '#38bdf8',
  oracle: '#a78bfa',
}

export const ACTION_COLORS: Record<string, string> = {
  RETRIEVE: '#38bdf8',
  COMPUTE: '#a78bfa',
  BRANCH: '#f472b6',
  CONTINUE: '#94a3b8',
  STOP: '#34d399',
  ESCALATE: '#fb923c',
}

export const ACTION_DESC: Record<string, string> = {
  RETRIEVE: 'Fetch another passage from the filings',
  COMPUTE: 'Run the calculator on retrieved figures',
  BRANCH: 'Explore two interpretations in parallel, then merge',
  CONTINUE: 'Think more without new information',
  STOP: 'Evidence is sufficient: write the answer',
  ESCALATE: 'Hand the decision to the LLM',
}

export const QTYPE_LABEL: Record<string, string> = {
  factual_retrieval: 'Factual',
  calculation: 'Calculation',
  comparison: 'Comparison',
  multi_document_synthesis: 'Multi-doc synthesis',
  causal_analysis: 'Causal analysis',
}

export const FEATURE_LABEL: Record<string, string> = {
  num_steps_taken: 'Steps taken',
  num_retrievals: 'Retrievals',
  num_computations: 'Computations',
  num_branches: 'Branches',
  evidence_count: 'Evidence count',
  coverage_signal: 'Coverage signal',
  last_retrieval_gain: 'Last retrieval gain',
  distinct_documents_seen: 'Documents seen',
  steps_since_progress: 'Steps since progress',
  context_ktokens: 'Context (k tokens)',
  has_computed: 'Has computed',
  has_branched: 'Has branched',
  question_complexity: 'Question complexity',
  numeric_question: 'Numeric question',
  ambiguity_signal: 'Ambiguity signal',
}

export const fmt = {
  usd: (v: number, d = 4) => `$${v.toFixed(d)}`,
  ms: (v: number) => (v >= 1000 ? `${(v / 1000).toFixed(2)}s` : `${v.toFixed(v < 10 ? 2 : 0)}ms`),
  pct: (v: number, d = 1) => `${(v * 100).toFixed(d)}%`,
  num: (v: number, d = 2) => v.toFixed(d),
  signedPct: (v: number, d = 1) => `${v > 0 ? '+' : ''}${(v * 100).toFixed(d)}%`,
  big: (v: number) =>
    Math.abs(v) >= 1e6 ? `${(v / 1e6).toFixed(1)}M` : Math.abs(v) >= 1e3 ? `${(v / 1e3).toFixed(1)}k` : v.toFixed(0),
  p: (v: number) => `p = ${pval(v)}`,
}

/** p-values: plain to 4 dp, scientific notation below 0.001 (so 2.5e-28, not "<0.0001"). */
export function pval(v: number): string {
  if (!(v > 0)) return '< 1e-300'
  if (v < 1e-3) return v.toExponential(1)
  return v.toFixed(4)
}
