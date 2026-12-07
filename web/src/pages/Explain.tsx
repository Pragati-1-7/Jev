import clsx from 'clsx'
import { motion } from 'framer-motion'
import { Wand2 } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { useLab } from '../App'
import { Badge, Card, CardHeader, ChartTooltip, Explainer, Legend, PageHeader, ProbBar, Segmented, Spinner } from '../components/ui'
import { ACTION_COLORS, ACTION_DESC, api, FEATURE_LABEL, fmt } from '../lib/lib'

const RANGES: Record<string, [number, number, number]> = {
  num_steps_taken: [0, 14, 1],
  num_retrievals: [0, 10, 1],
  num_computations: [0, 5, 1],
  num_branches: [0, 3, 1],
  evidence_count: [0, 12, 1],
  coverage_signal: [0, 1, 0.01],
  last_retrieval_gain: [0, 1, 1],
  distinct_documents_seen: [0, 4, 1],
  steps_since_progress: [0, 10, 1],
  context_ktokens: [0.9, 8, 0.05],
  has_computed: [0, 1, 1],
  has_branched: [0, 1, 1],
  question_complexity: [0.5, 5, 0.05],
  numeric_question: [0, 1, 1],
  ambiguity_signal: [0, 1, 0.01],
}

const PRESETS: Record<string, Record<string, number>> = {
  'Fresh hard question': {
    num_steps_taken: 0, num_retrievals: 0, num_computations: 0, num_branches: 0, evidence_count: 0, coverage_signal: 0,
    last_retrieval_gain: 0, distinct_documents_seen: 0, steps_since_progress: 0, context_ktokens: 0.9, has_computed: 0,
    has_branched: 0, question_complexity: 3.4, numeric_question: 0, ambiguity_signal: 0.7,
  },
  'Numbers in hand, not computed': {
    num_steps_taken: 3, num_retrievals: 3, num_computations: 0, num_branches: 0, evidence_count: 3, coverage_signal: 0.97,
    last_retrieval_gain: 1, distinct_documents_seen: 2, steps_since_progress: 0, context_ktokens: 2.55, has_computed: 0,
    has_branched: 0, question_complexity: 2, numeric_question: 1, ambiguity_signal: 0.1,
  },
  'Evidence complete': {
    num_steps_taken: 4, num_retrievals: 3, num_computations: 1, num_branches: 0, evidence_count: 3, coverage_signal: 1,
    last_retrieval_gain: 1, distinct_documents_seen: 2, steps_since_progress: 0, context_ktokens: 2.55, has_computed: 1,
    has_branched: 0, question_complexity: 2, numeric_question: 1, ambiguity_signal: 0.1,
  },
  'Stuck: retrievals failing': {
    num_steps_taken: 7, num_retrievals: 6, num_computations: 0, num_branches: 0, evidence_count: 6, coverage_signal: 0.45,
    last_retrieval_gain: 0, distinct_documents_seen: 3, steps_since_progress: 4, context_ktokens: 4.2, has_computed: 0,
    has_branched: 0, question_complexity: 3, numeric_question: 0, ambiguity_signal: 0.6,
  },
}

export default function Explain() {
  const { results: r } = useLab()
  const ex = r.explainability
  return (
    <div>
      <PageHeader eyebrow="Glass-box control" title="Every decision JEV makes can be explained.">
        Gradient-boosted trees admit exact Shapley values (TreeSHAP), so each action can be decomposed into per-feature contributions: no
        surrogate model, no approximation. That is something an LLM's "I think I should retrieve more" can never offer.
      </PageHeader>

      <WhatIf />

      <div className="mt-6 grid gap-6 xl:grid-cols-[1fr_1.2fr]">
        <Importance />
        <PolicyMaps maps={ex.policy_maps} />
      </div>
    </div>
  )
}

function Importance() {
  const { results: r } = useLab()
  const ex = r.explainability
  const [cls, setCls] = useState<string>('overall')
  const src = cls === 'overall' ? ex.importance.overall : ex.importance.per_class[cls]
  const data = Object.entries(src)
    .map(([f, v]) => ({ f: FEATURE_LABEL[f], key: f, v: v as number }))
    .sort((a, b) => b.v - a.v)
  const classes = Object.keys(ex.importance.per_class)
  return (
    <Card>
      <CardHeader
        title="Global feature importance"
        subtitle="Mean |SHAP| over every test decision. Which signals does JEV actually use?"
      />
      <div className="mb-3">
        <Segmented
          value={cls}
          onChange={setCls}
          options={[{ value: 'overall', label: 'All' }, ...classes.map((c) => ({ value: c, label: c.slice(0, 1) + c.slice(1).toLowerCase() }))]}
        />
      </div>
      <div className="h-[420px]">
        <ResponsiveContainer>
          <BarChart data={data} layout="vertical" margin={{ left: 4, right: 16 }}>
            <XAxis type="number" hide />
            <YAxis type="category" dataKey="f" width={140} tickLine={false} axisLine={false} interval={0} />
            <Tooltip content={<ChartTooltip formatter={(v: number) => v.toFixed(4)} />} />
            <Bar dataKey="v" name="mean |SHAP|" radius={[0, 6, 6, 0]} barSize={15} fill={cls === 'overall' ? '#34d399' : ACTION_COLORS[cls]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <Explainer>
        The cheap verifier's <b>coverage signal</b> and the question priors dominate. JEV mainly learns "do I have enough evidence for this
        kind of question?", which is exactly the judgement an adaptive agent needs.
      </Explainer>
    </Card>
  )
}

function PolicyMaps({ maps }: { maps: any[] }) {
  const [i, setI] = useState(0)
  const m = maps[i]
  const grid = useMemo(() => {
    const g: Record<string, any> = {}
    m.cells.forEach((c: any) => (g[`${c.steps}|${c.coverage}`] = c))
    return g
  }, [m])
  const [hover, setHover] = useState<any>(null)
  const actions = Array.from(new Set(m.cells.map((c: any) => c.action))) as string[]
  return (
    <Card>
      <CardHeader
        title="Learned policy map"
        subtitle="JEV's chosen action across the state space. Opacity shows confidence. The decision boundaries are learned, not hand-written."
      />
      <div className="mb-4 flex flex-wrap gap-2">
        {maps.map((mm, k) => (
          <button
            key={mm.name}
            onClick={() => setI(k)}
            className={clsx(
              'rounded-lg border px-2.5 py-1 text-[11.5px]',
              k === i ? 'border-jev/40 bg-jev/10 text-white' : 'border-white/10 text-white/50 hover:text-white/80',
            )}
          >
            {mm.name}
          </button>
        ))}
      </div>
      <div className="flex gap-3">
        <div className="flex flex-col justify-between py-1 text-right text-[10px] text-white/35">
          <span>12</span>
          <span className="-rotate-90 whitespace-nowrap">steps taken</span>
          <span>0</span>
        </div>
        <div className="flex-1">
          <div className="grid gap-[2px]" style={{ gridTemplateColumns: `repeat(${m.x.length}, minmax(0, 1fr))` }}>
            {[...m.y].reverse().map((y: number) =>
              m.x.map((x: number) => {
                const c = grid[`${y}|${x}`]
                return (
                  <div
                    key={`${y}-${x}`}
                    onMouseEnter={() => setHover(c)}
                    onMouseLeave={() => setHover(null)}
                    className="aspect-square rounded-[3px] transition-transform hover:scale-125"
                    style={{ background: ACTION_COLORS[c.action], opacity: 0.25 + 0.75 * c.confidence }}
                  />
                )
              }),
            )}
          </div>
          <div className="mt-1.5 flex justify-between text-[10px] text-white/35">
            <span>coverage 0%</span>
            <span>coverage signal →</span>
            <span>100%</span>
          </div>
        </div>
      </div>
      <div className="mt-3 flex min-h-[22px] flex-wrap items-center justify-between gap-2">
        <Legend items={actions.map((a) => ({ label: a, color: ACTION_COLORS[a] }))} />
        {hover && (
          <span className="text-[11.5px] text-white/60">
            {hover.steps} steps · {fmt.pct(hover.coverage, 0)} coverage →{' '}
            <b style={{ color: ACTION_COLORS[hover.action] }}>{hover.action}</b> ({fmt.pct(hover.confidence, 0)})
          </span>
        )}
      </div>
    </Card>
  )
}

function WhatIf() {
  const { results: r } = useLab()
  const features: string[] = r.explainability.features
  const [state, setState] = useState<Record<string, number>>(PRESETS['Fresh hard question'])
  const [pred, setPred] = useState<any>(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    const t = setTimeout(() => {
      setLoading(true)
      api('/api/predict', { features: state })
        .then(setPred)
        .finally(() => setLoading(false))
    }, 120)
    return () => clearTimeout(t)
  }, [state])

  const expl = pred?.explanations?.[pred.action] ?? []
  const maxAbs = Math.max(...expl.map((e: any) => Math.abs(e.contribution)), 0.01)

  return (
    <Card className="relative overflow-hidden">
      <div className="pointer-events-none absolute -left-20 -top-20 h-60 w-60 rounded-full bg-jev/10 blur-3xl" />
      <CardHeader
        icon={<Wand2 size={14} />}
        title="What-If playground"
        subtitle="Drag any state feature and watch the real JEV model re-decide, with its explanation, in under a millisecond."
        right={
          <div className="flex flex-wrap gap-1.5">
            {Object.keys(PRESETS).map((p) => (
              <button
                key={p}
                onClick={() => setState(PRESETS[p])}
                className="rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-1 text-[11px] text-white/60 hover:text-white"
              >
                {p}
              </button>
            ))}
          </div>
        }
      />
      <div className="relative grid gap-8 lg:grid-cols-[1.25fr_1fr]">
        <div className="grid gap-x-6 gap-y-3 sm:grid-cols-2">
          {features.map((f) => {
            const [lo, hi, step] = RANGES[f]
            const isBool = step === 1 && hi === 1
            return (
              <div key={f}>
                <div className="mb-1 flex justify-between text-[11.5px]">
                  <span className="text-white/55" title={r.explainability.descriptions[f]}>
                    {FEATURE_LABEL[f]}
                  </span>
                  <span className="font-mono text-white/85">{isBool ? (state[f] ? 'yes' : 'no') : Number.isInteger(step) ? state[f] : state[f].toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={lo}
                  max={hi}
                  step={step}
                  value={state[f]}
                  onChange={(e) => setState({ ...state, [f]: +e.target.value })}
                  className="w-full"
                />
              </div>
            )
          })}
        </div>
        <div>
          <div className="mb-4 rounded-2xl border border-white/10 bg-ink-850 p-5">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-medium uppercase tracking-wider text-white/40">JEV decides</span>
              {loading ? <Spinner /> : pred && <Badge>{fmt.ms(pred.latency_ms)}</Badge>}
            </div>
            {pred && (
              <motion.div key={pred.action} initial={{ scale: 0.92, opacity: 0 }} animate={{ scale: 1, opacity: 1 }}>
                <div className="mt-2 font-mono text-[34px] font-bold tracking-tight" style={{ color: ACTION_COLORS[pred.action] }}>
                  {pred.action}
                </div>
                <div className="text-[12px] text-white/50">
                  {ACTION_DESC[pred.action]} · confidence {fmt.pct(pred.confidence)}
                </div>
              </motion.div>
            )}
            <div className="mt-4 space-y-1.5">
              {pred &&
                Object.entries(pred.probs as Record<string, number>)
                  .sort((a, b) => b[1] - a[1])
                  .map(([a, p]) => <ProbBar key={a} label={a} value={p} color={ACTION_COLORS[a]} highlight={a === pred.action} />)}
            </div>
          </div>
          <div className="text-[11px] font-medium uppercase tracking-wider text-white/40">Top reasons (TreeSHAP)</div>
          <div className="mt-2 space-y-1.5">
            {expl.slice(0, 7).map((e: any) => (
              <div key={e.feature} className="grid grid-cols-[130px_1fr_48px] items-center gap-2 text-[11.5px]">
                <span className="truncate text-white/55">{FEATURE_LABEL[e.feature]}</span>
                <div className="relative h-3.5">
                  <div className="absolute inset-y-0 left-1/2 w-px bg-white/15" />
                  <motion.div
                    animate={{ width: `${(Math.abs(e.contribution) / maxAbs) * 50}%` }}
                    className="absolute inset-y-0.5 rounded"
                    style={{
                      background: e.contribution >= 0 ? '#34d399' : '#fb7185',
                      left: e.contribution >= 0 ? '50%' : undefined,
                      right: e.contribution < 0 ? '50%' : undefined,
                    }}
                  />
                </div>
                <span className={clsx('text-right font-mono', e.contribution >= 0 ? 'text-emerald-300' : 'text-rose-300')}>
                  {e.contribution >= 0 ? '+' : ''}
                  {e.contribution.toFixed(2)}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </Card>
  )
}
