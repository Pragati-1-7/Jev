import clsx from 'clsx'
import { BarChart3 } from 'lucide-react'
import { Fragment, useState } from 'react'
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ErrorBar,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { useLab } from '../App'
import { Badge, Card, CardHeader, ChartTooltip, Explainer, Legend, PageHeader, Segmented } from '../components/ui'
import { ACTION_COLORS, COND_COLORS, fmt, pval, QTYPE_LABEL } from '../lib/lib'

const ORDER = ['vanilla', 'selfgate', 'jevgate', 'jev_escalate', 'oracle']

const METRIC_CARDS = [
  { key: 'cost_usd', label: 'Cost per query', f: (v: number) => fmt.usd(v, 4), lower: true },
  { key: 'latency_ms', label: 'Latency per query', f: fmt.ms, lower: true },
  { key: 'quality', label: 'Answer quality (0–1)', f: (v: number) => v.toFixed(3), lower: false },
  { key: 'grounding_recall', label: 'Evidence recall', f: fmt.pct, lower: false },
  { key: 'unnecessary_ops', label: 'Wasted operations', f: (v: number) => v.toFixed(2), lower: true },
  { key: 'gate_llm_calls', label: 'LLM calls spent on control', f: (v: number) => v.toFixed(2), lower: true },
]

export default function ResultsPage() {
  const { results: r } = useLab()
  const label = (c: string) => r.conditions[c].label

  return (
    <div>
      <PageHeader eyebrow="Evidence · held-out companies" title="Five conditions. One variable.">
        {r.summary.selfgate.n_episodes} episodes per condition ({r.benchmark.split_sizes.test} test tasks × {r.meta.eval_seeds.length} seeds), on companies the gate never
        saw in training. Error bars are 95% bootstrap confidence intervals over tasks.
      </PageHeader>

      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <Legend items={ORDER.map((c) => ({ label: `${r.conditions[c].short} · ${label(c)}`, color: COND_COLORS[c] }))} />
        <span className="text-[11.5px] text-white/40">C+ escalates below τ = {r.escalation.tau}</span>
      </div>

      <div className="mb-6 grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        {METRIC_CARDS.map((m) => {
          const data = ORDER.map((c) => {
            const s = r.summary[c][m.key]
            return { cond: c, name: r.conditions[c].short, mean: s.mean, err: [s.mean - s.ci_low, s.ci_high - s.mean] }
          })
          const b = r.summary.selfgate[m.key].mean
          const c = r.summary.jevgate[m.key].mean
          const rel = b ? (c - b) / b : 0
          const good = m.lower ? rel < 0 : rel > 0
          return (
            <Card key={m.key}>
              <div className="mb-3 flex items-start justify-between">
                <div className="text-[12.5px] font-medium text-white/75">{m.label}</div>
                <Badge tone={good ? 'good' : 'warn'}>JEV vs LLM {fmt.signedPct(rel, 0)}</Badge>
              </div>
              <div className="h-[170px]">
                <ResponsiveContainer>
                  <BarChart data={data} margin={{ top: 6, right: 4, left: -14, bottom: 0 }}>
                    <CartesianGrid vertical={false} />
                    <XAxis dataKey="name" tickLine={false} axisLine={false} />
                    <YAxis tickLine={false} axisLine={false} tickFormatter={(v) => (m.key === 'cost_usd' ? `$${v.toFixed(3)}` : m.key === 'latency_ms' ? `${(v / 1000).toFixed(0)}s` : `${+v.toFixed(2)}`)} width={52} />
                    <Tooltip
                      content={<ChartTooltip formatter={(v: number) => m.f(v)} labelFormatter={(l: string) => label(ORDER.find((c) => r.conditions[c].short === l)!)} />}
                    />
                    <Bar dataKey="mean" name={m.label} radius={[6, 6, 2, 2]} maxBarSize={38}>
                      {data.map((d) => (
                        <Cell key={d.cond} fill={COND_COLORS[d.cond]} fillOpacity={d.cond === 'jevgate' ? 1 : 0.75} />
                      ))}
                      <ErrorBar dataKey="err" width={5} stroke="#ffffff90" strokeWidth={1.2} />
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
          )
        })}
      </div>

      <div className="mb-6 grid gap-6 xl:grid-cols-[1.4fr_1fr]">
        <Distribution />
        <ActionMix />
      </div>

      <div className="mb-6">
        <ByType />
      </div>

      <HypothesisTable />

      {r.real_llm && (
        <div className="mt-6">
          <RealLLM />
        </div>
      )}
    </div>
  )
}

const REAL_ORDER = ['selfgate_real', 'selfgate_sim', 'jevgate', 'jev_escalate_real']
const REAL_COLORS: Record<string, string> = {
  selfgate_real: '#fb923c',
  selfgate_sim: '#f5a524',
  jevgate: '#34d399',
  jev_escalate_real: '#38bdf8',
}

function RealLLM() {
  const { results: r } = useLab()
  const x = r.real_llm
  const s = x.summary
  const rows = [
    { k: 'cost_usd', l: 'Cost / query', f: (v: number) => fmt.usd(v, 4) },
    { k: 'latency_ms', l: 'Latency / query', f: fmt.ms },
    { k: 'quality', l: 'Answer quality', f: (v: number) => v.toFixed(3) },
    { k: 'correct', l: 'Correct answers', f: (v: number) => fmt.pct(v) },
    { k: 'grounding_recall', l: 'Evidence recall', f: (v: number) => fmt.pct(v) },
    { k: 'unnecessary_ops', l: 'Wasted operations', f: (v: number) => v.toFixed(2) },
    { k: 'steps', l: 'Steps', f: (v: number) => v.toFixed(2) },
  ]
  const passed = x.hypotheses.filter((h: any) => h.supported).length
  const simQ = s.selfgate_sim.quality.mean
  const realQ = s.selfgate_real.quality.mean
  const calls = x.llm_calls
  return (
    <Card>
      <CardHeader
        title={`Real-LLM validation · ${x.meta.model}`}
        subtitle={`The main comparison re-run with a real local LLM deciding every step, on all ${x.meta.n_tasks} held-out test questions. ${passed} of ${x.hypotheses.length} hypotheses hold.`}
        right={<Badge tone={passed === x.hypotheses.length ? 'good' : 'warn'}>{passed}/{x.hypotheses.length} supported</Badge>}
      />
      <Legend items={REAL_ORDER.map((c) => ({ label: `${x.conditions[c].short} · ${x.conditions[c].label}`, color: REAL_COLORS[c] }))} />
      <div className="mt-3 overflow-x-auto">
        <table className="w-full text-[12.5px]">
          <thead>
            <tr className="text-[11px] uppercase tracking-wider text-white/35">
              <th className="py-2 text-left font-medium">Metric</th>
              {REAL_ORDER.map((c) => (
                <th key={c} className="py-2 pr-3 text-right font-medium" style={{ color: REAL_COLORS[c] }}>
                  {x.conditions[c].short}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((m) => (
              <tr key={m.k} className="border-t border-white/[0.05]">
                <td className="py-2.5 text-white/75">{m.l}</td>
                {REAL_ORDER.map((c) => (
                  <td key={c} className={clsx('py-2.5 pr-3 text-right font-mono', c === 'jevgate' ? 'text-white' : 'text-white/55')}>
                    {m.f(s[c][m.k].mean)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="mt-5 overflow-x-auto">
        <table className="w-full text-[12.5px]">
          <thead>
            <tr className="text-left text-[11px] uppercase tracking-wider text-white/35">
              {['', 'Hypothesis (B = real LLM, C = JEV)', 'B', 'C', 'Δ', '95% CI', 'dz', 'p', 'Verdict'].map((h) => (
                <th key={h} className="py-2 pr-3 font-medium">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {x.hypotheses.map((h: any) => {
              const v = h.result
              return (
                <tr key={h.id} className="border-t border-white/[0.05]">
                  <td className="py-2.5 pr-3 font-mono text-white/40">{h.id}</td>
                  <td className="py-2.5 pr-3 text-white/85">{h.title}</td>
                  <td className="py-2.5 pr-3 font-mono text-white/50">{num(v.mean_a)}</td>
                  <td className="py-2.5 pr-3 font-mono text-white">{num(v.mean_b)}</td>
                  <td className="py-2.5 pr-3 font-mono text-white/80">{num(v.diff)}</td>
                  <td className="py-2.5 pr-3 font-mono text-white/50">
                    [{num(v.ci_low)}, {num(v.ci_high)}]
                  </td>
                  <td className="py-2.5 pr-3 font-mono text-white/50">{v.cohens_dz.toFixed(2)}</td>
                  <td className="py-2.5 pr-3 font-mono text-white/50">{pval(v.p_value)}</td>
                  <td className="py-2.5">
                    <Badge tone={h.supported ? 'good' : 'bad'}>{h.supported ? 'Supported' : 'Not supported'}</Badge>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>

      <div className="mt-4 space-y-3">
        {s.selfgate_real.steps.mean < s.jevgate.steps.mean && (
          <Explainer>
            <b>How this LLM fails.</b> The real {x.meta.model} stops after {s.selfgate_real.steps.mean.toFixed(1)} steps on average,
            before gathering the evidence it needs (recall {fmt.pct(s.selfgate_real.grounding_recall.mean, 0)}). It wastes few operations
            because it barely acts, which is why H1 does not hold, but only {fmt.pct(s.selfgate_real.correct.mean, 0)} of its answers are
            correct against JEV's {fmt.pct(s.jevgate.correct.mean, 0)}. Escalating to a weak LLM also costs JEV quality (C+ vs C): escalation
            only helps when the fallback model is stronger than JEV on the hard calls.
          </Explainer>
        )}
        <Explainer>
          <b>Is the simulator rigged against the LLM?</b> On the same questions the simulated LLM gate scores quality{' '}
          {simQ.toFixed(3)} and the real {x.meta.model} scores {realQ.toFixed(3)}
          {realQ < simQ
            ? ', so the simulator is, if anything, kinder to the LLM than a real model is.'
            : ', so the real model does at least as well as the simulator assumes.'}{' '}
          Every gate call (real or simulated) is priced with the same API cost and latency model, so the conditions differ only in the
          decisions taken.
        </Explainer>
        <Explainer>
          Measured on this machine: {calls.measured_calls_this_run} real LLM decisions, mean {fmt.ms(calls.measured_ms_mean ?? 0)} each
          (p95 {fmt.ms(calls.measured_ms_p95 ?? 0)}), against JEV's {fmt.ms(r.efficiency?.jev_decision_latency?.p50_ms ?? 0.62)}. {calls.parse_failures}{' '}
          replies could not be parsed and counted as CONTINUE. With escalation, JEV handed {calls.escalated_calls} decisions to the real LLM.
          One environment seed; run <code>uv run jev-lab-real</code> to reproduce.
        </Explainer>
      </div>
    </Card>
  )
}

function Distribution() {
  const { results: r } = useLab()
  const [metric, setMetric] = useState<'latency' | 'cost'>('latency')
  const bins: number[] = r.distributions[`${metric}_bins`]
  const conds = ['selfgate', 'jevgate']
  const data = bins.slice(0, -1).map((lo, i) => {
    const row: any = { x: (lo + bins[i + 1]) / 2 }
    conds.forEach((c) => (row[c] = r.distributions[metric][c][i]))
    return row
  })
  return (
    <Card>
      <CardHeader
        title="Per-episode distribution"
        subtitle="JEV doesn't just shift the mean. It removes the LLM's long tail of slow, expensive runs."
        right={
          <Segmented
            value={metric}
            onChange={setMetric}
            options={[
              { value: 'latency', label: 'Latency' },
              { value: 'cost', label: 'Cost' },
            ]}
          />
        }
      />
      <div className="h-[250px]">
        <ResponsiveContainer>
          <AreaChart data={data} margin={{ left: -10, right: 8 }}>
            <defs>
              {conds.map((c) => (
                <linearGradient key={c} id={`g-${c}`} x1="0" x2="0" y1="0" y2="1">
                  <stop offset="0" stopColor={COND_COLORS[c]} stopOpacity={0.45} />
                  <stop offset="1" stopColor={COND_COLORS[c]} stopOpacity={0.02} />
                </linearGradient>
              ))}
            </defs>
            <CartesianGrid vertical={false} />
            <XAxis
              dataKey="x"
              tickLine={false}
              axisLine={false}
              tickFormatter={(v) => (metric === 'latency' ? `${(v / 1000).toFixed(0)}s` : `$${v.toFixed(3)}`)}
              minTickGap={30}
            />
            <YAxis tickLine={false} axisLine={false} width={40} />
            <Tooltip
              content={
                <ChartTooltip
                  labelFormatter={(v: number) => (metric === 'latency' ? `≈ ${fmt.ms(v)}` : `≈ ${fmt.usd(v, 4)}`)}
                  formatter={(v: number) => `${v} episodes`}
                />
              }
            />
            {conds.map((c) => (
              <Area
                key={c}
                type="monotone"
                dataKey={c}
                name={r.conditions[c].label}
                stroke={COND_COLORS[c]}
                strokeWidth={1.8}
                fill={`url(#g-${c})`}
              />
            ))}
          </AreaChart>
        </ResponsiveContainer>
      </div>
      <div className="mt-3 flex gap-6 text-[12px] text-white/50">
        <span>
          LLM p95 <b className="font-mono text-llm">{fmt.ms(r.summary.selfgate.latency_p95)}</b>
        </span>
        <span>
          JEV p95 <b className="font-mono text-jev">{fmt.ms(r.summary.jevgate.latency_p95)}</b>
        </span>
      </div>
    </Card>
  )
}

function ActionMix() {
  const { results: r } = useLab()
  const conds = ['selfgate', 'jevgate', 'jev_escalate', 'oracle']
  const actions = ['RETRIEVE', 'COMPUTE', 'BRANCH', 'CONTINUE', 'STOP']
  const data = conds.map((c) => {
    const mix = r.action_mix[c] || {}
    const total = Object.values(mix).reduce((a: number, b: any) => a + b, 0) as number
    const row: any = { name: r.conditions[c].label }
    actions.forEach((a) => (row[a] = total ? (mix[a] || 0) / total : 0))
    return row
  })
  return (
    <Card>
      <CardHeader title="What each gate spends its steps on" subtitle="Share of actions. CONTINUE is 'thinking more' with no new information." />
      <div className="h-[230px]">
        <ResponsiveContainer>
          <BarChart data={data} layout="vertical" margin={{ left: 10, right: 10 }}>
            <XAxis type="number" hide domain={[0, 1]} />
            <YAxis type="category" dataKey="name" tickLine={false} axisLine={false} width={110} />
            <Tooltip content={<ChartTooltip formatter={(v: number) => fmt.pct(v)} />} />
            {actions.map((a, i) => (
              <Bar key={a} dataKey={a} stackId="s" fill={ACTION_COLORS[a]} radius={i === actions.length - 1 ? [0, 6, 6, 0] : 0} barSize={22} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
      <Legend items={actions.map((a) => ({ label: a, color: ACTION_COLORS[a] }))} />
    </Card>
  )
}

function ByType() {
  const { results: r } = useLab()
  const qtypes = Object.keys(r.by_qtype.selfgate)
  const cols = [
    { k: 'quality', l: 'Quality', f: (v: number) => v.toFixed(3), lower: false },
    { k: 'cost_usd', l: 'Cost', f: (v: number) => fmt.usd(v, 4), lower: true },
    { k: 'latency_ms', l: 'Latency', f: fmt.ms, lower: true },
    { k: 'steps', l: 'Steps', f: (v: number) => v.toFixed(1), lower: true },
  ]
  return (
    <Card>
      <CardHeader
        icon={<BarChart3 size={14} />}
        title="Where the gains come from"
        subtitle="LLM self-gate vs JEV by question type. Hard multi-document and causal questions are where JEV's discipline matters most."
      />
      <div className="overflow-x-auto">
        <table className="w-full text-[12.5px]">
          <thead>
            <tr className="text-[11px] uppercase tracking-wider text-white/35">
              <th className="py-2 text-left font-medium">Question type</th>
              {cols.map((c) => (
                <th key={c.k} colSpan={2} className="py-2 text-center font-medium">
                  {c.l}
                </th>
              ))}
            </tr>
            <tr className="text-[10.5px] text-white/35">
              <th />
              {cols.map((c) => (
                <Fragment key={c.k}>
                  <th className="pb-2 text-right font-normal text-llm/80">
                    LLM
                  </th>
                  <th className="pb-2 text-right font-normal text-jev/80">
                    JEV
                  </th>
                </Fragment>
              ))}
            </tr>
          </thead>
          <tbody>
            {qtypes.map((q) => (
              <tr key={q} className="border-t border-white/[0.05]">
                <td className="py-2.5 text-white/75">{QTYPE_LABEL[q]}</td>
                {cols.map((c) => {
                  const a = r.by_qtype.selfgate[q][c.k]
                  const b = r.by_qtype.jevgate[q][c.k]
                  const better = c.lower ? b < a : b > a
                  return (
                    <Fragment key={c.k}>
                      <td className="py-2.5 text-right font-mono text-white/50">
                        {c.f(a)}
                      </td>
                      <td className={clsx('py-2.5 text-right font-mono', better ? 'text-jev' : 'text-amber-300')}>
                        {c.f(b)}
                      </td>
                    </Fragment>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  )
}

function HypothesisTable() {
  const { results: r } = useLab()
  return (
    <Card>
      <CardHeader title="Statistical detail" subtitle="B = LLM self-gate, C = JEV-gate. Δ = C − B, paired by task." />
      <div className="overflow-x-auto">
        <table className="w-full text-[12.5px]">
          <thead>
            <tr className="text-left text-[11px] uppercase tracking-wider text-white/35">
              {['', 'Hypothesis', 'B', 'C', 'Δ', '95% CI', 'Effect (dz)', 'p', 'Verdict'].map((h) => (
                <th key={h} className="py-2 pr-3 font-medium">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {r.hypotheses.map((h: any) => {
              const x = h.result
              const isH6 = h.id === 'H6'
              return (
                <tr key={h.id} className="border-t border-white/[0.05] align-top">
                  <td className="py-2.5 pr-3 font-mono text-white/40">{h.id}</td>
                  <td className="py-2.5 pr-3">
                    <div className="text-white/85">{h.claim}</div>
                    <div className="text-[11px] text-white/35">{h.test}</div>
                  </td>
                  {isH6 ? (
                    <>
                      <td className="py-2.5 pr-3 font-mono text-white/50">raw {x.ece_raw.toFixed(3)}</td>
                      <td className="py-2.5 pr-3 font-mono text-white">ECE {x.ece.toFixed(3)}</td>
                      <td className="py-2.5 pr-3 font-mono text-white/50" colSpan={4}>
                        Brier {x.brier.toFixed(3)} · {h.method} scaling
                      </td>
                    </>
                  ) : (
                    <>
                      <td className="py-2.5 pr-3 font-mono text-white/50">{num(x.mean_a)}</td>
                      <td className="py-2.5 pr-3 font-mono text-white">{num(x.mean_b)}</td>
                      <td className="py-2.5 pr-3 font-mono text-white/80">{num(x.diff)}</td>
                      <td className="py-2.5 pr-3 font-mono text-white/50">
                        [{num(x.ci_low)}, {num(x.ci_high)}]
                      </td>
                      <td className="py-2.5 pr-3 font-mono text-white/50">{x.cohens_dz.toFixed(2)}</td>
                      <td className="py-2.5 pr-3 font-mono text-white/50">{pval(x.p_value)}</td>
                    </>
                  )}
                  <td className="py-2.5">
                    <Badge tone={h.supported ? 'good' : 'bad'}>{h.supported ? 'Supported' : 'Not supported'}</Badge>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <div className="mt-4">
        <Explainer>
          H1–H3 are superiority tests (one-sided Wilcoxon signed-rank, and the whole CI must be below zero). H4–H5 are non-inferiority
          tests: JEV passes if the CI's lower bound stays above −0.05, so it may not be meaningfully worse. dz is the paired effect size
          (|dz| {'>'} 0.8 is large).
        </Explainer>
        <Explainer>
          <b>Why can JEV beat the LLM on quality, not just cost?</b> JEV is trained to imitate the hindsight-optimal action. The LLM
          self-gate misreads how much evidence it has, re-retrieves to "double-check", sometimes skips a needed calculation and sometimes
          stops early, so it both wastes steps and occasionally answers on incomplete evidence. <b>H6:</b> the raw model was already
          well calibrated (ECE {r.hypotheses[5]?.result?.ece_raw?.toFixed(3)}); the calibration step is chosen on separate companies by
          out-of-fold likelihood and kept as a safeguard, and both values are far below the 0.05 target.
        </Explainer>
        {r.real_llm && (
          <Explainer>
            These hypotheses use the simulated LLM gate over {r.meta.eval_seeds.length} seeds. The same tests against a <b>real</b> LLM
            ({r.real_llm.meta.model}) are in the next section.
          </Explainer>
        )}
      </div>
    </Card>
  )
}

function num(v: number) {
  const a = Math.abs(v)
  if (a === 0) return '0'
  if (a < 0.01) return v.toFixed(5)
  if (a < 10) return v.toFixed(3)
  return v.toFixed(0)
}
