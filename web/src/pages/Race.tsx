import clsx from 'clsx'
import { AnimatePresence, motion } from 'framer-motion'
import { Check, Cpu, Dices, Flag, Play, RotateCcw, Sparkles, Trophy, TriangleAlert } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useLab } from '../App'
import { Badge, Card, CardHeader, Explainer, PageHeader, ProbBar, Segmented, Spinner } from '../components/ui'
import { ACTION_COLORS, api, FEATURE_LABEL, fmt, QTYPE_LABEL } from '../lib/lib'

type Step = {
  index: number
  action: string
  source: string
  confidence: number | null
  probs: Record<string, number> | null
  features: Record<string, number>
  gate_ms: number
  action_ms: number
  cost_usd: number
  in_tokens: number
  out_tokens: number
  gained_relevant: boolean
  unnecessary: boolean
  oracle_action: string
  narration: string
  explanation: { feature: string; value: number; contribution: number }[] | null
}
type Trace = { steps: Step[]; result: any; final_answer: string; evidence: string[] }
type RaceResult = { task: any; llm_backend: string; selfgate: Trace; jev: Trace; oracle: any; parse_failures: number }

function timeline(trace: Trace) {
  let t = 0
  let cost = 0
  let tokens = 0
  const marks = trace.steps.map((s) => {
    t += s.gate_ms + s.action_ms
    cost += s.cost_usd
    tokens += s.in_tokens + s.out_tokens
    return { end: t, cost, tokens }
  })
  return { marks, total: trace.result.latency_ms, totalCost: trace.result.cost_usd }
}

export default function Race() {
  const { results: r, health } = useLab()
  const tasks: any[] = r.test_tasks
  const [taskId, setTaskId] = useState<string>(() => pickHard(tasks))
  const [tau, setTau] = useState(0)
  const [seed, setSeed] = useState(7)
  const [backend, setBackend] = useState('sim')
  const [speed, setSpeed] = useState<'1' | '4' | 'inf'>('4')
  const [data, setData] = useState<RaceResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [clock, setClock] = useState(0)
  const [selected, setSelected] = useState<number | null>(null)
  const raf = useRef<number>(0)

  const ollamaModels: string[] = health?.ollama.up ? health.ollama.models : []

  const run = async () => {
    setLoading(true)
    setErr(null)
    setSelected(null)
    cancelAnimationFrame(raf.current)
    setClock(0)
    try {
      const res = await api<RaceResult>('/api/race', { task_id: taskId, seed, tau, llm: backend })
      setData(res)
    } catch (e) {
      setErr(String(e))
    } finally {
      setLoading(false)
    }
  }

  const tl = useMemo(
    () => (data ? { llm: timeline(data.selfgate), jev: timeline(data.jev) } : null),
    [data],
  )
  const horizon = tl ? Math.max(tl.llm.total, tl.jev.total) : 0

  useEffect(() => {
    if (!data || !tl) return
    if (speed === 'inf') {
      setClock(horizon + 1)
      return
    }
    const factor = Number(speed)
    const start = performance.now()
    const tick = () => {
      const c = (performance.now() - start) * factor
      setClock(Math.min(c, horizon + 1))
      if (c < horizon + 1) raf.current = requestAnimationFrame(tick)
    }
    raf.current = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf.current)
  }, [data, tl, speed, horizon])

  const task = tasks.find((t) => t.id === taskId)
  const done = data && clock >= horizon
  const selStep = data && selected !== null ? data.jev.steps[selected] : null

  return (
    <div>
      <PageHeader
        eyebrow="Live race · same task, same seed, same tools"
        title={
          <>
            LLM Self-Gate <span className="text-white/30">vs</span> <span className="text-gradient">JEV</span>
          </>
        }
        right={
          <Badge tone={backend === 'sim' ? 'info' : 'good'}>
            {backend === 'sim' ? 'Simulated LLM gate · JEV is real' : `Real LLM: ${backend}`}
          </Badge>
        }
      >
        Both agents answer the same held-out research question in the same environment. Only the component that decides the next step
        differs. Click any JEV step to see <i>why</i> it chose that action.
      </PageHeader>

      {/* Controls */}
      <Card className="mb-5">
        <label className="mb-1.5 block text-[11px] font-medium uppercase tracking-wider text-white/40">Research question (held-out company)</label>
        <div className="flex gap-2">
          <select
            value={taskId}
            onChange={(e) => setTaskId(e.target.value)}
            className="min-w-0 flex-1 rounded-xl border border-white/10 bg-ink-800 px-3 py-2.5 text-[13.5px] text-white/90 outline-none focus:border-jev/50"
          >
            {Object.entries(groupBy(tasks, 'qtype')).map(([q, ts]) => (
              <optgroup key={q} label={QTYPE_LABEL[q] ?? q}>
                {(ts as any[]).map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.company} · {t.question}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
          <button
            title="Random hard question"
            onClick={() => setTaskId(pickHard(tasks))}
            className="inline-flex shrink-0 items-center gap-1.5 rounded-xl border border-white/10 bg-white/[0.03] px-3 text-[12px] text-white/70 hover:text-white"
          >
            <Dices size={15} /> Surprise me
          </button>
        </div>
        <div className="mt-4 flex flex-wrap items-end gap-x-6 gap-y-4">
          <div className="w-[220px]">
            <label className="mb-1 flex justify-between text-[11px] font-medium uppercase tracking-wider text-white/40">
              <span>Escalation threshold τ</span>
              <span className="font-mono normal-case text-esc">{tau === 0 ? 'off' : tau.toFixed(2)}</span>
            </label>
            <input type="range" min={0} max={0.95} step={0.05} value={tau} onChange={(e) => setTau(+e.target.value)} className="w-full" />
          </div>
          <div className="w-[84px]">
            <label className="mb-1.5 block text-[11px] font-medium uppercase tracking-wider text-white/40">Seed</label>
            <input
              type="number"
              value={seed}
              onChange={(e) => setSeed(+e.target.value)}
              className="w-full rounded-xl border border-white/10 bg-ink-800 px-3 py-2 font-mono text-[13px] text-white/90 outline-none"
            />
          </div>
          <div>
            <label className="mb-1.5 block text-[11px] font-medium uppercase tracking-wider text-white/40">LLM gate</label>
            <select
              value={backend}
              onChange={(e) => setBackend(e.target.value)}
              className="w-[220px] rounded-xl border border-white/10 bg-ink-800 px-3 py-2 text-[13px] text-white/90 outline-none"
            >
              <option value="sim">Simulated LLM (instant)</option>
              {ollamaModels.map((m) => (
                <option key={m} value={m}>
                  Real · Ollama {m}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="mb-1.5 block text-[11px] font-medium uppercase tracking-wider text-white/40">Playback</label>
            <Segmented
              value={speed}
              onChange={setSpeed}
              options={[
                { value: '1', label: '1×' },
                { value: '4', label: '4×' },
                { value: 'inf', label: 'Instant' },
              ]}
            />
          </div>
          <button
            onClick={run}
            disabled={loading}
            className="ml-auto inline-flex h-[40px] items-center gap-2 rounded-xl bg-jev px-6 text-[13.5px] font-semibold text-ink-950 shadow-[0_0_30px_-8px_#34d399] transition hover:brightness-110 disabled:opacity-60"
          >
            {loading ? <Spinner className="border-ink-950/30 border-t-ink-950" /> : data ? <RotateCcw size={15} /> : <Play size={15} />}
            {loading ? 'Running…' : data ? 'Re-run race' : 'Start race'}
          </button>
        </div>
        {task && <TaskStrip task={task} full={data?.task} />}
        {loading && backend !== 'sim' && (
          <div className="mt-3 text-[12px] text-white/50">
            The real LLM ({backend}) is deciding each step on your machine. This takes a few seconds per step.
          </div>
        )}
        {err && <div className="mt-3 rounded-lg border border-rose-400/30 bg-rose-400/5 p-3 text-[12.5px] text-rose-200">{err}</div>}
      </Card>

      {!data && !loading && (
        <Card className="grid-bg grid min-h-[280px] place-items-center text-center">
          <div>
            <Flag className="mx-auto mb-3 text-white/30" />
            <div className="text-[14px] text-white/70">Pick a question and press Start race.</div>
            <div className="mt-1 text-[12px] text-white/40">Tip: causal and multi-document questions show the biggest differences.</div>
          </div>
        </Card>
      )}

      {data && tl && (
        <>
          <ClockBar clock={clock} horizon={horizon} llmEnd={tl.llm.total} jevEnd={tl.jev.total} />
          <div className="grid gap-5 xl:grid-cols-2">
            <Lane
              title="LLM Self-Gate"
              subtitle={data.llm_backend === 'sim' ? 'Frontier LLM decides every step' : `${data.llm_backend} decides every step`}
              color="#f5a524"
              trace={data.selfgate}
              tl={tl.llm}
              clock={clock}
            />
            <Lane
              title="JEV-Gate"
              subtitle={tau > 0 ? `Calibrated classifier · escalates below ${(tau * 100).toFixed(0)}%` : 'Calibrated classifier decides every step'}
              color="#34d399"
              trace={data.jev}
              tl={tl.jev}
              clock={clock}
              selectable
              selected={selected}
              onSelect={setSelected}
            />
          </div>

          <AnimatePresence>
            {selStep && <Inspector step={selStep} onClose={() => setSelected(null)} />}
          </AnimatePresence>

          <AnimatePresence>{done && <Verdict data={data} />}</AnimatePresence>
        </>
      )}
    </div>
  )
}

function pickHard(tasks: any[]) {
  const hard = tasks.filter((t) => t.qtype === 'multi_document_synthesis' || t.qtype === 'causal_analysis')
  const pool = hard.length ? hard : tasks
  return pool[Math.floor(Math.random() * pool.length)].id
}

function groupBy<T extends Record<string, any>>(xs: T[], k: string) {
  return xs.reduce((acc: Record<string, T[]>, x) => {
    ;(acc[x[k]] ||= []).push(x)
    return acc
  }, {})
}

function TaskStrip({ task, full }: { task: any; full?: any }) {
  return (
    <div className="mt-4 flex flex-wrap items-center gap-2 border-t hairline pt-4 text-[12px]">
      <Badge>{task.company_name}</Badge>
      <Badge>{task.sector}</Badge>
      <Badge tone="violet">{QTYPE_LABEL[task.qtype]}</Badge>
      <Badge>{task.period}</Badge>
      {full && (
        <span className="ml-auto flex flex-wrap items-center gap-2 text-white/45">
          <span className="font-mono text-[10.5px] uppercase tracking-wider text-white/30">Hidden truth</span>
          <Badge tone="info">needs {full.hidden_n_required} passage{full.hidden_n_required > 1 ? 's' : ''}</Badge>
          <Badge tone={full.hidden_needs_compute ? 'warn' : 'neutral'}>{full.hidden_needs_compute ? 'needs calculation' : 'no calculation'}</Badge>
          <Badge tone={full.hidden_ambiguity >= 0.35 ? 'warn' : 'neutral'}>ambiguity {full.hidden_ambiguity.toFixed(2)}</Badge>
        </span>
      )}
    </div>
  )
}

function ClockBar({ clock, horizon, llmEnd, jevEnd }: { clock: number; horizon: number; llmEnd: number; jevEnd: number }) {
  const pct = Math.min(clock / horizon, 1) * 100
  return (
    <div className="mb-5">
      <div className="mb-2 flex items-center justify-between text-[11.5px] text-white/45">
        <span className="font-mono">t = {fmt.ms(Math.min(clock, horizon))}</span>
        <span>simulated wall-clock</span>
      </div>
      <div className="relative h-2 rounded-full bg-white/[0.05]">
        <div className="absolute inset-y-0 left-0 rounded-full bg-gradient-to-r from-jev/70 to-llm/70" style={{ width: `${pct}%` }} />
        <Marker at={(jevEnd / horizon) * 100} color="#34d399" label="JEV done" />
        <Marker at={(llmEnd / horizon) * 100} color="#f5a524" label="LLM done" />
      </div>
    </div>
  )
}
function Marker({ at, color, label }: { at: number; color: string; label: string }) {
  return (
    <div className="absolute -top-1 h-4" style={{ left: `calc(${at}% - 1px)` }}>
      <div className="h-4 w-0.5 rounded" style={{ background: color }} />
      <div className="absolute top-5 -translate-x-1/2 whitespace-nowrap text-[10px]" style={{ color }}>
        {label}
      </div>
    </div>
  )
}

function Lane({
  title,
  subtitle,
  color,
  trace,
  tl,
  clock,
  selectable,
  selected,
  onSelect,
}: {
  title: string
  subtitle: string
  color: string
  trace: Trace
  tl: ReturnType<typeof timeline>
  clock: number
  selectable?: boolean
  selected?: number | null
  onSelect?: (i: number) => void
}) {
  const visible = trace.steps.filter((_, i) => tl.marks[i].end <= clock)
  const lastMark = visible.length ? tl.marks[visible.length - 1] : { cost: 0, tokens: 0 }
  const finished = clock >= tl.total
  const thinking = !finished && visible.length < trace.steps.length
  const cost = finished ? tl.totalCost : lastMark.cost
  const llmCalls = trace.steps.slice(0, visible.length).filter((s) => s.source === 'llm' || s.source === 'escalated' || s.source === 'ollama').length
  const wasted = visible.filter((s) => s.unnecessary).length

  return (
    <Card pad={false} className={clsx('overflow-hidden transition-shadow', finished && color === '#34d399' && 'glow-jev')}>
      <div className="border-b hairline p-4" style={{ background: `linear-gradient(90deg, ${color}14, transparent)` }}>
        <div className="flex items-center justify-between">
          <div>
            <div className="flex items-center gap-2 text-[14px] font-semibold text-white">
              <span className="h-2 w-2 rounded-full" style={{ background: color }} />
              {title}
              {finished && (
                <motion.span initial={{ scale: 0.6, opacity: 0 }} animate={{ scale: 1, opacity: 1 }}>
                  <Badge tone="good">
                    <Check size={11} /> answered
                  </Badge>
                </motion.span>
              )}
            </div>
            <div className="mt-0.5 text-[11.5px] text-white/45">{subtitle}</div>
          </div>
          {thinking && (
            <span className="flex items-center gap-1.5 text-[11px] text-white/50">
              <span className="pulse-dot h-1.5 w-1.5 rounded-full" style={{ background: color }} /> working
            </span>
          )}
        </div>
        <div className="mt-3 grid grid-cols-4 gap-2">
          <Meter label="time" value={fmt.ms(Math.min(clock, tl.total))} />
          <Meter label="cost" value={fmt.usd(cost, 4)} />
          <Meter label="LLM gate calls" value={String(llmCalls)} />
          <Meter label="wasted ops" value={String(wasted)} warn={wasted > 0} />
        </div>
      </div>
      <div className="max-h-[460px] space-y-1.5 overflow-y-auto p-3">
        <AnimatePresence initial={false}>
          {visible.map((s, i) => (
            <motion.button
              key={i}
              initial={{ opacity: 0, y: 8, scale: 0.98 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              onClick={() => selectable && onSelect?.(i)}
              className={clsx(
                'flex w-full items-start gap-3 rounded-xl border p-2.5 text-left transition-colors',
                selectable ? 'cursor-pointer hover:bg-white/[0.04]' : 'cursor-default',
                selected === i ? 'border-jev/50 bg-jev/[0.06]' : 'border-white/[0.06] bg-white/[0.015]',
              )}
            >
              <span className="mt-0.5 w-5 font-mono text-[10.5px] text-white/30">{String(i + 1).padStart(2, '0')}</span>
              <span
                className="mt-px shrink-0 rounded-md px-1.5 py-0.5 font-mono text-[10.5px] font-semibold"
                style={{ background: `${ACTION_COLORS[s.action]}1f`, color: ACTION_COLORS[s.action] }}
              >
                {s.action}
              </span>
              <span className="min-w-0 flex-1">
                <span className="block text-[12px] leading-snug text-white/75">{s.narration}</span>
                <span className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-[10.5px] text-white/35">
                  <span>
                    gate {s.source === 'jev' ? 'JEV' : s.source === 'escalated' ? 'JEV→LLM' : s.source.toUpperCase()} · {fmt.ms(s.gate_ms)}
                  </span>
                  {s.confidence !== null && <span>conf {(s.confidence * 100).toFixed(0)}%</span>}
                  {s.unnecessary && <span className="text-amber-300/80">wasted</span>}
                  {s.action === s.oracle_action ? (
                    <span className="text-jev/80">matches oracle</span>
                  ) : (
                    <span className="text-white/30">oracle: {s.oracle_action}</span>
                  )}
                </span>
              </span>
            </motion.button>
          ))}
        </AnimatePresence>
        {finished && (
          <motion.div
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            className="mt-2 rounded-xl border border-white/[0.08] bg-ink-850 p-3"
          >
            <div className="mb-1.5 flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-white/40">
              <Sparkles size={12} /> Synthesized answer
            </div>
            <pre className="whitespace-pre-wrap font-sans text-[12px] leading-relaxed text-white/70">{trace.final_answer}</pre>
          </motion.div>
        )}
      </div>
    </Card>
  )
}

function Meter({ label, value, warn }: { label: string; value: string; warn?: boolean }) {
  return (
    <div className="rounded-lg border border-white/[0.06] bg-ink-900/60 px-2.5 py-1.5">
      <div className={clsx('font-mono text-[13px]', warn ? 'text-amber-300' : 'text-white')}>{value}</div>
      <div className="text-[10px] uppercase tracking-wider text-white/35">{label}</div>
    </div>
  )
}

function Inspector({ step, onClose }: { step: Step; onClose: () => void }) {
  const probs = step.probs ?? {}
  const maxAbs = Math.max(...(step.explanation ?? []).map((e) => Math.abs(e.contribution)), 0.01)
  return (
    <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 10 }} className="mt-5">
      <Card>
        <CardHeader
          icon={<Cpu size={14} />}
          title={
            <>
              Why JEV chose <span style={{ color: ACTION_COLORS[step.action] }}>{step.action}</span> at step {step.index + 1}
            </>
          }
          subtitle={`Decided in ${fmt.ms(step.gate_ms)} from 15 structured features. No raw chain-of-thought is read.`}
          right={
            <button onClick={onClose} className="text-[12px] text-white/40 hover:text-white">
              close
            </button>
          }
        />
        <div className="grid gap-6 lg:grid-cols-[1fr_1.3fr_1fr]">
          <div>
            <div className="mb-2 text-[11px] font-medium uppercase tracking-wider text-white/40">Calibrated probabilities</div>
            <div className="space-y-2">
              {Object.entries(probs)
                .sort((a, b) => b[1] - a[1])
                .map(([a, p]) => (
                  <ProbBar key={a} label={a} value={p} color={ACTION_COLORS[a]} highlight={a === step.action} />
                ))}
            </div>
          </div>
          <div>
            <div className="mb-2 text-[11px] font-medium uppercase tracking-wider text-white/40">
              TreeSHAP: what pushed toward {step.action}
            </div>
            <div className="space-y-1.5">
              {(step.explanation ?? []).map((e) => (
                <div key={e.feature} className="grid grid-cols-[130px_1fr_52px] items-center gap-2 text-[11.5px]">
                  <span className="truncate text-white/60">{FEATURE_LABEL[e.feature]}</span>
                  <div className="relative h-4">
                    <div className="absolute inset-y-0 left-1/2 w-px bg-white/15" />
                    <motion.div
                      initial={{ width: 0 }}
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
            <div className="mt-2 text-[10.5px] text-white/35">Log-odds contributions. Green pushes toward the action, red pushes away.</div>
          </div>
          <div>
            <div className="mb-2 text-[11px] font-medium uppercase tracking-wider text-white/40">State JEV saw</div>
            <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11.5px]">
              {Object.entries(step.features).map(([k, v]) => (
                <div key={k} className="flex justify-between gap-2 border-b border-white/[0.04] py-0.5">
                  <span className="truncate text-white/45">{FEATURE_LABEL[k]}</span>
                  <span className="font-mono text-white/80">{Number.isInteger(v) ? v : v.toFixed(2)}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </Card>
    </motion.div>
  )
}

function Verdict({ data }: { data: RaceResult }) {
  const a = data.selfgate.result
  const b = data.jev.result
  const o = data.oracle.result
  const rows: { label: string; a: number; b: number; o: number; f: (v: number) => string; lower: boolean }[] = [
    { label: 'Answer quality', a: a.quality, b: b.quality, o: o.quality, f: (v) => (v * 100).toFixed(1), lower: false },
    { label: 'Evidence recall', a: a.grounding_recall, b: b.grounding_recall, o: o.grounding_recall, f: fmt.pct, lower: false },
    { label: 'Cost', a: a.cost_usd, b: b.cost_usd, o: o.cost_usd, f: (v) => fmt.usd(v, 4), lower: true },
    { label: 'Latency', a: a.latency_ms, b: b.latency_ms, o: o.latency_ms, f: fmt.ms, lower: true },
    { label: 'Steps', a: a.steps, b: b.steps, o: o.steps, f: (v) => String(v), lower: true },
    { label: 'Wasted ops', a: a.unnecessary_ops, b: b.unnecessary_ops, o: o.unnecessary_ops, f: (v) => String(v), lower: true },
  ]
  const jevWins = rows.filter((r) => (r.lower ? r.b < r.a : r.b > r.a)).length
  return (
    <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="mt-5">
      <Card>
        <CardHeader
          icon={<Trophy size={14} />}
          title={`Verdict: JEV wins ${jevWins} of ${rows.length} metrics on this question`}
          subtitle="The oracle knows the hidden ground truth and shows the best achievable result."
        />
        <div className="overflow-x-auto">
          <table className="w-full text-[12.5px]">
            <thead>
              <tr className="text-left text-[11px] uppercase tracking-wider text-white/35">
                <th className="py-2 font-medium">Metric</th>
                <th className="py-2 text-right font-medium text-llm">LLM Self-Gate</th>
                <th className="py-2 text-right font-medium text-jev">JEV</th>
                <th className="py-2 text-right font-medium text-oracle">Oracle</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const jevBetter = r.lower ? r.b < r.a : r.b > r.a
                const tie = r.a === r.b
                return (
                  <tr key={r.label} className="border-t border-white/[0.05]">
                    <td className="py-2 text-white/60">{r.label}</td>
                    <td className={clsx('py-2 text-right font-mono', !jevBetter && !tie ? 'text-white' : 'text-white/50')}>{r.f(r.a)}</td>
                    <td className={clsx('py-2 text-right font-mono', jevBetter ? 'font-semibold text-jev' : 'text-white/50')}>{r.f(r.b)}</td>
                    <td className="py-2 text-right font-mono text-white/40">{r.f(r.o)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        {data.parse_failures > 0 && (
          <div className="mt-3 flex items-center gap-2 text-[12px] text-amber-200/80">
            <TriangleAlert size={13} /> The real LLM produced {data.parse_failures} unparseable decision(s); they were treated as CONTINUE.
          </div>
        )}
        <div className="mt-4">
          <Explainer title="One question is an anecdote">
            Single runs are noisy. The Results page aggregates {`>`}1,400 paired episodes per condition with confidence intervals.
          </Explainer>
        </div>
      </Card>
    </motion.div>
  )
}
