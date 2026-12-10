import clsx from 'clsx'
import { motion } from 'framer-motion'
import {
  BookOpen,
  Brain,
  CheckCircle2,
  ChevronDown,
  Coins,
  GraduationCap,
  HeartPulse,
  Leaf,
  Send,
  Sparkles,
  Sprout,
  XCircle,
} from 'lucide-react'
import { useEffect, useState, type ReactNode } from 'react'
import { useLab } from '../App'
import { Badge, Card, CardHeader, Explainer, PageHeader, Spinner } from '../components/ui'
import { ACTION_COLORS, api, FEATURE_LABEL, fmt } from '../lib/lib'

type Sample = { q: string; kind: string; reference: string; key_facts: string[] }
type Domain = { id: string; label: string; icon: string; blurb: string; n_docs: number; n_passages: number; samples: Sample[] }

const ICONS: Record<string, ReactNode> = {
  auto: <Sparkles size={16} />,
  graduation: <GraduationCap size={16} />,
  heart: <HeartPulse size={16} />,
  sprout: <Sprout size={16} />,
  coins: <Coins size={16} />,
  leaf: <Leaf size={16} />,
}
const GATE = {
  llm: { label: 'LLM decides every step', short: 'LLM gate', color: '#f5a524', text: 'text-llm' },
  jev: { label: 'JEV decides every step', short: 'JEV gate', color: '#34d399', text: 'text-jev' },
} as const
type GateId = keyof typeof GATE

export default function AskJev() {
  const { health } = useLab()
  const models = health?.ollama.models ?? []
  const preferred = models.find((m) => m.startsWith('llama3.2')) ?? models[0] ?? 'llama3.2:3b'
  const [model, setModel] = useState(preferred)
  const [domains, setDomains] = useState<Domain[]>([])
  const [domain, setDomain] = useState('auto')
  const [q, setQ] = useState('')
  const [res, setRes] = useState<Partial<Record<GateId, any>>>({})
  const [phase, setPhase] = useState<'idle' | 'jev' | 'llm' | 'done'>('idle')
  const [err, setErr] = useState<string | null>(null)

  useEffect(() => {
    api<Domain[]>('/api/domains').then((d) => {
      setDomains(d)
      setQ(d[1]?.samples[0]?.q ?? '')
    })
  }, [])
  useEffect(() => setModel(preferred), [preferred])

  const samples = domain === 'auto' ? domains.flatMap((d) => d.samples.slice(0, 1).map((s) => ({ ...s, dom: d.label }))) : (domains.find((d) => d.id === domain)?.samples ?? []).map((s) => ({ ...s, dom: '' }))

  const go = async () => {
    setErr(null)
    setRes({})
    const body = { question: q, domain, model }
    try {
      setPhase('jev')
      const j = await api('/api/ask', { ...body, gate: 'jev' })
      setRes({ jev: j })
      setPhase('llm')
      const l = await api('/api/ask', { ...body, gate: 'llm' })
      setRes({ jev: j, llm: l })
      setPhase('done')
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
      setPhase('idle')
    }
  }
  const busy = phase === 'jev' || phase === 'llm'
  const ollamaUp = !!health?.ollama.up
  const canAsk = !busy && ollamaUp && q.trim().length >= 3
  const blocked = busy
    ? null
    : !health
      ? 'Cannot reach the JEV Lab server. Start it with uv run jev-lab (or .\\start.ps1).'
      : !ollamaUp
        ? 'Ollama is not running. Start Ollama and pull a model (ollama pull llama3.2:3b).'
        : q.trim().length < 3
          ? 'Type a question (at least 3 characters) or pick one below.'
          : null

  return (
    <div>
      <PageHeader eyebrow="Playground · five domains · real LLM" title="Ask JEV anything. Watch who decides better.">
        Ask a question in education, healthcare, agriculture, finance or climate. The same local LLM answers it twice: once deciding its own every
        step, once with JEV deciding when to search, calculate or stop. Same tools, same knowledge base, same answer writer.
      </PageHeader>

      {!health?.ollama.up && (
        <Card className="mb-5 border-amber-400/25">
          <div className="text-[13px] text-amber-100/80">
            Ollama isn't running. Start it (<code className="font-mono">ollama serve</code>) and pull a model (
            <code className="font-mono">ollama pull llama3.2:3b</code>) to use this page.
          </div>
        </Card>
      )}

      <div className="mb-5 grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        {[{ id: 'auto', label: 'Auto-detect', icon: 'auto', blurb: 'JEV Lab picks the best-matching domain', n_passages: domains.reduce((a, d) => a + d.n_passages, 0) } as any, ...domains].map((d) => (
          <button
            key={d.id}
            onClick={() => {
              setDomain(d.id)
              if (d.id !== 'auto' && d.samples?.[0]) setQ(d.samples[0].q)
            }}
            className={clsx(
              'card p-3.5 text-left transition-colors',
              domain === d.id ? 'border-jev/50 bg-jev/[0.06]' : 'hover:border-white/20',
            )}
          >
            <div className={clsx('mb-2 flex h-8 w-8 items-center justify-center rounded-lg', domain === d.id ? 'bg-jev/15 text-jev' : 'bg-white/[0.05] text-white/60')}>
              {ICONS[d.icon]}
            </div>
            <div className="text-[13px] font-semibold text-white/90">{d.label}</div>
            <div className="mt-0.5 line-clamp-2 text-[11px] leading-snug text-white/40">{d.blurb}</div>
            <div className="mt-1.5 font-mono text-[10px] text-white/30">{d.n_passages} passages</div>
          </button>
        ))}
      </div>

      <Card className="mb-6">
        <CardHeader icon={<BookOpen size={14} />} title="Your question" subtitle="Pick a reference question (scored against a known answer) or type your own." />
        <textarea
          value={q}
          onChange={(e) => setQ(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && (e.ctrlKey || e.metaKey) && canAsk) {
              e.preventDefault()
              go()
            }
          }}
          placeholder="Type your own question here, e.g. How much protein does a 60 kg adult need per day?"
          aria-label="Your question"
          rows={2}
          maxLength={500}
          className="w-full resize-none rounded-xl border border-white/10 bg-ink-800 p-3 text-[14px] leading-relaxed text-white/90 outline-none focus:border-jev/50"
        />
        <div className="mt-2 flex flex-wrap gap-1.5">
          {samples.map((s) => (
            <button
              key={s.q}
              onClick={() => setQ(s.q)}
              className={clsx(
                'flex max-w-full items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11.5px]',
                q === s.q ? 'border-jev/40 text-white' : 'border-white/10 bg-white/[0.03] text-white/55 hover:text-white',
              )}
            >
              <span className="rounded bg-white/[0.06] px-1 font-mono text-[9.5px] uppercase text-white/45">{s.dom || s.kind}</span>
              <span className="truncate">{s.q}</span>
            </button>
          ))}
        </div>
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <select value={model} onChange={(e) => setModel(e.target.value)} className="rounded-xl border border-white/10 bg-ink-800 px-3 py-2 text-[13px] text-white/90 outline-none">
            {(models.length ? models : [model]).map((m) => (
              <option key={m}>{m}</option>
            ))}
          </select>
          <button
            onClick={go}
            disabled={!canAsk}
            title={blocked ?? 'Ctrl+Enter also works'}
            className="inline-flex items-center gap-2 rounded-xl bg-jev px-4 py-2 text-[13px] font-semibold text-ink-950 disabled:opacity-50"
          >
            {busy ? <Spinner className="border-ink-950/30 border-t-ink-950" /> : <Send size={14} />} Ask both
          </button>
          {!busy && q && (
            <button onClick={() => setQ('')} className="text-[12px] text-white/45 underline-offset-2 hover:text-white hover:underline">
              Clear and type your own
            </button>
          )}
          {blocked && <span className="text-[12px] text-amber-300/80">{blocked}</span>}
          {busy && <span className="text-[12px] text-white/45">{phase === 'jev' ? 'Running with JEV deciding…' : 'Now letting the LLM decide every step… (slower, by design)'}</span>}
        </div>
        {err && <div className="mt-3 rounded-lg border border-rose-400/30 bg-rose-400/5 p-3 text-[12.5px] text-rose-200">{err}</div>}
      </Card>

      {((res.jev && res.llm) || phase === 'llm') && <Comparison jev={res.jev} llm={res.llm} />}

      <div className="mb-6 grid gap-6 xl:grid-cols-2">
        {(['llm', 'jev'] as GateId[]).map((g) => (
          <RunCard key={g} gate={g} r={res[g]} loading={phase === g} />
        ))}
      </div>

      <Explainer title="How this is fair">
        Both runs use the same knowledge base (BM25 search over curated passages), the same tools (search, sub-question search, a calculator the LLM
        writes an expression for and Python evaluates), the same limits (8 decisions, stop after 3 steps that add nothing) and the same LLM writing the final
        answer. Only the decision-maker differs. JEV decides from 15 features measured on the live run; the LLM gate reads the question and the evidence
        and names the next action. Cost is what these tokens would cost on a paid API (Gemini 2.5 Flash prices). Healthcare answers are general
        information, not medical advice.
      </Explainer>
    </div>
  )
}

function Comparison({ jev, llm }: { jev?: any; llm?: any }) {
  if (!jev || !llm) {
    return (
      <Card className="mb-6">
        <div className="flex items-center gap-3 text-[13px] text-white/55">
          <Spinner /> JEV has answered. Running the same question with the LLM deciding, for the side-by-side analysis…
        </div>
      </Card>
    )
  }
  const a = llm.metrics
  const b = jev.metrics
  const rows = [
    { l: 'Total time', a: a.wall_ms, b: b.wall_ms, f: fmt.ms, lower: true },
    { l: 'Time spent deciding', a: a.decision_ms, b: b.decision_ms, f: fmt.ms, lower: true },
    { l: 'LLM calls', a: a.llm_calls, b: b.llm_calls, f: (v: number) => String(v), lower: true },
    { l: 'Tokens processed', a: a.tokens_in + a.tokens_out, b: b.tokens_in + b.tokens_out, f: (v: number) => v.toLocaleString(), lower: true },
    { l: 'Est. API cost', a: a.est_cost_usd, b: b.est_cost_usd, f: (v: number) => fmt.usd(v, 5), lower: true },
    { l: 'Unproductive steps', a: a.unproductive, b: b.unproductive, f: (v: number) => String(v), lower: true },
    { l: 'Evidence coverage', a: a.coverage, b: b.coverage, f: (v: number) => fmt.pct(v, 0), lower: false },
  ]
  const ref = llm.reference && jev.reference ? { a: llm.reference, b: jev.reference } : null
  const speed = a.wall_ms / Math.max(b.wall_ms, 1)
  const callsSaved = a.llm_calls - b.llm_calls
  const costCut = a.est_cost_usd > 0 ? 1 - b.est_cost_usd / a.est_cost_usd : 0
  return (
    <Card className="mb-6">
      <CardHeader
        title="Analysis: LLM gate vs JEV gate on this question"
        subtitle={`Domain: ${llm.domain_label ?? 'none matched'} · question type: ${jev.signals.kind}`}
        right={<Badge tone={speed >= 1 ? 'good' : 'warn'}>JEV {speed >= 1 ? `${speed.toFixed(1)}× faster` : `${(1 / speed).toFixed(1)}× slower`}</Badge>}
      />
      <div className="mb-4 grid gap-3 md:grid-cols-3">
        <Headline v={`${speed.toFixed(1)}×`} l="faster end to end" />
        <Headline v={callsSaved >= 0 ? `${callsSaved}` : `+${-callsSaved}`} l={callsSaved >= 0 ? 'fewer LLM calls' : 'more LLM calls'} />
        <Headline v={fmt.pct(Math.abs(costCut), 0)} l={costCut >= 0 ? 'lower API cost' : 'higher API cost'} />
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-[12.5px]">
          <thead>
            <tr className="text-[11px] uppercase tracking-wider text-white/35">
              <th className="py-2 text-left font-medium">Measure</th>
              <th className="py-2 pr-3 text-right font-medium text-llm/90">LLM gate</th>
              <th className="py-2 pr-3 text-right font-medium text-jev/90">JEV gate</th>
              <th className="w-[38%] py-2 text-left font-medium">Comparison</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const max = Math.max(r.a, r.b, 1e-9)
              const better = r.lower ? r.b < r.a : r.b > r.a
              const tie = r.a === r.b
              return (
                <tr key={r.l} className="border-t border-white/[0.05]">
                  <td className="py-2.5 text-white/75">{r.l}</td>
                  <td className="py-2.5 pr-3 text-right font-mono text-white/60">{r.f(r.a)}</td>
                  <td className={clsx('py-2.5 pr-3 text-right font-mono', tie ? 'text-white/60' : better ? 'text-jev' : 'text-amber-300')}>{r.f(r.b)}</td>
                  <td className="py-2.5">
                    <div className="space-y-1">
                      <Bar w={r.a / max} c={GATE.llm.color} />
                      <Bar w={r.b / max} c={GATE.jev.color} />
                    </div>
                  </td>
                </tr>
              )
            })}
            {ref && (
              <tr className="border-t border-white/[0.05]">
                <td className="py-2.5 text-white/75">Matches reference answer</td>
                <td className="py-2.5 pr-3 text-right font-mono text-white/60">
                  {ref.a.matched}/{ref.a.total}
                </td>
                <td className={clsx('py-2.5 pr-3 text-right font-mono', ref.b.matched >= ref.a.matched ? 'text-jev' : 'text-amber-300')}>
                  {ref.b.matched}/{ref.b.total}
                </td>
                <td className="py-2.5 text-[11.5px] text-white/45">Reference: {ref.a.answer}</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <div className="mt-4">
        <Explainer title="What happened">{story(llm, jev)}</Explainer>
      </div>
    </Card>
  )
}

function story(llm: any, jev: any): string {
  const a = llm.metrics
  const b = jev.metrics
  const actsL = llm.steps.map((s: any) => s.action).join(' → ')
  const actsJ = jev.steps.map((s: any) => s.action).join(' → ')
  const parts = [
    `The LLM gate took ${a.decisions} decisions (${actsL}), each one a model call costing ${fmt.ms(a.decision_ms / Math.max(a.gate_llm_calls, 1))} on average.`,
    `JEV took ${b.decisions} decisions (${actsJ}) in ${fmt.ms(b.decision_ms)} in total, with no model call.`,
  ]
  if (a.unproductive > b.unproductive) parts.push(`The LLM gate wasted ${a.unproductive - b.unproductive} more step${a.unproductive - b.unproductive > 1 ? 's' : ''} that added no evidence.`)
  if (jev.signals.kind === 'Calculation') {
    const lc = llm.calculator.length > 0
    const jc = jev.calculator.length > 0
    if (jc && !lc) parts.push('JEV sent the arithmetic to the calculator; the LLM gate skipped it and left the arithmetic to the answer writer.')
    else if (lc && !jc) parts.push('The LLM gate used the calculator; JEV did not.')
  }
  if (llm.reference && jev.reference) {
    const d = jev.reference.matched - llm.reference.matched
    parts.push(d > 0 ? 'JEV’s answer matched more of the reference facts.' : d < 0 ? 'The LLM gate’s answer matched more of the reference facts this time.' : 'Both answers matched the reference equally.')
  }
  return parts.join(' ')
}

function Headline({ v, l }: { v: string; l: string }) {
  return (
    <div className="rounded-xl border border-white/[0.07] bg-ink-850 px-4 py-3">
      <div className="text-[24px] font-semibold tracking-tight text-jev">{v}</div>
      <div className="text-[12px] text-white/50">{l}</div>
    </div>
  )
}

function Bar({ w, c }: { w: number; c: string }) {
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.05]">
      <motion.div className="h-full rounded-full" style={{ background: c }} initial={{ width: 0 }} animate={{ width: `${Math.max(w * 100, 1.5)}%` }} transition={{ type: 'spring', stiffness: 120, damping: 22 }} />
    </div>
  )
}

function RunCard({ gate, r, loading }: { gate: GateId; r?: any; loading: boolean }) {
  const G = GATE[gate]
  const [open, setOpen] = useState(false)
  return (
    <Card>
      <CardHeader
        icon={gate === 'jev' ? <Brain size={14} /> : <Sparkles size={14} />}
        title={<span style={{ color: G.color }}>{G.label}</span>}
        subtitle={gate === 'jev' ? 'JEV picks each step from live features in under a millisecond' : 'The LLM reads the evidence and picks each step itself'}
        right={r && <Badge>{fmt.ms(r.metrics.wall_ms)}</Badge>}
      />
      {!r && (
        <div className="flex items-center justify-center gap-3 py-14 text-[13px] text-white/40">
          {loading ? (
            <>
              <Spinner /> Working…
            </>
          ) : (
            'Waiting'
          )}
        </div>
      )}
      {r && (
        <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
          <div className="mb-1 flex items-center gap-2 text-[11px] uppercase tracking-wider text-white/40">
            Answer
            {r.reference &&
              (r.reference.matched === r.reference.total ? (
                <Badge tone="good">
                  <CheckCircle2 size={11} /> matches reference
                </Badge>
              ) : (
                <Badge tone="warn">
                  <XCircle size={11} /> {r.reference.matched}/{r.reference.total} reference facts
                </Badge>
              ))}
          </div>
          <div className="mb-4 rounded-xl border border-white/[0.07] bg-ink-850 p-4 text-[13.5px] leading-relaxed whitespace-pre-wrap text-white/85">{r.answer}</div>

          <div className="mb-4 grid grid-cols-3 gap-2 text-center">
            <Mini l="LLM calls" v={r.metrics.llm_calls} />
            <Mini l="Tokens" v={(r.metrics.tokens_in + r.metrics.tokens_out).toLocaleString()} />
            <Mini l="Est. cost" v={fmt.usd(r.metrics.est_cost_usd, 5)} />
          </div>

          <div className="mb-2 text-[11px] uppercase tracking-wider text-white/40">Decisions, step by step</div>
          <ol className="space-y-1.5">
            {r.steps.map((s: any, i: number) => (
              <li key={i} className="flex gap-2.5 rounded-lg border border-white/[0.05] bg-white/[0.02] px-3 py-2 text-[12px]">
                <span className="mt-0.5 font-mono text-white/30">{i + 1}</span>
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded px-1.5 py-0.5 font-mono text-[10.5px] font-semibold" style={{ background: (ACTION_COLORS[s.action] ?? '#888') + '22', color: ACTION_COLORS[s.action] }}>
                      {s.action}
                    </span>
                    {s.source === 'jev' && <span className="font-mono text-[10.5px] text-jev/80">{fmt.pct(s.confidence, 0)} sure · {fmt.ms(s.decide_ms)}</span>}
                    {s.source === 'llm' && <span className="font-mono text-[10.5px] text-llm/80">LLM call · {fmt.ms(s.decide_ms)}</span>}
                    {s.source === 'guard' && <span className="font-mono text-[10.5px] text-white/40">safety limit</span>}
                    {!s.productive && <Badge tone="warn">no progress</Badge>}
                  </div>
                  <div className="mt-1 text-white/55">{s.note}</div>
                  {s.why && s.why.length > 0 && (
                    <div className="mt-1 text-[11px] text-white/35">
                      Why: {s.why.slice(0, 2).map((w: any) => `${FEATURE_LABEL[w.feature] ?? w.feature} = ${+w.value.toFixed(2)} (${w.contribution > 0 ? '+' : ''}${w.contribution.toFixed(2)})`).join(', ')}
                    </div>
                  )}
                </div>
              </li>
            ))}
          </ol>

          <button onClick={() => setOpen(!open)} className="mt-3 flex items-center gap-1 text-[12px] text-white/50 hover:text-white">
            <ChevronDown size={14} className={clsx('transition-transform', open && 'rotate-180')} /> Evidence used ({r.evidence.length} passages
            {r.calculator.length ? ', 1 calculation' : ''})
          </button>
          {open && (
            <div className="mt-2 space-y-1.5">
              {r.evidence.map((p: any, i: number) => (
                <div key={p.id} className="rounded-lg border border-white/[0.05] px-3 py-2 text-[12px] text-white/60">
                  <span className="font-mono text-white/35">[{i + 1}]</span> {p.text}
                  <div className="mt-0.5 text-[10.5px] text-white/30">
                    {p.doc} · relevance {p.score}
                  </div>
                </div>
              ))}
              {r.calculator.map((c: string) => (
                <div key={c} className="rounded-lg border border-violet-400/20 bg-violet-400/[0.04] px-3 py-2 font-mono text-[12px] text-violet-200">
                  Calculator: {c}
                </div>
              ))}
            </div>
          )}
        </motion.div>
      )}
    </Card>
  )
}

function Mini({ l, v }: { l: string; v: ReactNode }) {
  return (
    <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] py-2">
      <div className="font-mono text-[14px] text-white/85">{v}</div>
      <div className="text-[10.5px] text-white/40">{l}</div>
    </div>
  )
}
