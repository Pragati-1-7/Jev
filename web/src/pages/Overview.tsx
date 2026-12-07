import { motion } from 'framer-motion'
import { ArrowRight, CheckCircle2, Cpu, Sparkles, XCircle, Zap } from 'lucide-react'
import { navigate, useLab } from '../App'
import { Badge, Card, CardHeader, Kpi } from '../components/ui'
import { fmt } from '../lib/lib'

export default function Overview() {
  const { results: r } = useLab()
  const S = r.summary
  const B = S.selfgate
  const C = S.jevgate
  const costCut = 1 - C.cost_usd.mean / B.cost_usd.mean
  const latCut = 1 - C.latency_ms.mean / B.latency_ms.mean
  const qDelta = C.quality.mean - B.quality.mean
  const wasteCut = 1 - C.unnecessary_ops.mean / Math.max(B.unnecessary_ops.mean, 1e-9)
  const eff = r.efficiency
  const supported = r.hypotheses.filter((h: any) => h.supported).length

  return (
    <div>
      {/* Hero */}
      <section className="card grid-bg relative mb-6 overflow-hidden p-8 lg:p-10">
        <div className="pointer-events-none absolute -right-24 -top-24 h-80 w-80 rounded-full bg-jev/20 blur-3xl" />
        <div className="relative grid gap-10 lg:grid-cols-[1.15fr_1fr]">
          <div>
            <div className="mb-4 flex flex-wrap gap-2">
              <Badge tone="good">
                <Sparkles size={11} /> {supported}/6 hypotheses supported
              </Badge>
              <Badge>{r.benchmark.n_tasks} tasks · {r.meta.eval_seeds.length} seeds · paired tests</Badge>
            </div>
            <h1 className="text-[38px] font-semibold leading-[1.08] tracking-[-0.03em] text-white lg:text-[46px]">
              Stop paying an LLM <br />
              to decide <span className="text-gradient">what to do next.</span>
            </h1>
            <p className="mt-5 max-w-xl text-[15px] leading-relaxed text-white/60">
              Adaptive chain-of-thought agents ask a frontier LLM, at every step, whether to retrieve, calculate,
              branch or stop. <b className="text-white/85">JEV</b> is a {eff.model_trees}-tree calibrated classifier that makes that call in{' '}
              <b className="text-white/85">{fmt.ms(eff.jev_decision_latency.p50_ms)}</b>, explains every decision, and hands back to the
              LLM only when it is unsure.
            </p>
            <div className="mt-7 flex flex-wrap gap-3">
              <button
                onClick={() => navigate('race')}
                className="group inline-flex items-center gap-2 rounded-xl bg-jev px-4 py-2.5 text-[13px] font-semibold text-ink-950 transition hover:brightness-110"
              >
                Watch the live race <ArrowRight size={15} className="transition group-hover:translate-x-0.5" />
              </button>
              <button
                onClick={() => navigate('results')}
                className="inline-flex items-center gap-2 rounded-xl border border-white/12 bg-white/[0.04] px-4 py-2.5 text-[13px] font-medium text-white/85 hover:bg-white/[0.07]"
              >
                See the evidence
              </button>
            </div>
          </div>
          <Architecture />
        </div>
      </section>

      {/* KPIs */}
      <div className="mb-6 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Kpi
          label="Cost per query"
          value={C.cost_usd.mean}
          format={(v) => fmt.usd(v, 4)}
          delta={`−${fmt.pct(costCut, 0)}`}
          deltaGood
          sub={<>vs {fmt.usd(B.cost_usd.mean, 4)} with LLM self-gating</>}
        />
        <Kpi
          label="End-to-end latency"
          value={C.latency_ms.mean / 1000}
          format={(v) => `${v.toFixed(2)}s`}
          delta={`−${fmt.pct(latCut, 0)}`}
          deltaGood
          accent="#38bdf8"
          sub={<>vs {fmt.ms(B.latency_ms.mean)} · JEV's own time included</>}
        />
        <Kpi
          label="Answer quality"
          value={C.quality.mean * 100}
          format={(v) => `${v.toFixed(1)}`}
          delta={`${qDelta >= 0 ? '+' : ''}${(qDelta * 100).toFixed(1)} pts`}
          deltaGood={qDelta >= -0.01}
          accent="#a78bfa"
          sub={<>Oracle ceiling {(S.oracle.quality.mean * 100).toFixed(1)}</>}
        />
        <Kpi
          label="Wasted operations"
          value={C.unnecessary_ops.mean}
          format={(v) => v.toFixed(2)}
          delta={`−${fmt.pct(wasteCut, 0)}`}
          deltaGood
          accent="#f5a524"
          sub={<>per query, vs {B.unnecessary_ops.mean.toFixed(2)} for the LLM</>}
        />
      </div>

      <div className="grid gap-6 xl:grid-cols-[1.35fr_1fr]">
        <Card>
          <CardHeader
            title="Hypothesis scoreboard"
            subtitle="Pre-registered claims, tested on held-out companies with paired Wilcoxon tests and 4,000-sample bootstrap CIs."
            right={<Badge tone="good">{supported} / 6</Badge>}
          />
          <div className="divide-y divide-white/[0.06]">
            {r.hypotheses.map((h: any, i: number) => (
              <motion.div
                key={h.id}
                initial={{ opacity: 0, x: -6 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: 0.05 * i }}
                className="flex items-center gap-4 py-3"
              >
                <span className="w-7 font-mono text-[12px] text-white/40">{h.id}</span>
                {h.supported ? (
                  <CheckCircle2 size={17} className="shrink-0 text-jev" />
                ) : (
                  <XCircle size={17} className="shrink-0 text-rose-400" />
                )}
                <div className="min-w-0 flex-1">
                  <div className="text-[13px] font-medium text-white/90">{h.title}</div>
                  <div className="truncate text-[11.5px] text-white/40">{h.test}</div>
                </div>
                <HypothesisStat h={h} />
              </motion.div>
            ))}
          </div>
        </Card>

        <div className="grid gap-6">
          <Card>
            <CardHeader title="At a million queries a day" subtitle="Projected from the measured per-query means." icon={<Zap size={14} />} />
            <div className="grid grid-cols-2 gap-4">
              <BigStat label="Saved per day" value={`$${fmt.big(eff.saving_per_million_usd)}`} />
              <BigStat label="Compute-hours saved" value={fmt.big(eff.latency_saved_hours_per_million)} />
              <BigStat label="Gate decision speed-up" value={`${fmt.big(eff.speedup_per_decision)}×`} />
              <BigStat label="JEV model size" value={`${fmt.big(eff.model_leaves)} leaves`} />
            </div>
          </Card>
          <Card>
            <CardHeader title="What makes this different" icon={<Cpu size={14} />} />
            <ul className="space-y-2.5 text-[12.5px] leading-relaxed text-white/60">
              <li>
                <b className="text-white/85">Hindsight relabeling + DAgger.</b> JEV learns what the optimal action <i>was</i>, not what the LLM did,
                so it can beat its teacher.
              </li>
              <li>
                <b className="text-white/85">Calibrated, then trusted.</b> Isotonic calibration on unseen companies; confidence drives escalation.
              </li>
              <li>
                <b className="text-white/85">Every decision is explained.</b> Exact TreeSHAP attributions for each step, live.
              </li>
              <li>
                <b className="text-white/85">Controlled science.</b> Same loop, tools and synthesizer. The gate is the only variable.
              </li>
            </ul>
          </Card>
        </div>
      </div>
    </div>
  )
}

function BigStat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3.5">
      <div className="text-[20px] font-semibold tracking-tight text-white">{value}</div>
      <div className="mt-0.5 text-[11.5px] text-white/45">{label}</div>
    </div>
  )
}

function HypothesisStat({ h }: { h: any }) {
  const res = h.result
  if (h.id === 'H6')
    return (
      <div className="text-right">
        <div className="font-mono text-[13px] text-white">ECE {res.ece.toFixed(3)}</div>
        <div className="text-[11px] text-white/40">raw {res.ece_raw.toFixed(3)}</div>
      </div>
    )
  const good = h.id === 'H4' || h.id === 'H5' ? res.diff >= 0 : res.diff < 0
  return (
    <div className="text-right">
      <div className={`font-mono text-[13px] ${good ? 'text-emerald-300' : 'text-amber-300'}`}>{fmt.signedPct(res.rel_change)}</div>
      <div className="text-[11px] text-white/40">{h.id === 'H4' || h.id === 'H5' ? `CI low ${res.ci_low.toFixed(3)}` : fmt.p(res.p_value)}</div>
    </div>
  )
}

function Architecture() {
  const node = 'fill-[#12151a] stroke-white/15'
  return (
    <div className="relative">
      <svg viewBox="0 0 420 330" className="h-full w-full">
        <defs>
          <linearGradient id="jevg" x1="0" x2="1">
            <stop offset="0" stopColor="#34d399" stopOpacity="0.25" />
            <stop offset="1" stopColor="#34d399" stopOpacity="0.05" />
          </linearGradient>
        </defs>
        {/* flows */}
        <g fill="none" strokeWidth="1.5">
          <path d="M210 52 V86" stroke="#ffffff30" className="flow-line" />
          <path d="M210 128 V160" stroke="#34d399" className="flow-line" />
          <path d="M150 182 H96" stroke="#38bdf8" className="flow-line" />
          <path d="M270 182 H324" stroke="#f5a52499" className="flow-line" strokeDasharray="3 6" />
          <path d="M210 204 V236" stroke="#34d399" className="flow-line" />
          <path d="M60 204 V258 H150" stroke="#ffffff25" className="flow-line" />
          <path d="M120 258 C 30 258 30 108 150 108" stroke="#ffffff18" className="flow-line" />
          <path d="M210 278 V300" stroke="#ffffff30" className="flow-line" />
        </g>
        {/* nodes */}
        <g fontFamily="Inter Variable" fontSize="11">
          <rect x="150" y="18" width="120" height="34" rx="9" className={node} />
          <text x="210" y="39" textAnchor="middle" fill="#e6e8eb">Research question</text>

          <rect x="150" y="86" width="120" height="42" rx="9" className={node} />
          <text x="210" y="104" textAnchor="middle" fill="#e6e8eb">State extractor</text>
          <text x="210" y="118" textAnchor="middle" fill="#7d8592" fontSize="9.5">15 structured features</text>

          <rect x="150" y="160" width="120" height="44" rx="10" fill="url(#jevg)" stroke="#34d399" strokeOpacity="0.6" />
          <text x="210" y="179" textAnchor="middle" fill="#6ee7b7" fontWeight="600">JEV gate</text>
          <text x="210" y="194" textAnchor="middle" fill="#7d8592" fontSize="9.5">calibrated · {`<1ms`}</text>

          <rect x="324" y="160" width="84" height="44" rx="10" className={node} strokeDasharray="3 3" />
          <text x="366" y="179" textAnchor="middle" fill="#f5c46b">LLM</text>
          <text x="366" y="194" textAnchor="middle" fill="#7d8592" fontSize="9.5">if unsure</text>
          <text x="297" y="174" textAnchor="middle" fill="#7d8592" fontSize="9">escalate</text>

          <rect x="12" y="160" width="84" height="44" rx="10" className={node} />
          <text x="54" y="177" textAnchor="middle" fill="#7dd3fc">Tools</text>
          <text x="54" y="192" textAnchor="middle" fill="#7d8592" fontSize="9">retrieve · calc · branch</text>

          <rect x="150" y="236" width="120" height="42" rx="9" className={node} />
          <text x="210" y="254" textAnchor="middle" fill="#e6e8eb">Synthesizer</text>
          <text x="210" y="268" textAnchor="middle" fill="#7d8592" fontSize="9.5">on STOP</text>

          <text x="210" y="318" textAnchor="middle" fill="#a7f3d0" fontWeight="600">Grounded answer</text>
          <text x="34" y="128" fill="#7d8592" fontSize="9">loop</text>
        </g>
      </svg>
    </div>
  )
}
