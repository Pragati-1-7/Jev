import { useState } from 'react'
import {
  CartesianGrid,
  ComposedChart,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts'
import { useLab } from '../App'
import { Badge, Card, CardHeader, ChartTooltip, Explainer, Legend, PageHeader } from '../components/ui'
import { COND_COLORS, fmt } from '../lib/lib'

export default function Frontier() {
  const { results: r } = useLab()
  const F: any[] = r.escalation.frontier
  const [i, setI] = useState(0)
  const cur = F[i]
  const S = r.summary
  const refs = ['vanilla', 'selfgate', 'oracle'].map((c) => ({
    c,
    cost: S[c].cost_usd.mean,
    quality: S[c].quality.mean,
    name: r.conditions[c].label,
  }))
  const line = F.map((f) => ({ cost: f.cost_usd, quality: f.quality, tau: f.tau }))
  const sel = r.escalation.selection

  return (
    <div>
      <PageHeader eyebrow="Confidence-aware cascade" title="When should JEV ask the LLM for help?">
        Sweeping the escalation threshold τ trades cost against quality: when JEV's calibrated confidence falls below τ, that single decision
        goes to the LLM instead. τ = 0 means JEV alone; τ = 1 means the LLM decides everything.
      </PageHeader>

      <div className="grid gap-6 xl:grid-cols-[1.6fr_1fr]">
        <Card>
          <CardHeader title="Cost–quality frontier" subtitle="Each dot on the green curve is one τ. Reference systems are plotted for scale." />
          <div className="h-[380px]">
            <ResponsiveContainer>
              <ComposedChart margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                <CartesianGrid />
                <XAxis
                  type="number"
                  dataKey="cost"
                  name="Cost"
                  tickFormatter={(v) => `$${v.toFixed(3)}`}
                  tickLine={false}
                  axisLine={false}
                  domain={[0, 'dataMax']}
                  label={{ value: 'cost per query →', position: 'insideBottomRight', offset: -4, fill: '#5b6370', fontSize: 11 }}
                />
                <YAxis
                  type="number"
                  dataKey="quality"
                  name="Quality"
                  domain={[0, 1]}
                  tickLine={false}
                  axisLine={false}
                  width={44}
                  label={{ value: 'quality ↑', angle: -90, position: 'insideLeft', fill: '#5b6370', fontSize: 11 }}
                />
                <ZAxis range={[60, 60]} />
                <Tooltip
                  content={({ active, payload }: any) =>
                    active && payload?.length ? (
                      <div className="rounded-xl border border-white/10 bg-ink-800/95 px-3 py-2 text-[12px]">
                        <div className="font-medium text-white">
                          {payload[0].payload.name ?? `JEV, τ = ${payload[0].payload.tau.toFixed(2)}`}
                        </div>
                        <div className="text-white/60">
                          {fmt.usd(payload[0].payload.cost, 4)} · quality {payload[0].payload.quality.toFixed(3)}
                        </div>
                      </div>
                    ) : null
                  }
                />
                <Line data={line} dataKey="quality" stroke="#34d399" strokeWidth={2} dot={false} isAnimationActive={false} type="monotone" />
                <Scatter data={line} fill="#34d399" />
                {refs.map((p) => (
                  <Scatter key={p.c} data={[p]} fill={COND_COLORS[p.c]} shape="diamond" />
                ))}
                <Scatter data={[{ cost: cur.cost_usd, quality: cur.quality, tau: cur.tau }]} fill="#fff" shape="star" />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <Legend
            items={[
              { label: 'JEV at each τ', color: '#34d399' },
              { label: 'Vanilla', color: COND_COLORS.vanilla },
              { label: 'LLM Self-Gate', color: COND_COLORS.selfgate },
              { label: 'Oracle', color: COND_COLORS.oracle },
              { label: 'Selected τ', color: '#ffffff' },
            ]}
          />
        </Card>

        <div className="space-y-6">
          <Card>
            <CardHeader title="Pick a threshold" right={<Badge tone="info">τ = {cur.tau.toFixed(2)}</Badge>} />
            <input type="range" min={0} max={F.length - 1} step={1} value={i} onChange={(e) => setI(+e.target.value)} className="w-full" />
            <div className="mt-1 flex justify-between text-[10.5px] text-white/35">
              <span>JEV only</span>
              <span>LLM only</span>
            </div>
            <div className="mt-5 grid grid-cols-2 gap-3">
              <Stat label="Escalated decisions" value={fmt.pct(cur.escalation_rate)} />
              <Stat label="Quality" value={cur.quality.toFixed(3)} />
              <Stat label="Cost / query" value={fmt.usd(cur.cost_usd, 4)} />
              <Stat label="Latency" value={fmt.ms(cur.latency_ms)} />
            </div>
          </Card>
          <Card>
            <CardHeader title="Escalation rate vs τ" />
            <div className="h-[150px]">
              <ResponsiveContainer>
                <LineChart data={F} margin={{ left: -18, right: 8 }}>
                  <CartesianGrid vertical={false} />
                  <XAxis dataKey="tau" tickLine={false} axisLine={false} tickFormatter={(v) => v.toFixed(1)} />
                  <YAxis tickLine={false} axisLine={false} tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
                  <Tooltip content={<ChartTooltip formatter={(v: number) => fmt.pct(v)} labelFormatter={(l: number) => `τ = ${l}`} />} />
                  <Line dataKey="escalation_rate" name="escalated" stroke="#38bdf8" strokeWidth={2} dot={{ r: 2.5 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </div>
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader title="What the frontier says" />
          <div className="space-y-3 text-[13px] leading-relaxed text-white/65">
            <p>
              On the calibration split, the threshold that minimises cost while matching the LLM's quality is{' '}
              <b className="text-white">τ* = {r.escalation.tau_star.toFixed(2)}</b>
              {r.escalation.tau_star === 0 ? ': escalation never paid for itself.' : '.'} JEV, trained on hindsight labels, is already a better
              judge of "enough evidence" than the LLM it would defer to, so handing decisions back mostly adds cost.
            </p>
            <p>
              That is why C+ uses a <b className="text-white">pre-declared safety setting (τ = {r.escalation.tau})</b> rather than a tuned one:
              it shows what a cautious deployment pays for a human-auditable fallback path.
            </p>
          </div>
        </Card>
        <Card>
          <CardHeader title="Threshold selection on the calibration split" subtitle={`Target: match the LLM self-gate's quality (${sel.target_quality.toFixed(3)}) at the lowest cost.`} />
          <table className="w-full text-[12.5px]">
            <thead>
              <tr className="text-left text-[11px] uppercase tracking-wider text-white/35">
                <th className="py-1.5 font-medium">τ</th>
                <th className="py-1.5 text-right font-medium">Quality</th>
                <th className="py-1.5 text-right font-medium">Cost</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {sel.candidates.map((c: any) => (
                <tr key={c.tau} className="border-t border-white/[0.05]">
                  <td className="py-1.5 font-mono text-white/70">{c.tau.toFixed(2)}</td>
                  <td className="py-1.5 text-right font-mono text-white/70">{c.quality.toFixed(3)}</td>
                  <td className="py-1.5 text-right font-mono text-white/70">{fmt.usd(c.cost_usd, 4)}</td>
                  <td className="py-1.5 text-right">{c.tau === r.escalation.tau_star && <Badge tone="good">τ*</Badge>}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="mt-4">
            <Explainer>The threshold is chosen without looking at test data, so the frontier on the left is an honest out-of-sample estimate.</Explainer>
          </div>
        </Card>
      </div>
    </div>
  )
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
      <div className="font-mono text-[17px] text-white">{value}</div>
      <div className="text-[11px] text-white/40">{label}</div>
    </div>
  )
}
