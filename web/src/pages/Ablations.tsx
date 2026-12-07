import clsx from 'clsx'
import { Fragment } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { useLab } from '../App'
import { Badge, Card, CardHeader, ChartTooltip, Explainer, PageHeader } from '../components/ui'
import { fmt } from '../lib/lib'

export default function Ablations() {
  const { results: r } = useLab()
  const A = r.ablations
  const labels = A.labels
  const baseQ = r.summary.selfgate.quality.mean

  return (
    <div>
      <PageHeader eyebrow="Ablations & generalization" title="What actually makes JEV work?">
        Each design choice removed in turn and re-measured on the held-out companies. Results that don't hold up under ablation don't
        belong on a resume.
      </PageHeader>

      <div className="grid gap-6 xl:grid-cols-[1.2fr_1fr]">
        <Card>
          <CardHeader
            title="Training signal: imitation vs hindsight"
            subtitle="The original design copied the LLM's decisions. Hindsight relabeling learns the optimal decision instead, and DAgger fixes compounding errors."
          />
          <div className="space-y-3">
            {labels.map((l: any, i: number) => (
              <div
                key={l.key}
                className={clsx('rounded-xl border p-3.5', i === labels.length - 1 ? 'border-jev/30 bg-jev/[0.05]' : 'border-white/[0.06] bg-white/[0.015]')}
              >
                <div className="flex items-center justify-between">
                  <span className="text-[13px] font-medium text-white/90">{l.variant}</span>
                  {i === labels.length - 1 && <Badge tone="good">shipped</Badge>}
                </div>
                <div className="mt-2.5 grid grid-cols-4 gap-3 text-[11.5px]">
                  <Metric label="Quality" value={l.quality.toFixed(3)} bar={l.quality} />
                  <Metric label="Agrees with oracle" value={fmt.pct(l.oracle_agreement)} bar={l.oracle_agreement} />
                  <Metric label="Wasted ops" value={l.unnecessary_ops.toFixed(2)} bar={l.unnecessary_ops / 2} bad />
                  <Metric label="Cost" value={fmt.usd(l.cost_usd, 4)} />
                </div>
              </div>
            ))}
          </div>
          <div className="mt-4">
            <Explainer title="Key insight">
              An imitation-trained gate can at best copy its teacher's waste. Labeling each state with the action that turned out to be optimal
              lets a 0.6ms model beat the LLM it learned from (LLM self-gate quality: {baseQ.toFixed(3)}).
            </Explainer>
          </div>
        </Card>

        <Card>
          <CardHeader title="DAgger rounds" subtitle="Each round: JEV acts, its own visited states are relabeled, the model retrains." />
          <div className="h-[230px]">
            <ResponsiveContainer>
              <LineChart data={r.training.dagger} margin={{ left: -12, right: 10, top: 6 }}>
                <CartesianGrid vertical={false} />
                <XAxis dataKey="round" tickLine={false} axisLine={false} tickFormatter={(v) => `R${v}`} />
                <YAxis domain={['auto', 1]} tickLine={false} axisLine={false} tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
                <Tooltip content={<ChartTooltip formatter={(v: number) => fmt.pct(v)} labelFormatter={(l: number) => `Round ${l}`} />} />
                <Line dataKey="onpolicy_val_acc" name="On-policy validation accuracy" stroke="#34d399" strokeWidth={2.2} dot={{ r: 3.5 }} />
                <Line dataKey="train_acc" name="Train accuracy" stroke="#ffffff50" strokeWidth={1.5} strokeDasharray="4 4" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-2 flex flex-wrap gap-2 text-[11.5px] text-white/45">
            {r.training.dagger.map((d: any) => (
              <Badge key={d.round}>
                R{d.round}: {d.dataset_size.toLocaleString()} states
              </Badge>
            ))}
          </div>
        </Card>
      </div>

      <div className="mt-6 grid gap-6 xl:grid-cols-2">
        <Card>
          <CardHeader title="Feature-group ablation" subtitle="Retrain without one group of state features. A big drop means JEV depends on that signal." />
          <div className="h-[250px]">
            <ResponsiveContainer>
              <BarChart data={A.features} margin={{ left: -10, right: 8 }}>
                <CartesianGrid vertical={false} />
                <XAxis dataKey="group" tickLine={false} axisLine={false} interval={0} tick={{ fontSize: 10 }} />
                <YAxis domain={[0.5, 1]} tickLine={false} axisLine={false} />
                <Tooltip content={<ChartTooltip formatter={(v: number) => v.toFixed(3)} />} />
                <Bar dataKey="quality" name="Answer quality" radius={[6, 6, 0, 0]} maxBarSize={42}>
                  {A.features.map((f: any, i: number) => (
                    <Cell key={i} fill={i === 0 ? '#34d399' : f.quality < A.features[0].quality - 0.03 ? '#fb7185' : '#64748b'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <Explainer>
            Removing evidence signals or question priors collapses quality. Progress counters and tool state are largely redundant, so a
            future JEV can be even smaller.
          </Explainer>
        </Card>

        <Card>
          <CardHeader title="Learning curve" subtitle="How many labeled states does JEV need?" />
          <div className="h-[250px]">
            <ResponsiveContainer>
              <LineChart data={A.learning_curve} margin={{ left: -10, right: 12 }}>
                <CartesianGrid vertical={false} />
                <XAxis dataKey="n_states" scale="log" type="number" domain={['dataMin', 'dataMax']} tickLine={false} axisLine={false} tickFormatter={fmt.big} />
                <YAxis domain={[0.7, 1]} tickLine={false} axisLine={false} />
                <Tooltip content={<ChartTooltip formatter={(v: number) => v.toFixed(3)} labelFormatter={(l: number) => `${l.toLocaleString()} states`} />} />
                <Line dataKey="accuracy" name="Decision accuracy" stroke="#38bdf8" strokeWidth={2} dot={{ r: 3 }} />
                <Line dataKey="quality" name="Answer quality" stroke="#34d399" strokeWidth={2} dot={{ r: 3 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <Explainer>
            JEV is data-efficient: a few hundred labeled states already give most of the quality. That makes porting to a new domain cheap.
          </Explainer>
        </Card>
      </div>

      <div className="mt-6 grid gap-6 xl:grid-cols-[1.3fr_1fr]">
        <Card>
          <CardHeader title="Model size: S / M / L" subtitle="Bigger isn't better here. M is the sweet spot of accuracy, calibration and latency." />
          <table className="w-full text-[12.5px]">
            <thead>
              <tr className="text-left text-[11px] uppercase tracking-wider text-white/35">
                {['Size', 'Trees', 'Leaves', 'Depth', 'Accuracy', 'ECE', 'p50 latency', 'Quality'].map((h) => (
                  <th key={h} className="py-2 pr-2 font-medium">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {A.size.map((s: any) => (
                <tr key={s.size} className={clsx('border-t border-white/[0.05]', s.size === 'M' && 'bg-jev/[0.04]')}>
                  <td className="py-2 pr-2 font-mono font-semibold text-white">
                    {s.size} {s.size === 'M' && <Badge tone="good">shipped</Badge>}
                  </td>
                  <td className="py-2 pr-2 font-mono text-white/70">{s.trees}</td>
                  <td className="py-2 pr-2 font-mono text-white/70">{s.leaves.toLocaleString()}</td>
                  <td className="py-2 pr-2 font-mono text-white/70">{s.params.max_depth}</td>
                  <td className="py-2 pr-2 font-mono text-white/85">{fmt.pct(s.accuracy)}</td>
                  <td className="py-2 pr-2 font-mono text-white/85">{s.ece.toFixed(3)}</td>
                  <td className="py-2 pr-2 font-mono text-white/85">{fmt.ms(s.latency.p50_ms)}</td>
                  <td className="py-2 pr-2 font-mono text-white/85">{s.quality.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>

        <Card>
          <CardHeader title="Cross-sector generalization" subtitle="Train on one sector, test on another. Decision accuracy vs the oracle." />
          <Generalization gen={r.generalization} />
        </Card>
      </div>
    </div>
  )
}

function Metric({ label, value, bar, bad }: { label: string; value: string; bar?: number; bad?: boolean }) {
  return (
    <div>
      <div className="font-mono text-[13px] text-white">{value}</div>
      <div className="text-[10.5px] text-white/40">{label}</div>
      {bar !== undefined && (
        <div className="mt-1 h-1 rounded-full bg-white/[0.06]">
          <div className="h-1 rounded-full" style={{ width: `${Math.min(bar, 1) * 100}%`, background: bad ? '#f5a524' : '#34d399' }} />
        </div>
      )}
    </div>
  )
}

function Generalization({ gen }: { gen: any[] }) {
  const sectors = ['Technology', 'Industrials']
  const cell = (tr: string, te: string) => gen.find((g) => g.train === tr && g.test === te)
  return (
    <div>
      <div className="grid grid-cols-[110px_1fr_1fr] gap-2 text-[11.5px]">
        <div className="flex items-end pb-1 text-[10.5px] text-white/35">train ↓ / test →</div>
        {sectors.map((s) => (
          <div key={s} className="pb-1 text-center text-white/50">
            {s}
          </div>
        ))}
        {sectors.map((tr) => (
          <Fragment key={tr}>
            <div className="flex items-center text-white/50">
              {tr}
            </div>
            {sectors.map((te) => {
              const c = cell(tr, te)
              return (
                <div
                  key={tr + te}
                  className={clsx('rounded-xl border p-3 text-center', c.in_domain ? 'border-white/10 bg-white/[0.03]' : 'border-sky-400/25 bg-sky-400/[0.06]')}
                >
                  <div className="font-mono text-[18px] text-white">{fmt.pct(c.accuracy)}</div>
                  <div className="text-[10.5px] text-white/40">quality {c.quality.toFixed(3)}</div>
                  <div className="mt-1 text-[9.5px] uppercase tracking-wider text-white/30">{c.in_domain ? 'in-domain' : 'transfer'}</div>
                </div>
              )
            })}
          </Fragment>
        ))}
      </div>
      <div className="mt-4">
        <Explainer>
          Transfer cells stay close to in-domain cells: JEV learns the structure of evidence sufficiency, not sector-specific trivia, because
          its inputs are sector-agnostic structured features.
        </Explainer>
      </div>
    </div>
  )
}
