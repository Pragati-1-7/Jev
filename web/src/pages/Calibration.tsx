import clsx from 'clsx'
import { Fragment } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { useLab } from '../App'
import { Badge, Card, CardHeader, ChartTooltip, Explainer, Kpi, Legend, PageHeader } from '../components/ui'
import { ACTION_COLORS, fmt } from '../lib/lib'

export default function Calibration() {
  const { results: r } = useLab()
  const raw = r.calibration.raw
  const cal = r.calibration.calibrated
  const cls = r.classification
  const sel = r.calibration.selection

  const relCal = cal.bins.filter((b: any) => b.n >= 5).map((b: any) => ({ x: b.confidence, y: b.accuracy, n: b.n }))
  const relRaw = raw.bins.filter((b: any) => b.n >= 5).map((b: any) => ({ x: b.confidence, y: b.accuracy, n: b.n }))
  const hist = cal.confidence_hist.map((n: number, i: number) => ({ x: (i + 0.5) / 20, n }))

  return (
    <div>
      <PageHeader eyebrow="Can JEV's confidence be trusted?" title="Calibration: when JEV says 90%, it's right about 90% of the time.">
        Confidence is what decides escalation, so it has to mean something. Measured on {r.benchmark.test_states.toLocaleString()} decisions JEV made on
        companies it never saw, against the oracle's optimal action.
      </PageHeader>

      <div className="mb-6 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Kpi label="Expected calibration error" value={cal.ece} format={(v) => v.toFixed(3)} sub={<>uncalibrated {raw.ece.toFixed(3)} · target ≤ 0.05</>} />
        <Kpi label="Decision accuracy vs oracle" value={cls.accuracy * 100} format={(v) => `${v.toFixed(1)}%`} accent="#38bdf8" sub={<>macro-F1 {cls.macro_f1.toFixed(3)}</>} />
        <Kpi label="Brier score" value={cal.brier} format={(v) => v.toFixed(3)} accent="#a78bfa" sub={<>NLL {cal.nll.toFixed(3)}</>} />
        <Kpi label="Mean confidence" value={cal.mean_confidence * 100} format={(v) => `${v.toFixed(1)}%`} accent="#f5a524" sub={<>accuracy {fmt.pct(cal.accuracy)}</>} />
      </div>

      <div className="grid gap-6 xl:grid-cols-[1.3fr_1fr]">
        <Card>
          <CardHeader title="Reliability diagram" subtitle="Each point is a confidence bin (bins with fewer than 5 decisions hidden). On the diagonal = perfectly calibrated. Below = over-confident." />
          <div className="h-[340px]">
            <ResponsiveContainer>
              <ComposedChart margin={{ top: 10, right: 16, left: -8, bottom: 4 }}>
                <CartesianGrid />
                <XAxis type="number" dataKey="x" domain={[0, 1]} tickLine={false} axisLine={false} tickFormatter={(v) => `${v * 100}%`} />
                <YAxis type="number" domain={[0, 1]} tickLine={false} axisLine={false} tickFormatter={(v) => `${v * 100}%`} />
                <Tooltip content={<ChartTooltip formatter={(v: number) => fmt.pct(v)} labelFormatter={() => 'bin'} />} />
                <Line data={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} dataKey="y" stroke="#ffffff30" strokeDasharray="4 4" dot={false} isAnimationActive={false} />
                <Scatter
                  name="Uncalibrated"
                  data={relRaw}
                  dataKey="y"
                  fill="#f5a524"
                  line={{ stroke: '#f5a52480', strokeWidth: 1.5 }}
                />
                <Scatter
                  name={`Calibrated (${r.calibration.method})`}
                  data={relCal}
                  dataKey="y"
                  fill="#34d399"
                  line={{ stroke: '#34d399', strokeWidth: 2 }}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <Legend
            items={[
              { label: 'Perfect calibration', color: '#ffffff40' },
              { label: 'Uncalibrated', color: '#f5a524' },
              { label: `Calibrated (${r.calibration.method} scaling)`, color: '#34d399' },
            ]}
          />
        </Card>

        <div className="space-y-6">
          <Card>
            <CardHeader title="Confidence histogram" subtitle="JEV is decisive: most decisions are made with high confidence." />
            <div className="h-[150px]">
              <ResponsiveContainer>
                <BarChart data={hist} margin={{ left: -20, right: 4 }}>
                  <XAxis dataKey="x" tickLine={false} axisLine={false} tickFormatter={(v) => `${(v * 100).toFixed(0)}`} interval={3} />
                  <YAxis tickLine={false} axisLine={false} />
                  <Tooltip content={<ChartTooltip formatter={(v: number) => `${v} decisions`} labelFormatter={(l: number) => `≈ ${(l * 100).toFixed(0)}% confidence`} />} />
                  <Bar dataKey="n" name="decisions" fill="#34d399" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>
          <Card>
            <CardHeader
              title="Calibration method selection"
              subtitle={`Out-of-fold NLL on ${sel.n_states?.toLocaleString()} held-out states (lower is better). Never tuned on test.`}
            />
            <div className="space-y-2">
              {Object.entries(sel.oof_nll ?? {}).map(([m, v]: any) => {
                const max = Math.max(...(Object.values(sel.oof_nll) as number[]).filter(Number.isFinite))
                return (
                  <div key={m} className="grid grid-cols-[100px_1fr_60px] items-center gap-3 text-[12px]">
                    <span className={clsx('capitalize', m === sel.chosen ? 'text-white' : 'text-white/50')}>{m}</span>
                    <div className="h-2 rounded-full bg-white/[0.05]">
                      <div className="h-2 rounded-full" style={{ width: `${(v / max) * 100}%`, background: m === sel.chosen ? '#34d399' : '#ffffff30' }} />
                    </div>
                    <span className="text-right font-mono text-white/70">{v.toFixed(4)}</span>
                  </div>
                )
              })}
            </div>
            {sel.temperature && (
              <div className="mt-3 text-[11.5px] text-white/45">
                Fitted temperature T = <span className="font-mono text-white/75">{sel.temperature.toFixed(3)}</span>
              </div>
            )}
          </Card>
        </div>
      </div>

      <div className="mt-6 grid gap-6 xl:grid-cols-[1fr_1fr]">
        <Card>
          <CardHeader title="Confusion matrix" subtitle="Rows: the oracle's optimal action. Columns: what JEV chose." />
          <Confusion cm={cls.confusion} classes={cls.classes} />
        </Card>
        <Card>
          <CardHeader title="Per-action performance" />
          <table className="w-full text-[12.5px]">
            <thead>
              <tr className="text-left text-[11px] uppercase tracking-wider text-white/35">
                <th className="py-2 font-medium">Action</th>
                <th className="py-2 text-right font-medium">Precision</th>
                <th className="py-2 text-right font-medium">Recall</th>
                <th className="py-2 text-right font-medium">F1</th>
                <th className="py-2 text-right font-medium">Support</th>
              </tr>
            </thead>
            <tbody>
              {cls.classes.map((c: string) => {
                const p = cls.per_class[c]
                return (
                  <tr key={c} className="border-t border-white/[0.05]">
                    <td className="py-2">
                      <span className="font-mono text-[11.5px] font-semibold" style={{ color: ACTION_COLORS[c] }}>
                        {c}
                      </span>
                    </td>
                    <td className="py-2 text-right font-mono text-white/75">{p.precision.toFixed(3)}</td>
                    <td className="py-2 text-right font-mono text-white/75">{p.recall.toFixed(3)}</td>
                    <td className="py-2 text-right font-mono text-white">{p.f1.toFixed(3)}</td>
                    <td className="py-2 text-right font-mono text-white/45">{p.support}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          <div className="mt-4">
            <Explainer title="Known weakness">
              BRANCH has the lowest recall: JEV sometimes retrieves where branching would resolve ambiguity faster. The ambiguity signal it
              reads is noisy. This is the clearest target for a v3 feature (for example, an entailment-based contradiction detector).
            </Explainer>
          </div>
          <div className="mt-3">
            <Badge tone="neutral">
              Labels: oracle action given hidden state · {r.benchmark.test_states.toLocaleString()} states
            </Badge>
          </div>
        </Card>
      </div>
    </div>
  )
}

function Confusion({ cm, classes }: { cm: number[][]; classes: string[] }) {
  const max = Math.max(...cm.flat())
  return (
    <div className="overflow-x-auto">
      <div className="inline-grid gap-1" style={{ gridTemplateColumns: `90px repeat(${classes.length}, minmax(64px, 1fr))` }}>
        <div />
        {classes.map((c) => (
          <div key={c} className="pb-1 text-center font-mono text-[10.5px] text-white/45">
            {c}
          </div>
        ))}
        {cm.map((row, i) => (
          <Fragment key={i}>
            <div className="flex items-center font-mono text-[10.5px] text-white/45">
              {classes[i]}
            </div>
            {row.map((v, j) => {
              const rowSum = row.reduce((a, b) => a + b, 0) || 1
              const intensity = v / max
              return (
                <div
                  key={`${i}-${j}`}
                  className="grid h-14 place-items-center rounded-lg border border-white/[0.04] text-center"
                  style={{ background: i === j ? `rgba(52,211,153,${0.08 + intensity * 0.6})` : `rgba(251,113,133,${v ? 0.06 + intensity * 0.9 : 0.02})` }}
                >
                  <div>
                    <div className="font-mono text-[13px] text-white">{v}</div>
                    <div className="text-[10px] text-white/45">{((v / rowSum) * 100).toFixed(0)}%</div>
                  </div>
                </div>
              )
            })}
          </Fragment>
        ))}
      </div>
    </div>
  )
}
