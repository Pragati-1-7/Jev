import { Database, FlaskConical, Play, Ruler, ShieldAlert, Terminal } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useLab } from '../App'
import { Badge, Card, CardHeader, PageHeader, Spinner } from '../components/ui'
import { api, fmt, QTYPE_LABEL } from '../lib/lib'

export default function Methodology() {
  const { results: r, reload } = useLab()
  const b = r.benchmark
  const cm = r.cost_model
  const totalStage = r.meta.stages.reduce((a: number, s: any) => a + s.seconds, 0)

  return (
    <div>
      <PageHeader eyebrow="Methodology · reproducibility · limitations" title="How the evidence was produced.">
        Everything on this dashboard comes from one command and one seed. Here is exactly what was run, what was assumed, and what it does not
        prove.
      </PageHeader>

      <div className="grid gap-6 xl:grid-cols-2">
        <Card>
          <CardHeader icon={<Database size={14} />} title="FinTrace benchmark" subtitle={`${b.n_tasks} equity-research tasks · 12 companies · 2 sectors · 5 question types`} />
          <table className="w-full text-[12.5px]">
            <thead>
              <tr className="text-left text-[11px] uppercase tracking-wider text-white/35">
                <th className="py-1.5 font-medium">Type</th>
                <th className="py-1.5 text-right font-medium">Tasks</th>
                <th className="py-1.5 text-right font-medium">Evidence needed</th>
                <th className="py-1.5 text-right font-medium">Needs calc</th>
                <th className="py-1.5 text-right font-medium">Ambiguity</th>
                <th className="py-1.5 text-right font-medium">Retrieval precision</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(b.question_types).map(([q, v]: any) => (
                <tr key={q} className="border-t border-white/[0.05]">
                  <td className="py-1.5 text-white/75">{QTYPE_LABEL[q]}</td>
                  <td className="py-1.5 text-right font-mono text-white/60">{v.count}</td>
                  <td className="py-1.5 text-right font-mono text-white/60">{v.avg_required.toFixed(1)}</td>
                  <td className="py-1.5 text-right font-mono text-white/60">{fmt.pct(v.compute_rate, 0)}</td>
                  <td className="py-1.5 text-right font-mono text-white/60">{v.avg_ambiguity.toFixed(2)}</td>
                  <td className="py-1.5 text-right font-mono text-white/60">{fmt.pct(v.avg_precision, 0)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="mt-4 grid grid-cols-3 gap-2 text-[11.5px]">
            {(['train', 'calib', 'test'] as const).map((s) => (
              <div key={s} className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
                <div className="text-[10.5px] uppercase tracking-wider text-white/40">{s}</div>
                <div className="mt-1 font-mono text-white">{b.split_sizes[s]} tasks</div>
                <div className="mt-1 text-white/45">{b.splits[s].join(' · ')}</div>
              </div>
            ))}
          </div>
          <p className="mt-3 text-[12px] leading-relaxed text-white/50">
            Splits are company-level, so no company's filings leak across train, calibration and test. Every task carries hidden ground truth
            (evidence needed, calculation needed, ambiguity, retrieval difficulty) visible only to the oracle and the scorer.
          </p>
        </Card>

        <Card>
          <CardHeader icon={<Ruler size={14} />} title="Cost & latency model" subtitle={`LLM calls priced at ${cm.pricing_reference}`} />
          <div className="grid grid-cols-2 gap-2 text-[12px]">
            {[
              ['Input tokens', `$${cm.price_in_per_mtok.toFixed(2)} / 1M`],
              ['Output tokens', `$${cm.price_out_per_mtok.toFixed(2)} / 1M`],
              ['Time to first token', `${cm.ttft_ms} ms`],
              ['Prefill', `${cm.prefill_ms_per_token} ms / token`],
              ['Decode', `${cm.decode_ms_per_token} ms / token`],
              ['Retrieval call', `${cm.retrieval_ms} ms`],
              ['Step ceiling', `${cm.max_steps} steps`],
              ['JEV latency', 'measured, not modeled'],
            ].map(([k, v]) => (
              <div key={k} className="flex justify-between rounded-lg border border-white/[0.05] bg-white/[0.015] px-3 py-2">
                <span className="text-white/50">{k}</span>
                <span className="font-mono text-white/85">{v}</span>
              </div>
            ))}
          </div>
          <p className="mt-3 text-[12px] leading-relaxed text-white/50">
            The self-gate is charged one LLM call per decision at the current context size (state JSON + instructions). Both conditions pay
            for the same final synthesis call. JEV's per-decision time is the wall-clock of the real classifier on this machine.
          </p>
        </Card>

        <Card>
          <CardHeader icon={<FlaskConical size={14} />} title="Pipeline" subtitle={`Last run ${new Date(r.meta.generated_at).toLocaleString()} · ${r.meta.runtime_seconds}s · Python ${r.meta.python}`} />
          <div className="space-y-1.5">
            {r.meta.stages.map((s: any, i: number) => (
              <div key={s.stage} className="grid grid-cols-[22px_1fr_90px_52px] items-center gap-2 text-[12px]">
                <span className="font-mono text-white/30">{i + 1}</span>
                <span className="text-white/75">{s.stage}</span>
                <div className="h-1.5 rounded-full bg-white/[0.05]">
                  <div className="h-1.5 rounded-full bg-jev/70" style={{ width: `${(s.seconds / totalStage) * 100}%` }} />
                </div>
                <span className="text-right font-mono text-white/45">{s.seconds}s</span>
              </div>
            ))}
          </div>
          <RerunPanel onDone={reload} />
        </Card>

        <Card>
          <CardHeader icon={<ShieldAlert size={14} />} title="Assumptions & limitations" subtitle="What a careful reviewer should know." />
          <ul className="space-y-2.5 text-[12.5px] leading-relaxed text-white/60">
            <li>
              <b className="text-white/85">The environment is simulated.</b> Retrieval outcomes and the LLM self-gate's behaviour come from an
              explicit, seeded model (deliberation habit, noisy self-assessment, over-retrieval, occasional missed calculations). JEV itself is a
              real trained model. The Live Race can swap the simulated gate for a <i>real</i> local LLM via Ollama.
            </li>
            <li>
              <b className="text-white/85">The corpus is synthetic.</b> Passages are generated and labelled as such. Pointing the same
              pipeline at SEC EDGAR filings is the next step; the retrieval layer (FAISS) already exists in this repo.
            </li>
            <li>
              <b className="text-white/85">The oracle uses hidden state.</b> It is the labeller and the upper bound, never a deployable
              policy. JEV only ever sees the 15 observable features.
            </li>
            <li>
              <b className="text-white/85">Quality is a model of correctness</b> (evidence coverage × calculation × ambiguity resolution ×
              distraction penalty), not a human or LLM-judge grade.
            </li>
          </ul>
        </Card>
      </div>

      <Card className="mt-6">
        <CardHeader icon={<Terminal size={14} />} title="Reproduce everything" />
        <pre className="overflow-x-auto rounded-xl border border-white/[0.06] bg-ink-900 p-4 font-mono text-[12px] leading-relaxed text-white/75">{`uv sync                                   # Python deps
uv run python -m jev_cot.lab.pipeline     # full experiment  -> artifacts/lab/results.json
cd web && npm install && npm run build    # dashboard
uv run jev-lab                            # serve API + UI on http://localhost:8000
uv run pytest tests/test_lab.py           # engine tests`}</pre>
      </Card>
    </div>
  )
}

function RerunPanel({ onDone }: { onDone: () => void }) {
  const [running, setRunning] = useState(false)
  const [log, setLog] = useState<string[]>([])
  const [err, setErr] = useState<string | null>(null)
  const timer = useRef<number>(0)

  const poll = () => {
    api('/api/experiment/status').then((s: any) => {
      setLog(s.log)
      setErr(s.error)
      if (s.running) timer.current = window.setTimeout(poll, 800)
      else {
        setRunning(false)
        if (!s.error) onDone()
      }
    })
  }
  useEffect(() => () => clearTimeout(timer.current), [])

  const start = async (quick: boolean) => {
    setErr(null)
    try {
      await api('/api/experiment/run', { quick })
      setRunning(true)
      poll()
    } catch (e) {
      setErr(String(e))
    }
  }

  return (
    <div className="mt-5 border-t hairline pt-4">
      <div className="flex flex-wrap items-center gap-2">
        <button
          disabled={running}
          onClick={() => start(false)}
          className="inline-flex items-center gap-2 rounded-xl bg-jev px-3.5 py-2 text-[12.5px] font-semibold text-ink-950 disabled:opacity-50"
        >
          {running ? <Spinner className="border-ink-950/30 border-t-ink-950" /> : <Play size={13} />} Re-run full experiment
        </button>
        <button
          disabled={running}
          onClick={() => start(true)}
          className="rounded-xl border border-white/10 px-3.5 py-2 text-[12.5px] text-white/70 disabled:opacity-50"
        >
          Quick run
        </button>
        {running && <Badge tone="info">running: dashboard updates when done</Badge>}
      </div>
      {(log.length > 0 || err) && (
        <pre className="mt-3 max-h-48 overflow-y-auto rounded-xl border border-white/[0.06] bg-ink-900 p-3 font-mono text-[11px] leading-relaxed text-white/60">
          {log.join('\n')}
          {err && `\n${err}`}
        </pre>
      )}
    </div>
  )
}
