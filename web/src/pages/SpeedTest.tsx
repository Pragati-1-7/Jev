/* eslint-disable @typescript-eslint/no-explicit-any */
import { Cpu, Timer, Zap } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { useLab } from '../App'
import { Badge, Card, CardHeader, ChartTooltip, Explainer, PageHeader, Spinner } from '../components/ui'
import { ACTION_COLORS, api } from '../lib/lib'

const ms = (v: number) => (v >= 1000 ? `${(v / 1000).toFixed(2)} s` : v >= 10 ? `${v.toFixed(0)} ms` : `${v.toFixed(3)} ms`)

function Big({ value, label, tone }: { value: string; label: string; tone: string }) {
  return (
    <div>
      <div className="text-[44px] font-semibold leading-none tracking-tight" style={{ color: tone }}>
        {value}
      </div>
      <div className="mt-1.5 text-[12px] text-white/50">{label}</div>
    </div>
  )
}

export default function SpeedTest() {
  const { health } = useLab()
  const models = health?.ollama.models ?? []
  const [llm, setLlm] = useState<string>('')
  const [n, setN] = useState(1000)
  const [res, setRes] = useState<any>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [useOs, setUseOs] = useState(true)
  const [quick, setQuick] = useState<any>(null)
  const [qBusy, setQBusy] = useState(false)
  const [qErr, setQErr] = useState<string | null>(null)
  const osUp = !!health?.jevos?.up

  useEffect(() => {
    if (!llm && models.length) setLlm(models.find((m) => m.startsWith('llama3.2')) ?? models[0])
  }, [models, llm])

  const run = async (withLlm: boolean) => {
    setBusy(true)
    setErr(null)
    try {
      setRes(await api('/api/speedtest', { n, llm_model: withLlm ? llm : null, llm_runs: 5, jevos: useOs && osUp, jevos_runs: 20 }))
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const runQuick = async () => {
    setQBusy(true)
    setQErr(null)
    try {
      setQuick(await api('/api/quick', { jevos: osUp, llm_model: health?.ollama.up ? llm : null }))
    } catch (e) {
      setQErr(e instanceof Error ? e.message : String(e))
    } finally {
      setQBusy(false)
    }
  }

  const j = res?.jev
  const l = res?.llm
  const o = res?.jevos
  const cols = [
    { key: 'jev', name: 'JEV', color: '#34d399', d: j },
    { key: 'jevos', name: 'Jev OS', color: '#38bdf8', d: o },
    { key: 'llm', name: l ? `LLM · ${l.model}` : 'LLM', color: '#fbbf24', d: l },
  ].filter((c) => c.d)

  return (
    <div>
      <PageHeader eyebrow="Measure it yourself · no LLM inside JEV" title="Speed Test: how long does one decision take?">
        JEV is our own trained model (320 decision trees reading 15 numbers about the agent's state). It runs inside JEV Lab on the
        laptop's CPU: no LLM, no GPU, no internet. Press the button to time it on real agent states from companies it never saw in
        training, and, if you like, time a local LLM making the same decision.
      </PageHeader>

      <Card className="mb-6">
        <CardHeader icon={<Timer size={14} />} title="Run the test" subtitle="Each JEV decision is timed separately with a high-resolution clock." />
        <div className="flex flex-wrap items-center gap-3">
          <label className="text-[12.5px] text-white/60">
            JEV decisions
            <select value={n} onChange={(e) => setN(Number(e.target.value))} className="ml-2 rounded-lg border border-white/10 bg-ink-800 px-2 py-1.5 text-white/90 outline-none">
              {[100, 1000, 5000, 10000].map((v) => (
                <option key={v} value={v}>
                  {v.toLocaleString()}
                </option>
              ))}
            </select>
          </label>
          <button onClick={() => run(false)} disabled={busy} className="inline-flex items-center gap-2 rounded-xl bg-jev px-4 py-2 text-[13px] font-semibold text-ink-950 disabled:opacity-50">
            {busy ? <Spinner className="border-ink-950/30 border-t-ink-950" /> : <Zap size={14} />} Time JEV only
          </button>
          <span className="text-[12px] text-white/35">or compare with</span>
          <select value={llm} onChange={(e) => setLlm(e.target.value)} disabled={!models.length} className="rounded-xl border border-white/10 bg-ink-800 px-3 py-2 text-[13px] text-white/90 outline-none disabled:opacity-50">
            {(models.length ? models : ['Ollama not running']).map((m) => (
              <option key={m}>{m}</option>
            ))}
          </select>
          <button
            onClick={() => run(true)}
            disabled={busy || !health?.ollama.up}
            className="inline-flex items-center gap-2 rounded-xl border border-amber-400/40 px-4 py-2 text-[13px] font-semibold text-amber-200 disabled:opacity-40"
          >
            <Cpu size={14} /> JEV vs this LLM
          </button>
          <label className="inline-flex items-center gap-2 text-[12.5px] text-white/60" title={osUp ? '' : 'Start it with .\\scripts\\start-jevos.ps1'}>
            <input type="checkbox" checked={useOs && osUp} disabled={!osUp} onChange={(e) => setUseOs(e.target.checked)} />
            include Jev OS {osUp ? '' : '(offline)'}
          </label>
          {busy && <span className="text-[12px] text-white/45">Timing… (an LLM decision takes seconds, so the comparison takes about half a minute)</span>}
        </div>
        {err && <div className="mt-3 rounded-lg border border-rose-400/30 bg-rose-400/5 p-3 text-[12.5px] text-rose-200">{err}</div>}
      </Card>

      {j && (
        <>
          <div className="mb-6 grid gap-4 lg:grid-cols-2">
            <Card>
              <div className="mb-4 flex items-center justify-between">
                <div className="text-[13px] font-semibold text-jev">JEV · our trained model</div>
                <Badge tone="good">no LLM · CPU only</Badge>
              </div>
              <Big value={ms(j.p50_ms)} label={`median of ${j.n.toLocaleString()} single decisions`} tone="#34d399" />
              <div className="mt-4 grid grid-cols-3 gap-3 text-[12px] text-white/60">
                <div>fastest<div className="text-[15px] text-white/90">{ms(j.min_ms)}</div></div>
                <div>95% under<div className="text-[15px] text-white/90">{ms(j.p95_ms)}</div></div>
                <div>
                  in a batch
                  <div className="text-[15px] text-white/90">{(j.batch.per_decision_ms * 1000).toFixed(1)} µs</div>
                </div>
              </div>
              <div className="mt-4 h-40">
                <ResponsiveContainer>
                  <BarChart data={j.histogram} margin={{ left: -18, right: 4, top: 4 }}>
                    <CartesianGrid stroke="rgba(255,255,255,0.05)" vertical={false} />
                    <XAxis dataKey="bin" tick={{ fill: 'rgba(255,255,255,0.45)', fontSize: 10 }} interval={0} />
                    <YAxis tick={{ fill: 'rgba(255,255,255,0.45)', fontSize: 10 }} />
                    <Tooltip content={<ChartTooltip />} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
                    <Bar dataKey="n" name="decisions" fill="#34d399" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="mt-1 text-[11px] text-white/40">How many of the {j.n.toLocaleString()} decisions fell in each time range</div>
            </Card>

            <Card>
              <div className="mb-4 flex items-center justify-between">
                <div className="text-[13px] font-semibold text-amber-300">{l ? `LLM · ${l.model}` : 'LLM decision'}</div>
                <Badge tone="warn">via Ollama</Badge>
              </div>
              {l ? (
                <>
                  <Big value={ms(l.p50_ms)} label={`median of ${l.n} decisions (same job: pick the next step)`} tone="#fbbf24" />
                  <div className="mt-4 grid grid-cols-3 gap-3 text-[12px] text-white/60">
                    <div>fastest<div className="text-[15px] text-white/90">{ms(l.min_ms)}</div></div>
                    <div>slowest<div className="text-[15px] text-white/90">{ms(l.max_ms)}</div></div>
                    <div>first call<div className="text-[15px] text-white/90">{ms(l.first_call_ms)}</div></div>
                  </div>
                  <div className="mt-6 rounded-xl border border-jev/25 bg-jev/[0.06] p-4 text-center">
                    <div className="text-[34px] font-semibold text-jev">{Math.round(res.speedup).toLocaleString()}×</div>
                    <div className="text-[12px] text-white/55">JEV is faster per decision (median vs median)</div>
                  </div>
                </>
              ) : (
                <div className="flex h-[260px] items-center justify-center text-center text-[12.5px] text-white/40">
                  Press “JEV vs this LLM” to time a local LLM
                  <br />
                  making the same decision.
                </div>
              )}
            </Card>
          </div>

          {cols.length > 1 && (
            <Card className="mb-6">
              <CardHeader title="Next-step decision: all deciders on the same states" subtitle="Accuracy = how often it picked the hindsight-best action. Time = median per decision." />
              <div className="grid gap-3 md:grid-cols-3">
                {cols.map((c) => (
                  <div key={c.key} className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-4">
                    <div className="text-[12.5px] font-semibold" style={{ color: c.color }}>{c.name}</div>
                    <div className="mt-2 text-[26px] font-semibold text-white/90">{ms(c.d.p50_ms)}</div>
                    <div className="text-[12px] text-white/50">
                      correct {(c.d.accuracy * 100).toFixed(0)}% of {c.d.accuracy_n} states
                      {c.key !== 'jev' && <> · JEV is {Math.round(c.d.p50_ms / j.p50_ms).toLocaleString()}× faster</>}
                    </div>
                  </div>
                ))}
              </div>
            </Card>
          )}

          {res.samples?.length > 0 && (
            <Card className="mb-6">
              <CardHeader title="Same states, both deciders" subtitle="The best action is the hindsight-optimal one from the oracle." />
              <div className="overflow-x-auto">
                <table className="w-full text-left text-[12.5px]">
                  <thead className="text-white/45">
                    <tr>
                      <th className="py-2 pr-3 font-normal">Question</th>
                      <th className="py-2 pr-3 font-normal">Step</th>
                      <th className="py-2 pr-3 font-normal">Best action</th>
                      {cols.map((c) => (
                        <th key={c.key} className="py-2 pr-3 font-normal">
                          {c.name}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {res.samples.map((s: any, i: number) => (
                      <tr key={i} className="border-t border-white/[0.06]">
                        <td className="max-w-[360px] truncate py-2 pr-3 text-white/75">{s.question}</td>
                        <td className="py-2 pr-3 text-white/60">{s.step}</td>
                        <td className="py-2 pr-3 font-medium" style={{ color: ACTION_COLORS[s.oracle] }}>{s.oracle}</td>
                        {cols.map((c) => (
                          <td key={c.key} className="py-2 pr-3">
                            <span style={{ color: ACTION_COLORS[s[c.key].action] ?? '#fff' }}>{s[c.key].action}</span>
                            <span className="text-white/40"> · {ms(s[c.key].ms)}</span>
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}

          <div className="mb-6 text-[11.5px] text-white/40">
            Measured on: {res.machine.cpu} · {res.machine.os} · Python {res.machine.python} · {res.n_states} real agent states from held-out companies.
          </div>
        </>
      )}

      <Card className="mb-6">
        <CardHeader
          icon={<Zap size={14} />}
          title="Quick text decisions: Jev OS vs an LLM"
          subtitle="The 20 Ask JEV sample questions, two labelled decisions each: which domain, and does it need the calculator?"
          right={
            <button onClick={runQuick} disabled={qBusy || (!osUp && !health?.ollama.up)} className="inline-flex items-center gap-2 rounded-xl border border-sky-400/40 px-3 py-1.5 text-[12.5px] font-semibold text-sky-200 disabled:opacity-40">
              {qBusy ? <Spinner /> : <Zap size={13} />} Run (about a minute)
            </button>
          }
        />
        {qErr && <div className="mb-3 rounded-lg border border-rose-400/30 bg-rose-400/5 p-3 text-[12.5px] text-rose-200">{qErr}</div>}
        {quick ? (
          <>
            <div className="grid gap-3 md:grid-cols-2">
              {[
                { k: 'jevos', name: 'Jev OS', color: '#38bdf8' },
                { k: 'llm', name: quick.llm ? `LLM · ${quick.llm.model}` : 'LLM', color: '#fbbf24' },
              ]
                .filter((c) => quick[c.k])
                .map((c) => (
                  <div key={c.k} className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-4">
                    <div className="text-[12.5px] font-semibold" style={{ color: c.color }}>{c.name}</div>
                    <div className="mt-2 text-[26px] font-semibold text-white/90">{(quick[c.k].both_acc * 100).toFixed(0)}% fully right</div>
                    <div className="text-[12px] text-white/55">
                      domain {(quick[c.k].domain_acc * 100).toFixed(0)}% · needs-calculator {(quick[c.k].calc_acc * 100).toFixed(0)}% · median {ms(quick[c.k].p50_ms)} per question
                    </div>
                  </div>
                ))}
            </div>
            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-left text-[12px]">
                <thead className="text-white/45">
                  <tr>
                    <th className="py-1.5 pr-3 font-normal">Question</th>
                    <th className="py-1.5 pr-3 font-normal">Correct</th>
                    {quick.jevos && <th className="py-1.5 pr-3 font-normal">Jev OS</th>}
                    {quick.llm && <th className="py-1.5 font-normal">LLM</th>}
                  </tr>
                </thead>
                <tbody>
                  {quick.rows.map((r: any, i: number) => {
                    const cell = (g: any) =>
                      g && (
                        <span className={g.domain === r.domain && g.needs_calc === r.needs_calc ? 'text-emerald-300' : 'text-rose-300'}>
                          {g.domain || '?'} · {g.needs_calc ? 'calc' : 'no calc'}
                        </span>
                      )
                    return (
                      <tr key={i} className="border-t border-white/[0.06]">
                        <td className="max-w-[340px] truncate py-1.5 pr-3 text-white/75">{r.question}</td>
                        <td className="py-1.5 pr-3 text-white/60">{r.domain} · {r.needs_calc ? 'calc' : 'no calc'}</td>
                        {quick.jevos && <td className="py-1.5 pr-3">{cell(r.jevos)}</td>}
                        {quick.llm && <td className="py-1.5">{cell(r.llm)}</td>}
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <div className="text-[12.5px] text-white/40">
            This is the kind of fast routing decision Jev-style models are built for. {osUp ? '' : 'Start Jev OS with .\\scripts\\start-jevos.ps1 to include it.'}
          </div>
        )}
      </Card>

      <Explainer title="Why JEV is this fast, and how to check it yourself">
        An LLM has to read a long prompt and generate text with billions of parameters for every decision. Jev OS skips the text
        generation but still reads the whole state with a neural network, which is why it beats the LLM on text routing questions. JEV reads 15
        numbers and walks 320 small decision trees: a few thousand comparisons, and it was trained for exactly this next-step decision. The time is measured around the model call only, after a short warm-up. From a
        terminal you can repeat the test, even with Ollama switched off, to prove no LLM is involved:{' '}
        <code className="rounded bg-white/[0.06] px-1.5 py-0.5 text-white/80">uv run jev-lab-speed</code> or, side by side with an LLM,{' '}
        <code className="rounded bg-white/[0.06] px-1.5 py-0.5 text-white/80">uv run jev-lab-speed --jevos --llm llama3.2:3b</code>.
      </Explainer>
    </div>
  )
}
