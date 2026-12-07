import { motion } from 'framer-motion'
import { Scale, Send } from 'lucide-react'
import { useState } from 'react'
import { useLab } from '../App'
import { Badge, Card, CardHeader, Explainer, PageHeader, ProbBar, Spinner } from '../components/ui'
import { api, fmt } from '../lib/lib'

const EXAMPLES = [
  "I'm a CS student who loves math. Should I choose data science or product management?",
  'Our team ships weekly and has two backend engineers. Should we use Postgres or MongoDB?',
  'I have savings for one big thing this year. Should I choose a masters degree, a startup, or a sabbatical?',
]
const PALETTE = ['#34d399', '#38bdf8', '#a78bfa', '#f472b6', '#f5a524', '#fb923c', '#94a3b8', '#e879f9']

export default function DecisionLab() {
  const { health } = useLab()
  const models = health?.ollama.models ?? []
  const preferred = models.find((m) => m.startsWith('llama3.2')) ?? models.find((m) => m.startsWith('qwen')) ?? models[0]
  const [model, setModel] = useState<string>(preferred ?? '')
  const [q, setQ] = useState(EXAMPLES[0])
  const [res, setRes] = useState<any>(null)
  const [loading, setLoading] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  const go = async () => {
    setLoading(true)
    setErr(null)
    setRes(null)
    try {
      setRes(await api('/api/decide', { question: q, model: model || preferred }))
    } catch (e) {
      setErr(String(e))
    } finally {
      setLoading(false)
    }
  }

  const d = res?.decision
  return (
    <div>
      <PageHeader eyebrow="Same idea, everyday decisions" title="Decision Lab: probabilities first, prose second.">
        A zero-token router detects "A or B?" questions. A local open-source model then scores each option from next-token log-probabilities,
        averaged over option orderings to cancel position bias. Only then does the LLM write an answer, constrained to those numbers.
      </PageHeader>

      {!health?.ollama.up && (
        <Card className="mb-5 border-amber-400/25">
          <div className="text-[13px] text-amber-100/80">
            Ollama isn't running. Start it (<code className="font-mono">ollama serve</code>) and pull a model (
            <code className="font-mono">ollama pull llama3.2:3b</code>) to use this tab. Everything else in JEV Lab works offline.
          </div>
        </Card>
      )}

      <div className="grid gap-6 xl:grid-cols-[1.1fr_1fr]">
        <Card>
          <CardHeader icon={<Scale size={14} />} title="Ask a decision question" />
          <textarea
            value={q}
            onChange={(e) => setQ(e.target.value)}
            rows={4}
            className="w-full resize-none rounded-xl border border-white/10 bg-ink-800 p-3 text-[13.5px] leading-relaxed text-white/90 outline-none focus:border-jev/50"
          />
          <div className="mt-2 flex flex-wrap gap-1.5">
            {EXAMPLES.map((e) => (
              <button
                key={e}
                onClick={() => setQ(e)}
                className="max-w-full truncate rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-1 text-[11px] text-white/55 hover:text-white"
              >
                {e.slice(0, 58)}…
              </button>
            ))}
          </div>
          <div className="mt-4 flex items-center gap-3">
            <select
              value={model}
              onChange={(e) => setModel(e.target.value)}
              className="rounded-xl border border-white/10 bg-ink-800 px-3 py-2 text-[13px] text-white/90 outline-none"
            >
              {models.map((m) => (
                <option key={m}>{m}</option>
              ))}
            </select>
            <button
              onClick={go}
              disabled={loading || !health?.ollama.up}
              className="inline-flex items-center gap-2 rounded-xl bg-jev px-4 py-2 text-[13px] font-semibold text-ink-950 disabled:opacity-50"
            >
              {loading ? <Spinner className="border-ink-950/30 border-t-ink-950" /> : <Send size={14} />} Decide
            </button>
          </div>
          {err && <div className="mt-3 rounded-lg border border-rose-400/30 bg-rose-400/5 p-3 text-[12.5px] text-rose-200">{err}</div>}
          <div className="mt-5">
            <Explainer title="Why logprobs">
              Asking an LLM "how confident are you?" gives a made-up number. Reading the probability mass it puts on each option's letter, and
              averaging across orderings, gives a measured one.
            </Explainer>
          </div>
        </Card>

        <Card>
          <CardHeader title="Result" right={res && <Badge>{fmt.ms(res.wall_ms)} total</Badge>} />
          {!res && !loading && <div className="py-16 text-center text-[13px] text-white/35">Ask something to see option probabilities.</div>}
          {loading && (
            <div className="flex items-center justify-center gap-3 py-16 text-[13px] text-white/50">
              <Spinner /> Scoring options on your machine…
            </div>
          )}
          {res && !res.routed_to_jev && (
            <div className="mb-3">
              <Badge tone="warn">Not detected as a decision: answered directly</Badge>
            </div>
          )}
          {d && (
            <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
              <div className="mb-1 text-[11px] uppercase tracking-wider text-white/40">Recommended</div>
              <div className="mb-4 text-[22px] font-semibold capitalize text-white">
                {d.choice} <span className="text-[14px] font-normal text-jev">({fmt.pct(d.confidence)})</span>
              </div>
              <div className="space-y-2">
                {d.options.map((o: string, i: number) => (
                  <ProbBar key={o} label={o.length > 10 ? o.slice(0, 10) + '…' : o} value={d.probabilities[o]} color={PALETTE[i % PALETTE.length]} highlight={o === d.choice} />
                ))}
              </div>
              <div className="mt-2 text-[11px] text-white/35">
                {d.model} · {d.n_samples} permutation samples · scored in {fmt.ms(d.latency_ms)}
              </div>
            </motion.div>
          )}
          {res && (
            <div className="mt-5 rounded-xl border border-white/[0.07] bg-ink-850 p-4 text-[13px] leading-relaxed whitespace-pre-wrap text-white/75">
              {res.answer}
            </div>
          )}
        </Card>
      </div>
    </div>
  )
}
