import clsx from 'clsx'
import { AnimatePresence, motion } from 'framer-motion'
import {
  Activity,
  BookOpen,
  Brain,
  FlaskConical,
  Gauge,
  LayoutDashboard,
  MessagesSquare,
  Scale,
  SlidersHorizontal,
  Swords,
  Target,
  Timer,
} from 'lucide-react'
import { createContext, useCallback, useContext, useEffect, useState } from 'react'
import { Spinner } from './components/ui'
import { api, type Results } from './lib/lib'
import Ablations from './pages/Ablations'
import AskJev from './pages/AskJev'
import Calibration from './pages/Calibration'
import DecisionLab from './pages/DecisionLab'
import Explain from './pages/Explain'
import Frontier from './pages/Frontier'
import Methodology from './pages/Methodology'
import Overview from './pages/Overview'
import Race from './pages/Race'
import ResultsPage from './pages/Results'
import SpeedTest from './pages/SpeedTest'

type Health = {
  results_ready: boolean
  generated_at: string | null
  ollama: { up: boolean; models: string[]; host: string }
  jevos?: { up: boolean; host: string }
  experiment_running: boolean
}

const Ctx = createContext<{ results: Results; health: Health | null; reload: () => void }>({
  results: null,
  health: null,
  reload: () => {},
})
export const useLab = () => useContext(Ctx)

const NAV = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard, group: 'Story' },
  { id: 'race', label: 'Live Race', icon: Swords, group: 'Story', badge: 'LIVE' },
  { id: 'results', label: 'Results', icon: Activity, group: 'Evidence' },
  { id: 'frontier', label: 'Escalation Frontier', icon: SlidersHorizontal, group: 'Evidence' },
  { id: 'calibration', label: 'Calibration', icon: Target, group: 'Evidence' },
  { id: 'explain', label: 'Explainability', icon: Brain, group: 'Evidence' },
  { id: 'ablations', label: 'Ablations', icon: FlaskConical, group: 'Evidence' },
  { id: 'speed', label: 'Speed Test', icon: Timer, group: 'Playground', badge: 'NEW' },
  { id: 'ask', label: 'Ask JEV', icon: MessagesSquare, group: 'Playground' },
  { id: 'decide', label: 'Decision Lab', icon: Scale, group: 'Playground' },
  { id: 'method', label: 'Methodology', icon: BookOpen, group: 'Playground' },
] as const
type PageId = (typeof NAV)[number]['id']

function usePage(): [PageId, (p: PageId) => void] {
  const read = () => (window.location.hash.replace('#/', '') || 'overview') as PageId
  const [page, setPage] = useState<PageId>(read)
  useEffect(() => {
    const f = () => {
      setPage(read())
      window.scrollTo({ top: 0 })
    }
    window.addEventListener('hashchange', f)
    return () => window.removeEventListener('hashchange', f)
  }, [])
  return [
    page,
    (p) => {
      window.location.hash = `/${p}`
      window.scrollTo({ top: 0 })
    },
  ]
}

export function navigate(p: PageId) {
  window.location.hash = `/${p}`
  window.scrollTo({ top: 0 })
}

export default function App() {
  const [page, setPage] = usePage()
  const [results, setResults] = useState<Results>(null)
  const [health, setHealth] = useState<Health | null>(null)
  const [error, setError] = useState<string | null>(null)

  const reload = useCallback(() => {
    api<Health>('/api/health')
      .then((h) => {
        setHealth(h)
        if (h.results_ready) return api('/api/results').then(setResults)
      })
      .catch((e) => setError(String(e)))
  }, [])
  useEffect(reload, [reload])

  const groups = Array.from(new Set(NAV.map((n) => n.group)))

  return (
    <Ctx.Provider value={{ results, health, reload }}>
      <div className="flex min-h-screen">
        <aside className="sticky top-0 hidden h-screen w-[248px] shrink-0 flex-col border-r hairline bg-ink-900/60 backdrop-blur-xl lg:flex">
          <div className="flex items-center gap-2.5 px-5 pb-6 pt-6">
            <div className="glow-jev grid h-9 w-9 place-items-center rounded-xl bg-ink-800">
              <svg viewBox="0 0 32 32" className="h-5 w-5">
                <path
                  d="M6 21l6-10 5 6 3.5-5 5.5 9"
                  fill="none"
                  stroke="#34d399"
                  strokeWidth="2.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </div>
            <div>
              <div className="text-[15px] font-semibold tracking-tight text-white">JEV Lab</div>
              <div className="text-[11px] text-white/40">Calibrated reasoning control</div>
            </div>
          </div>
          <nav className="flex-1 space-y-5 overflow-y-auto px-3">
            {groups.map((g) => (
              <div key={g}>
                <div className="mb-1.5 px-2.5 font-mono text-[10px] uppercase tracking-[0.16em] text-white/30">{g}</div>
                {NAV.filter((n) => n.group === g).map((n) => {
                  const Icon = n.icon
                  const active = page === n.id
                  return (
                    <button
                      key={n.id}
                      onClick={() => setPage(n.id)}
                      className={clsx(
                        'relative mb-0.5 flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-[13px] transition-colors',
                        active ? 'text-white' : 'text-white/55 hover:bg-white/[0.03] hover:text-white/85',
                      )}
                    >
                      {active && (
                        <motion.span
                          layoutId="nav-active"
                          className="absolute inset-0 rounded-lg border border-white/10 bg-white/[0.06]"
                          transition={{ type: 'spring', stiffness: 400, damping: 34 }}
                        />
                      )}
                      <Icon size={15} className={clsx('relative', active && 'text-jev')} />
                      <span className="relative">{n.label}</span>
                      {'badge' in n && (
                        <span className="relative ml-auto flex items-center gap-1 rounded-full bg-jev/10 px-1.5 py-0.5 text-[9px] font-bold tracking-wider text-jev">
                          <span className="pulse-dot h-1.5 w-1.5 rounded-full bg-jev" />
                          {n.badge}
                        </span>
                      )}
                    </button>
                  )
                })}
              </div>
            ))}
          </nav>
          <div className="space-y-2 border-t hairline p-4 text-[11px]">
            <StatusRow label="Experiment" ok={!!health?.results_ready} text={health?.results_ready ? 'results loaded' : 'not run'} />
            <StatusRow
              label="Ollama"
              ok={!!health?.ollama.up}
              text={health?.ollama.up ? `${health.ollama.models.length} models` : 'offline'}
            />
            <StatusRow label="Jev OS" ok={!!health?.jevos?.up} text={health?.jevos?.up ? 'ready' : 'offline'} />
            <div className="flex items-center gap-2 pt-1 text-white/30">
              <Gauge size={12} /> v1.0 · seed 42 · reproducible
            </div>
          </div>
        </aside>

        <main className="min-w-0 flex-1">
          <MobileNav page={page} setPage={setPage} />
          <div className="mx-auto max-w-[1320px] px-5 py-8 lg:px-10 lg:py-10">
            {error && (
              <div className="card mb-6 border-rose-400/30 p-4 text-[13px] text-rose-200">
                Cannot reach the JEV Lab API ({error}). Start it with <code className="font-mono">uv run jev-lab</code>.
              </div>
            )}
            {!results && !error ? (
              <div className="grid h-[60vh] place-items-center text-white/50">
                <div className="flex items-center gap-3 text-[13px]">
                  <Spinner /> {health && !health.results_ready ? 'No results yet. Run the experiment (see Methodology).' : 'Loading experiment results…'}
                </div>
              </div>
            ) : results ? (
              <AnimatePresence mode="wait">
                <motion.div
                  key={page}
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -6 }}
                  transition={{ duration: 0.22, ease: 'easeOut' }}
                >
                  {page === 'overview' && <Overview />}
                  {page === 'race' && <Race />}
                  {page === 'results' && <ResultsPage />}
                  {page === 'frontier' && <Frontier />}
                  {page === 'calibration' && <Calibration />}
                  {page === 'explain' && <Explain />}
                  {page === 'ablations' && <Ablations />}
                  {page === 'speed' && <SpeedTest />}
                  {page === 'ask' && <AskJev />}
                  {page === 'decide' && <DecisionLab />}
                  {page === 'method' && <Methodology />}
                </motion.div>
              </AnimatePresence>
            ) : null}
          </div>
        </main>
      </div>
    </Ctx.Provider>
  )
}

function StatusRow({ label, ok, text }: { label: string; ok: boolean; text: string }) {
  return (
    <div className="flex items-center justify-between">
      <span className="text-white/40">{label}</span>
      <span className="flex items-center gap-1.5 text-white/65">
        <span className={clsx('h-1.5 w-1.5 rounded-full', ok ? 'bg-jev' : 'bg-white/25')} />
        {text}
      </span>
    </div>
  )
}

function MobileNav({ page, setPage }: { page: PageId; setPage: (p: PageId) => void }) {
  return (
    <div className="sticky top-0 z-20 flex gap-1 overflow-x-auto border-b hairline bg-ink-900/90 px-3 py-2 backdrop-blur lg:hidden">
      {NAV.map((n) => (
        <button
          key={n.id}
          onClick={() => setPage(n.id)}
          className={clsx(
            'shrink-0 rounded-lg px-3 py-1.5 text-[12px]',
            page === n.id ? 'bg-white/10 text-white' : 'text-white/50',
          )}
        >
          {n.label}
        </button>
      ))}
    </div>
  )
}
