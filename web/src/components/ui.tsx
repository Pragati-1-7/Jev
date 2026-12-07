import clsx from 'clsx'
import { animate, motion } from 'framer-motion'
import { Info } from 'lucide-react'
import { useEffect, useState, type ReactNode } from 'react'

export function Card({
  children,
  className,
  pad = true,
}: {
  children: ReactNode
  className?: string
  pad?: boolean
}) {
  return <div className={clsx('card', pad && 'p-5', className)}>{children}</div>
}

export function CardHeader({
  title,
  subtitle,
  right,
  icon,
}: {
  title: ReactNode
  subtitle?: ReactNode
  right?: ReactNode
  icon?: ReactNode
}) {
  return (
    <div className="mb-4 flex items-start justify-between gap-4">
      <div className="flex items-start gap-3">
        {icon && (
          <div className="mt-0.5 grid h-7 w-7 place-items-center rounded-lg border border-white/10 bg-white/[0.03] text-white/70">
            {icon}
          </div>
        )}
        <div>
          <h3 className="text-[13.5px] font-semibold tracking-tight text-white/90">{title}</h3>
          {subtitle && <p className="mt-0.5 text-[12px] leading-relaxed text-white/45">{subtitle}</p>}
        </div>
      </div>
      {right}
    </div>
  )
}

export function PageHeader({
  eyebrow,
  title,
  children,
  right,
}: {
  eyebrow: string
  title: ReactNode
  children?: ReactNode
  right?: ReactNode
}) {
  return (
    <div className="mb-8 flex flex-wrap items-end justify-between gap-6">
      <div className="max-w-3xl">
        <div className="mb-2 font-mono text-[11px] uppercase tracking-[0.18em] text-jev/80">{eyebrow}</div>
        <h1 className="text-[28px] font-semibold leading-tight tracking-[-0.02em] text-white">{title}</h1>
        {children && <p className="mt-2.5 text-[14px] leading-relaxed text-white/55">{children}</p>}
      </div>
      {right}
    </div>
  )
}

export function Badge({
  children,
  tone = 'neutral',
  className,
}: {
  children: ReactNode
  tone?: 'neutral' | 'good' | 'bad' | 'warn' | 'info' | 'violet'
  className?: string
}) {
  const tones = {
    neutral: 'border-white/10 bg-white/[0.04] text-white/70',
    good: 'border-emerald-400/25 bg-emerald-400/10 text-emerald-300',
    bad: 'border-rose-400/25 bg-rose-400/10 text-rose-300',
    warn: 'border-amber-400/25 bg-amber-400/10 text-amber-300',
    info: 'border-sky-400/25 bg-sky-400/10 text-sky-300',
    violet: 'border-violet-400/25 bg-violet-400/10 text-violet-300',
  }
  return (
    <span
      className={clsx(
        'inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium',
        tones[tone],
        className,
      )}
    >
      {children}
    </span>
  )
}

export function AnimatedNumber({
  value,
  format,
  className,
}: {
  value: number
  format: (v: number) => string
  className?: string
}) {
  const [out, setOut] = useState(format(0))
  useEffect(() => {
    const controls = animate(0, value, { duration: 0.9, ease: [0.16, 1, 0.3, 1], onUpdate: (v) => setOut(format(v)) })
    // Guarantee the exact final value even if animation frames are throttled (background tab).
    const t = setTimeout(() => {
      controls.stop()
      setOut(format(value))
    }, 1100)
    return () => {
      controls.stop()
      clearTimeout(t)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value])
  return <span className={className}>{out}</span>
}

export function Kpi({
  label,
  value,
  format,
  delta,
  deltaGood,
  sub,
  accent = '#34d399',
}: {
  label: string
  value: number
  format: (v: number) => string
  delta?: string
  deltaGood?: boolean
  sub?: ReactNode
  accent?: string
}) {
  return (
    <Card className="relative overflow-hidden">
      <div
        className="pointer-events-none absolute -right-10 -top-10 h-32 w-32 rounded-full opacity-20 blur-2xl"
        style={{ background: accent }}
      />
      <div className="text-[11.5px] font-medium uppercase tracking-[0.08em] text-white/45">{label}</div>
      <div className="mt-2 flex items-baseline gap-2">
        <AnimatedNumber value={value} format={format} className="text-[30px] font-semibold tracking-tight text-white" />
        {delta && (
          <span className={clsx('text-[12.5px] font-semibold', deltaGood ? 'text-emerald-300' : 'text-rose-300')}>
            {delta}
          </span>
        )}
      </div>
      {sub && <div className="mt-1.5 text-[12px] text-white/45">{sub}</div>}
    </Card>
  )
}

export function Segmented<T extends string>({
  value,
  options,
  onChange,
}: {
  value: T
  options: { value: T; label: ReactNode }[]
  onChange: (v: T) => void
}) {
  return (
    <div className="inline-flex rounded-xl border border-white/10 bg-white/[0.03] p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          onClick={() => onChange(o.value)}
          className={clsx(
            'relative rounded-[10px] px-3 py-1.5 text-[12px] font-medium transition-colors',
            value === o.value ? 'text-white' : 'text-white/50 hover:text-white/80',
          )}
        >
          {value === o.value && (
            <motion.span
              layoutId={`seg-${options.map((x) => x.value).join('')}`}
              className="absolute inset-0 rounded-[10px] border border-white/10 bg-white/[0.08]"
              transition={{ type: 'spring', stiffness: 400, damping: 32 }}
            />
          )}
          <span className="relative">{o.label}</span>
        </button>
      ))}
    </div>
  )
}

export function Explainer({ title = 'How to read this', children }: { title?: string; children: ReactNode }) {
  return (
    <div className="flex gap-3 rounded-xl border border-sky-400/15 bg-sky-400/[0.04] p-3.5 text-[12.5px] leading-relaxed text-white/65">
      <Info size={15} className="mt-0.5 shrink-0 text-sky-300" />
      <div>
        <span className="font-semibold text-sky-200">{title}. </span>
        {children}
      </div>
    </div>
  )
}

export function ChartTooltip({ active, payload, label, formatter, labelFormatter }: any) {
  if (!active || !payload?.length) return null
  return (
    <div className="rounded-xl border border-white/10 bg-ink-800/95 px-3 py-2 text-[12px] shadow-2xl backdrop-blur">
      {label !== undefined && (
        <div className="mb-1 font-medium text-white/80">{labelFormatter ? labelFormatter(label) : label}</div>
      )}
      {payload.map((p: any) => (
        <div key={p.dataKey + p.name} className="flex items-center gap-2 text-white/70">
          <span className="h-2 w-2 rounded-full" style={{ background: p.color || p.payload?.fill }} />
          <span>{p.name}</span>
          <span className="ml-auto pl-4 font-mono text-white">{formatter ? formatter(p.value, p.name) : p.value}</span>
        </div>
      ))}
    </div>
  )
}

export function Legend({ items }: { items: { label: string; color: string }[] }) {
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-1.5">
      {items.map((i) => (
        <div key={i.label} className="flex items-center gap-1.5 text-[11.5px] text-white/60">
          <span className="h-2.5 w-2.5 rounded-[3px]" style={{ background: i.color }} />
          {i.label}
        </div>
      ))}
    </div>
  )
}

export function ProbBar({ label, value, color, highlight }: { label: string; value: number; color: string; highlight?: boolean }) {
  return (
    <div className="flex items-center gap-2.5 text-[11.5px]">
      <span className={clsx('w-[72px] font-mono', highlight ? 'text-white' : 'text-white/50')}>{label}</span>
      <div className="relative h-2 flex-1 overflow-hidden rounded-full bg-white/[0.05]">
        <motion.div
          className="absolute inset-y-0 left-0 rounded-full"
          style={{ background: color, opacity: highlight ? 1 : 0.55 }}
          initial={{ width: 0 }}
          animate={{ width: `${Math.max(value * 100, 0.5)}%` }}
          transition={{ type: 'spring', stiffness: 120, damping: 22 }}
        />
      </div>
      <span className={clsx('w-12 text-right font-mono', highlight ? 'text-white' : 'text-white/50')}>
        {(value * 100).toFixed(1)}%
      </span>
    </div>
  )
}

export function Spinner({ className }: { className?: string }) {
  return (
    <span
      className={clsx('inline-block h-4 w-4 animate-spin rounded-full border-2 border-white/15 border-t-jev', className)}
    />
  )
}
