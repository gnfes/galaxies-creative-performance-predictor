import { CircleAlert } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'

const HOW_TO_RUN = 'https://github.com/gnfes/galaxies-creative-performance-predictor#readme'

export function DemoNotice() {
  return (
    <p className="fade rounded-xl border border-line bg-surface/80 px-4 py-3 text-[15px] leading-relaxed">
      Esta é a demonstração, com previsões já feitas. Para prever um Short seu,{' '}
      <a href={HOW_TO_RUN} className="font-medium text-brand-strong underline underline-offset-4">
        rode o projeto no seu computador
      </a>
      .
    </p>
  )
}

export function Failure({ error }: { error: Error }) {
  return (
    <p role="alert" className="flex gap-3 rounded-xl bg-bad-soft p-4 text-[15px] text-bad">
      <CircleAlert className="mt-0.5 size-5 shrink-0" aria-hidden="true" />
      {error.message}
    </p>
  )
}

/** Espera sem prazo conhecido: mostra o tempo passado, não uma porcentagem.
 * Fica abaixo do formulário, então a tela rola até ela. */
export function Waiting({ label, since }: { label: string; since: number }) {
  const card = useRef<HTMLDivElement>(null)
  const [now, setNow] = useState(Date.now)
  useEffect(() => {
    card.current?.scrollIntoView({ block: 'nearest' })
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [])
  return (
    <div
      ref={card}
      className="scroll-mb-8 rounded-2xl border border-line bg-surface p-6 shadow-card"
    >
      <p role="status" className="font-medium text-ink">
        {label}
      </p>
      <p className="mt-1 text-sm tabular-nums">{Math.max(0, Math.round((now - since) / 1000))} s</p>
      <div className="mt-6 h-4 animate-pulse rounded-full bg-interval/60" />
    </div>
  )
}
