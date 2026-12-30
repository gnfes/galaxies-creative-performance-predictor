import { cn } from '@/lib/utils'

/** Marcas dos gráficos de intervalo: azul para a previsão, quase preto para o
 * que aconteceu. A diferença é de claridade, então vale sem enxergar a cor. */
const MARKS = {
  predicted: 'size-3.5 rounded-full bg-predicted',
  real: 'size-3.5 rounded-full bg-real',
  median: 'h-5 w-[3px] rounded-full bg-muted',
} as const

export type MarkKind = keyof typeof MARKS

export function Mark({ kind, className }: { kind: MarkKind; className?: string }) {
  return (
    <span className={cn('block ring-2 ring-surface', MARKS[kind], className)} aria-hidden="true" />
  )
}

/** O resultado real na galáxia; nos gráficos, ele é um ponto. */
export function Star() {
  return (
    <svg viewBox="-10 -10 20 20" className="size-3.5 text-real" aria-hidden="true">
      <path d="M0-10Q0 0 10 0Q0 0 0 10Q0 0-10 0Q0 0 0-10Z" fill="currentColor" />
    </svg>
  )
}

export const MARK_LABELS: Record<MarkKind | 'interval', string> = {
  predicted: 'Previsto',
  interval: 'Intervalo de 80%',
  real: 'Curtidas reais',
  median: 'Mediana do canal',
}

const LEGEND_SIZE: Record<MarkKind, string> = {
  predicted: 'size-2.5',
  real: 'size-2.5',
  median: 'h-3.5',
}

export function Legend({ kinds }: { kinds: MarkKind[] }) {
  return (
    <ul className="flex flex-wrap gap-x-5 gap-y-1.5 text-[13px] text-body">
      {kinds.slice(0, 1).map((kind) => (
        <LegendItem key={kind} kind={kind} />
      ))}
      <li className="flex items-center gap-2">
        <span className="h-2.5 w-6 rounded-full bg-interval" aria-hidden="true" />
        {MARK_LABELS.interval}
      </li>
      {kinds.slice(1).map((kind) => (
        <LegendItem key={kind} kind={kind} />
      ))}
    </ul>
  )
}

function LegendItem({ kind }: { kind: MarkKind }) {
  return (
    <li className="flex items-center gap-2">
      <Mark kind={kind} className={LEGEND_SIZE[kind]} />
      {MARK_LABELS[kind]}
    </li>
  )
}
