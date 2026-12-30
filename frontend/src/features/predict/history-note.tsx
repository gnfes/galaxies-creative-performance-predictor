import { formatDate } from '@/lib/format'

const DAY = 24 * 60 * 60 * 1000

/** Avisa quando a data escolhida fica além do que a base conhece do canal. */
export function HistoryNote({ end, dates }: { end: string | null; dates: string[] }) {
  if (!end) return null
  const last = Math.max(...dates.map((date) => new Date(date).getTime() || 0))
  if (last - new Date(end).getTime() < DAY) return null
  return (
    <p className="px-1 text-[13px] leading-snug text-muted">
      A base vai até {formatDate(end)}. O modelo não vê o que o canal postou depois disso e lê esse
      tempo como uma pausa.
    </p>
  )
}
