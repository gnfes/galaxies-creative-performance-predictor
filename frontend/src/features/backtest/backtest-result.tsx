import { RankedIntervals, type RankedItem } from '@/components/charts/ranked-intervals'
import { Card } from '@/components/ui/card'
import { countInside } from '@/features/examples/data'
import { useResultFocus } from '@/lib/use-result-focus'

type Props = {
  title: string
  /** Na ordem do modelo. */
  shorts: (RankedItem & { real: number })[]
  pairs: [right: number, total: number]
  notes?: string[]
  fresh?: boolean
}

export function BacktestResult({ title, shorts, pairs, notes = [], fresh = false }: Props) {
  const heading = useResultFocus(fresh)
  const [right, total] = pairs
  return (
    <Card aria-labelledby="backtest">
      <h2 id="backtest" ref={heading} tabIndex={-1} className="scroll-mt-24 text-xl outline-none">
        {title}
      </h2>
      <dl className="mt-5 mb-7 grid gap-5 sm:grid-cols-2">
        <Score value={right} total={total} label="pares de Shorts na ordem certa" />
        <Score
          value={countInside(shorts)}
          total={shorts.length}
          label="curtidas reais dentro do intervalo"
        />
      </dl>
      <RankedIntervals items={shorts} />
      <p className="mt-3 text-[13px] text-muted">
        A ordem é a do desempenho previsto em relação ao histórico do canal na data de cada Short,
        que pode diferir da ordem em curtidas. Vários destes canais têm histórico desatualizado, o
        caso em que o modelo mais erra.
      </p>
      {[...new Set(notes)].map((note) => (
        <p key={note} className="mt-2 text-[13px]">
          {note}
        </p>
      ))}
    </Card>
  )
}

function Score({ value, total, label }: { value: number; total: number; label: string }) {
  return (
    <div className="flex flex-col-reverse">
      <dt className="mt-1 text-[15px]">{label}</dt>
      <dd className="text-4xl font-semibold tracking-[-0.03em] text-ink tabular-nums">
        {value} <span className="text-xl font-normal text-muted">de {total}</span>
      </dd>
    </div>
  )
}
