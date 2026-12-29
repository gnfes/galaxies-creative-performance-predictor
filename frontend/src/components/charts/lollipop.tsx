import { cn } from '@/lib/utils'

export type LollipopRow = {
  id: string
  label: string
  value: number | null
  /** Do lado bom da referência. */
  better: boolean
  highlight?: boolean
}

type Props = {
  rows: LollipopRow[]
  domain: [number, number]
  reference: { value: number; label: string }
  format: (value: number) => string
}

/** Distância de cada linha até uma referência comum. O comprimento é o ganho,
 * por isso o eixo não precisa começar em zero. */
export function Lollipop({ rows, domain: [min, max], reference, format }: Props) {
  const x = (value: number) => (100 * (value - min)) / (max - min)
  const zero = x(reference.value)
  return (
    <div>
      <ul>
        {rows.map((row) => (
          <li
            key={row.id}
            className="grid items-center gap-x-5 md:grid-cols-[minmax(0,17rem)_minmax(0,1fr)]"
          >
            <span
              className={cn(
                'pt-2 text-sm leading-snug md:py-2.5',
                row.highlight && 'font-semibold text-ink',
              )}
            >
              {row.label}
            </span>
            <div className="relative h-10">
              <div
                className="absolute inset-y-0 border-muted border-l-[1.5px] border-dashed"
                style={{ left: `${zero}%` }}
              />
              {row.value === null ? (
                <span
                  className="absolute top-1/2 -translate-y-1/2 pl-3 text-[13px] text-muted"
                  style={{ left: `${zero}%` }}
                >
                  não se aplica
                </span>
              ) : (
                <Row {...row} value={row.value} x={x(row.value)} zero={zero} format={format} />
              )}
            </div>
          </li>
        ))}
      </ul>
      <div className="grid gap-x-5 md:grid-cols-[minmax(0,17rem)_minmax(0,1fr)]">
        <div className="relative h-6 md:col-start-2">
          <span
            className={cn(
              'absolute top-1 whitespace-nowrap text-[13px]',
              zero > 70 ? '-translate-x-full' : zero > 20 && '-translate-x-1/2',
            )}
            style={{ left: `${zero}%` }}
          >
            {reference.label}
          </span>
        </div>
      </div>
    </div>
  )
}

type RowProps = {
  value: number
  better: boolean
  highlight?: boolean
  x: number
  zero: number
  format: (value: number) => string
}

function Row({ value, better, highlight, x, zero, format }: RowProps) {
  const same = Math.abs(x - zero) < 0.01
  const color = same ? 'bg-muted' : better ? 'bg-increase' : 'bg-decrease'
  // O valor fica do lado de fora da haste.
  const left = x < zero
  return (
    <>
      <div
        className={cn('absolute top-1/2 h-0.5 -translate-y-1/2', color)}
        style={{ left: `${Math.min(x, zero)}%`, width: `${Math.abs(x - zero)}%` }}
      />
      <div
        className={cn(
          'absolute top-1/2 -translate-1/2 rounded-full ring-2 ring-surface',
          highlight ? 'size-3.5' : 'size-2.5',
          color,
        )}
        style={{ left: `${x}%` }}
      />
      <span
        className={cn(
          'absolute top-1/2 -translate-y-1/2 px-3 text-[13px] tabular-nums text-ink',
          left && '-translate-x-full',
          highlight && 'font-semibold',
        )}
        style={{ left: `${x}%` }}
      >
        {format(value)}
      </span>
    </>
  )
}
