import { formatLikes, formatTick } from '@/lib/format'
import { IntervalStrip } from './interval-strip'
import { Legend } from './marks'
import { likesScale, likesTicks } from './scale'

export type RankedItem = {
  id: string
  title: string
  predicted: number
  low: number
  high: number
  real?: number
}

/** Criativos em ordem, na mesma escala, para ver onde os intervalos se cruzam. */
export function RankedIntervals({ items }: { items: RankedItem[] }) {
  const scale = likesScale(
    items.flatMap((i) => [i.low, i.high, ...(i.real === undefined ? [] : [i.real])]),
    0.06,
  )
  const ticks = likesTicks(scale, 16)
  const showReal = items.some((i) => i.real !== undefined)

  return (
    <div>
      <Legend kinds={showReal ? ['predicted', 'real'] : ['predicted']} />
      <ol className="mt-4">
        {items.map((item, index) => (
          <li
            key={item.id}
            className="grid grid-cols-[1.75rem_minmax(0,1fr)] items-center gap-x-3 gap-y-2 border-line border-t py-4 md:grid-cols-[1.75rem_minmax(0,1fr)_minmax(0,1.5fr)]"
          >
            <span className="text-lg font-semibold text-ink">{index + 1}</span>
            <div className="min-w-0">
              <p className="line-clamp-2 text-[15px] leading-snug text-ink">{item.title}</p>
              <p className="mt-0.5 text-[13px] tabular-nums">
                {formatLikes(item.predicted)}, de {formatLikes(item.low)} a {formatLikes(item.high)}
                {item.real !== undefined && (
                  <>
                    {' · '}
                    <strong className="font-medium text-ink">fez {formatLikes(item.real)}</strong>
                  </>
                )}
              </p>
            </div>
            <div className="relative col-span-2 md:col-span-1">
              {ticks.map((tick) => (
                <div
                  key={tick}
                  className="absolute -inset-y-2 w-px bg-line"
                  style={{ left: `${scale(tick)}%` }}
                />
              ))}
              <IntervalStrip scale={scale} {...item} />
            </div>
          </li>
        ))}
      </ol>
      <div
        className="grid gap-x-3 border-line border-t pt-1.5 md:grid-cols-[1.75rem_minmax(0,1fr)_minmax(0,1.5fr)]"
        aria-hidden="true"
      >
        <div className="relative h-5 md:col-start-3">
          {ticks.map((tick) => (
            <span
              key={tick}
              className="absolute -translate-x-1/2 whitespace-nowrap text-xs text-muted"
              style={{ left: `${scale(tick)}%` }}
            >
              {formatTick(tick)}
            </span>
          ))}
        </div>
      </div>
      <p className="mt-1 text-[13px] text-muted">
        Curtidas cerca de 90 dias após a publicação, em escala logarítmica.
      </p>
    </div>
  )
}
