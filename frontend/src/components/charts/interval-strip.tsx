import { cn } from '@/lib/utils'
import { Mark } from './marks'
import type { LikesScale } from './scale'

type Props = {
  scale: LikesScale
  predicted: number
  low: number
  high: number
  real?: number
  className?: string
}

/** Uma linha dos gráficos com vários Shorts, sem rótulos: quem usa dá o texto. */
export function IntervalStrip({ scale: x, predicted, low, high, real, className }: Props) {
  return (
    <div className={cn('relative h-5', className)} aria-hidden="true">
      <div
        className="absolute top-1/2 h-2 -translate-y-1/2 rounded-full bg-interval"
        style={{ left: `${x(low)}%`, width: `${x(high) - x(low)}%` }}
      />
      <div className="absolute top-1/2 -translate-1/2" style={{ left: `${x(predicted)}%` }}>
        <Mark kind="predicted" className="size-2.5" />
      </div>
      {real !== undefined && (
        <div className="absolute top-1/2 -translate-1/2" style={{ left: `${x(real)}%` }}>
          <Mark kind="real" className="size-2.5" />
        </div>
      )}
    </div>
  )
}
