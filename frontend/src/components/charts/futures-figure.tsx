import { formatLikes, formatTick } from '@/lib/format'
import { FUTURES, futures } from '@/lib/futures'
import { useWidth } from '@/lib/use-width'
import { cn } from '@/lib/utils'
import { MARK_LABELS, Mark, type MarkKind } from './marks'
import { likesScale, likesTicks } from './scale'

type Props = {
  predicted: number
  low: number
  high: number
  /** O valor de comparação: as curtidas reais ou a mediana do canal. */
  reference: { kind: Exclude<MarkKind, 'predicted'>; value: number }
}

/** Empilha os pontos em colunas, como areia caindo no lugar de cada valor. */
function stack(xs: number[], dot: number) {
  const heights = new Map<number, number>()
  return xs.map((x) => {
    const column = Math.round(x / dot)
    const level = heights.get(column) ?? 0
    heights.set(column, level + 1)
    return { x: column * dot, level }
  })
}

/** A previsão como 100 futuros igualmente prováveis: 80 deles no intervalo. */
export function FuturesFigure({ predicted, low, high, reference }: Props) {
  const [ref, width] = useWidth<HTMLDivElement>()
  const outcomes = futures({ predicted, low, high })
  const scale = likesScale([...outcomes, reference.value], 0.05)
  const x = (likes: number) => (scale(likes) / 100) * width
  const dot = Math.min(Math.max(width / 52, 9), 17)
  const dots = stack(outcomes.map(x), dot)
  const base = Math.max(...dots.map((d) => d.level)) * dot + dot + 64
  const referenceX = x(reference.value)

  return (
    <figure>
      <div
        ref={ref}
        role="img"
        aria-label={`Previsto ${formatLikes(predicted)}, intervalo de 80% de ${formatLikes(low)} a ${formatLikes(high)}, ${MARK_LABELS[reference.kind].toLowerCase()} ${formatLikes(reference.value)}.`}
        className="relative select-none"
        style={{ height: base + 52 }}
      >
        <div
          className="absolute rounded-2xl bg-linear-to-t from-brand-soft to-transparent"
          style={{ left: x(low), width: x(high) - x(low), top: 40, height: base - 40 }}
        />
        {dots.map((d, i) => {
          const inside = i >= FUTURES * 0.1 && i < FUTURES * 0.9
          return (
            <span
              // Os futuros não mudam de ordem: a posição é a identidade.
              // biome-ignore lint/suspicious/noArrayIndexKey: idem
              key={i}
              className={cn(
                'absolute rounded-full motion-safe:animate-[land_0.9s_cubic-bezier(0.2,0.7,0.2,1)_backwards]',
                inside ? 'bg-predicted' : 'bg-interval',
              )}
              style={{
                width: dot - 2.5,
                height: dot - 2.5,
                left: d.x - dot / 2 + 1,
                top: base - (d.level + 1) * dot,
                animationDelay: `${((i * 37) % FUTURES) * 9}ms`,
              }}
            />
          )
        })}
        <div className="absolute inset-x-0 h-px bg-line-strong" style={{ top: base }} />
        {likesTicks(scale, width < 480 ? 20 : 12).map((tick) => (
          <span
            key={tick}
            className="absolute -translate-x-1/2 whitespace-nowrap text-[13px] text-muted tabular-nums"
            style={{ left: x(tick), top: base + 18 }}
          >
            {formatTick(tick)}
          </span>
        ))}
        <Pointer
          x={referenceX}
          width={width}
          top={base}
          kind={reference.kind}
          value={reference.value}
        />
      </div>
      <figcaption className="max-w-xl text-[13px] leading-relaxed text-muted">
        Cada ponto é um de 100 resultados simulados a partir da previsão, todos com a mesma chance.
        Os 80 azul-escuros formam o intervalo. Curtidas cerca de 90 dias após a publicação, em
        escala logarítmica.
      </figcaption>
    </figure>
  )
}

type PointerProps = {
  x: number
  width: number
  top: number
  kind: Exclude<MarkKind, 'predicted'>
  value: number
}

function Pointer({ x, width, top, kind, value }: PointerProps) {
  const side =
    x < 80
      ? 'items-start -ml-2'
      : x > width - 80
        ? 'items-end -translate-x-full ml-2'
        : 'items-center -translate-x-1/2'
  return (
    <>
      <div className="absolute w-px bg-ink" style={{ left: x, top: 46, height: top - 46 }} />
      <div className="absolute -translate-1/2" style={{ left: x, top }}>
        <Mark kind={kind} className={kind === 'real' ? 'size-5' : 'h-6'} />
      </div>
      <div
        className={cn('absolute top-0 flex flex-col whitespace-nowrap leading-tight', side)}
        style={{ left: x }}
      >
        <span className="text-[13px] text-body">{MARK_LABELS[kind]}</span>
        <span className="text-xl font-semibold text-ink">{formatLikes(value)}</span>
      </div>
    </>
  )
}
