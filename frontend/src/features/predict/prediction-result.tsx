import { TriangleAlert } from 'lucide-react'
import { DriverBars } from '@/components/charts/driver-bars'
import { FuturesFigure } from '@/components/charts/futures-figure'
import { Explanation } from '@/components/explanation'
import { BigNumber } from '@/components/ui/big-number'
import { Card, CardTitle } from '@/components/ui/card'
import type { Prediction } from '@/lib/api'
import { formatLikes, formatTimes } from '@/lib/format'
import { BAND_LABELS, BLOCKS } from '@/lib/labels'
import { useResultFocus } from '@/lib/use-result-focus'

type Props = {
  prediction: Prediction
  caption: string
  withLlm: boolean
  /** Acabou de chegar: a tela vai até ele. */
  fresh: boolean
}

export function PredictionResult({ prediction, caption, withLlm, fresh }: Props) {
  const heading = useResultFocus(fresh)
  return (
    <section aria-labelledby="result" className="rise">
      <h2
        id="result"
        ref={heading}
        tabIndex={-1}
        className="max-w-3xl scroll-mt-24 text-xl outline-none"
      >
        {caption}
      </h2>
      <PredictionDetails prediction={prediction} withLlm={withLlm} />
    </section>
  )
}

export function PredictionDetails({
  prediction: p,
  withLlm,
}: Pick<Props, 'prediction' | 'withLlm'>) {
  const drivers = p.top_drivers ?? []
  const comparables = p.comparables ?? []
  const attributes = Object.entries(p.attributes ?? {})
  const used = BLOCKS.filter(({ id }) => p.blocks_used?.includes(id))

  return (
    <>
      <div className="mt-4 grid gap-5 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <p className="text-ink">
            <BigNumber value={p.predicted_metric} />
            <span className="mt-3 block text-[17px] text-body">curtidas previstas</span>
          </p>
          <p className="mt-4 max-w-xl text-[17px] leading-relaxed">
            <strong className="font-semibold text-ink">{BAND_LABELS[p.band]}</strong>, com{' '}
            {formatTimes(p.relative_to_channel)} a mediana dele. O intervalo de 80% vai de{' '}
            {formatLikes(p.interval_low)} a {formatLikes(p.interval_high)} curtidas.
          </p>
          <div className="mt-5">
            <FuturesFigure
              predicted={p.predicted_metric}
              low={p.interval_low}
              high={p.interval_high}
              reference={{ kind: 'median', value: p.channel_median_likes }}
            />
          </div>
          {used.length > 0 && (
            <p className="mt-5 text-[13px] text-muted">
              O modelo usou:{' '}
              {used.map(({ label }) => label.charAt(0).toLowerCase() + label.slice(1)).join('; ')}.
            </p>
          )}
        </Card>

        <div className="grid content-start gap-5">
          {p.confidence_flag && (
            <Card className="border-warn/20 bg-warn-soft shadow-none">
              <CardTitle className="flex items-center gap-2 text-warn">
                <TriangleAlert className="size-4.5" aria-hidden="true" />
                Baixa confiança
              </CardTitle>
              <ul className="mt-2 grid gap-1.5 text-sm leading-relaxed">
                {p.confidence_reasons?.map((reason) => (
                  <li key={reason} className="first-letter:uppercase">
                    {reason}
                  </li>
                ))}
              </ul>
            </Card>
          )}
          <Explanation text={p.explanation} byLlm={p.explained_by_llm} requested={withLlm} />
        </div>

        {drivers.length > 0 && (
          <Card className="lg:col-span-2">
            <CardTitle>O que mais pesou</CardTitle>
            <p className="mt-1 mb-2 text-sm">
              Quanto cada fator muda as curtidas previstas, sem mexer nos outros.
            </p>
            <DriverBars drivers={drivers} />
          </Card>
        )}

        {attributes.length > 0 && (
          <Card>
            <CardTitle>O que foi extraído do vídeo</CardTitle>
            <dl className="mt-3 max-h-80 overflow-y-auto text-sm">
              {attributes.map(([name, value]) => (
                <div key={name} className="flex justify-between gap-4 border-line border-t py-1.5">
                  <dt className="first-letter:uppercase">{name}</dt>
                  <dd className="text-right text-ink">
                    {typeof value === 'number' ? value.toLocaleString('pt-BR') : value}
                  </dd>
                </div>
              ))}
            </dl>
          </Card>
        )}
      </div>

      {comparables.length > 0 && (
        <Card className="mt-5">
          <CardTitle>Shorts reais parecidos</CardTitle>
          <ul className="mt-2 divide-y divide-line">
            {comparables.map((c) => (
              <li
                key={c.video_id}
                className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1 py-2.5 text-sm"
              >
                <span className="min-w-0 flex-1 basis-72">
                  <a
                    href={c.url}
                    target="_blank"
                    rel="noreferrer"
                    className="text-ink underline decoration-line-strong underline-offset-4 hover:decoration-brand"
                  >
                    {c.title}
                  </a>
                  <span className="text-muted"> · {c.channel}</span>
                </span>
                <span className="tabular-nums">
                  {c.likes === null ? 'curtidas ocultas' : `${formatLikes(c.likes)} curtidas`},{' '}
                  {formatTimes(c.relative_to_channel)} a mediana
                </span>
              </li>
            ))}
          </ul>
        </Card>
      )}
      {p.notes?.map((note) => (
        <p key={note} className="mt-3 text-[13px] text-muted">
          {note}
        </p>
      ))}
    </>
  )
}
