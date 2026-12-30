import { ChevronDown } from 'lucide-react'
import { RankedIntervals } from '@/components/charts/ranked-intervals'
import { Explanation } from '@/components/explanation'
import { Card } from '@/components/ui/card'
import { PredictionDetails } from '@/features/predict/prediction-result'
import type { Ranking } from '@/lib/api'
import { useResultFocus } from '@/lib/use-result-focus'
import { Verdict } from './verdict-view'

const shorten = (caption: string) =>
  caption.length > 48 ? `${caption.slice(0, 48).replace(/\s+\S*$/, '')}…` : caption

type Props = { ranking: Ranking; captions: string[]; withLlm: boolean; fresh: boolean }

/** `captions[0]` é a legenda do `criativo 1`, o nome que a API dá a ele. */
export function CompareResult({ ranking, captions, withLlm, fresh }: Props) {
  const heading = useResultFocus(fresh)
  const items = ranking.predictions.map((prediction) => ({
    id: prediction.creative_id,
    title: captions[Number(prediction.creative_id.split(' ')[1]) - 1] ?? prediction.creative_id,
    predicted: prediction.predicted_metric,
    low: prediction.interval_low,
    high: prediction.interval_high,
    prediction,
  }))

  return (
    <section aria-labelledby="ranking" className="rise grid grid-cols-[minmax(0,1fr)] gap-5">
      <Card>
        <h2 id="ranking" ref={heading} tabIndex={-1} className="scroll-mt-24 text-xl outline-none">
          Do mais ao menos promissor
        </h2>
        <div className="mt-2">
          <Verdict items={items} />
        </div>
        <RankedIntervals items={items} />
      </Card>
      <Explanation
        text={ranking.explanation?.replace(/criativo (\d)/gi, (name, n) => {
          const caption = captions[Number(n) - 1]
          return caption ? `criativo “${shorten(caption)}”` : name
        })}
        byLlm={ranking.explained_by_llm}
        requested={withLlm}
      />
      {items.map(({ id, title, prediction }) => (
        <details key={id} className="group">
          <summary className="flex cursor-pointer list-none items-center justify-between gap-4 rounded-2xl border border-line bg-surface px-5 py-4 text-ink shadow-card">
            <span className="min-w-0 truncate">
              <span className="text-muted first-letter:uppercase">Detalhes de </span>
              {title}
            </span>
            <ChevronDown
              className="size-5 shrink-0 text-muted transition-transform group-open:rotate-180"
              aria-hidden="true"
            />
          </summary>
          <PredictionDetails prediction={prediction} withLlm={false} />
        </details>
      ))}
    </section>
  )
}
