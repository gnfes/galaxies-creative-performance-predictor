import { DemoNotice, Failure, Waiting } from '@/components/feedback'
import { Page } from '@/components/page'
import { ExampleGrid } from '@/features/examples/example-grid'
import { Galaxy } from '@/features/galaxy/galaxy'
import { type PredictionRequest, postPrediction } from '@/lib/api'
import { useApi } from '@/lib/use-api'
import { useLastRun } from '@/lib/use-last-run'
import { cn } from '@/lib/utils'
import { Composer } from './composer'
import { PredictionResult } from './prediction-result'

export function PredictPage() {
  const { mode, channels, historyEnd } = useApi()
  const { run, last, fresh } = useLastRun(
    'prediction',
    ({ request, video }: { request: PredictionRequest; video: File | null }) =>
      postPrediction(request, video),
  )

  return (
    <>
      <title>Creative Predictor</title>
      <section className="sky relative overflow-hidden border-line border-b">
        <div className="mx-auto grid max-w-[1320px] px-4 sm:px-8 lg:min-h-[calc(100dvh-4rem)] lg:grid-cols-[minmax(0,26rem)_1fr] xl:grid-cols-[minmax(0,34rem)_1fr] lg:items-center">
          <div className="relative z-10 py-10 lg:py-14">
            <h1 className="text-[clamp(2.75rem,6vw,5rem)] leading-[0.98] tracking-[-0.045em]">
              Quantas <span className="text-brand">curtidas</span> seu Short vai ter?
            </h1>
            <p className="mt-6 max-w-md text-lg leading-relaxed">
              Uma estimativa feita antes de publicar, para Shorts de moda, beleza e automotivo. O
              modelo aprendeu com cerca de 30 mil Shorts e considera o histórico do próprio canal.
            </p>
            <div
              className={cn('mt-8 min-h-28 lg:min-h-22', mode === 'live' ? 'max-w-xl' : 'max-w-md')}
            >
              {mode === 'live' && (
                <Composer
                  channels={channels}
                  historyEnd={historyEnd}
                  pending={last?.status === 'pending'}
                  onSubmit={(request, video) => run({ request, video })}
                />
              )}
              {mode === 'demo' && <DemoNotice />}
            </div>
          </div>
          <div className="-mx-4 sm:-mx-8 lg:absolute lg:inset-y-0 lg:right-0 lg:mx-0 lg:h-auto lg:w-[62%]">
            <Galaxy />
          </div>
        </div>
      </section>

      <Page className="grid gap-12">
        {last?.status === 'pending' && (
          <Waiting label="Lendo o criativo e consultando o modelo" since={last.submittedAt} />
        )}
        {last?.error && <Failure error={last.error} />}
        {last?.data && last.variables && (
          <PredictionResult
            key={last.submittedAt}
            prediction={last.data}
            caption={last.variables.request.caption}
            withLlm={last.variables.request.with_llm ?? true}
            fresh={fresh}
          />
        )}
        <ExampleGrid />
      </Page>
    </>
  )
}
