import { Failure, Waiting } from '@/components/feedback'
import { Page } from '@/components/page'
import { PageHeader } from '@/components/page-header'
import { postRanking, type RankingRequest } from '@/lib/api'
import { useApi } from '@/lib/use-api'
import { useLastRun } from '@/lib/use-last-run'
import { CompareForm } from './compare-form'
import { CompareResult } from './compare-result'
import { RecordedComparison } from './recorded-comparison'

export function ComparePage() {
  const { mode, channels, historyEnd } = useApi()
  const { run, last, fresh } = useLastRun(
    'ranking',
    ({ request, videos }: { request: RankingRequest; videos: File[] }) =>
      postRanking(request, videos),
  )

  return (
    <Page className="grid gap-8">
      <PageHeader title="Qual versão publicar">
        Versões de um Short do mesmo canal, na ordem em que o modelo espera que rendam.
      </PageHeader>
      {mode === 'live' && (
        <CompareForm
          channels={channels}
          historyEnd={historyEnd}
          pending={last?.status === 'pending'}
          onSubmit={(request, videos) => run({ request, videos })}
        />
      )}
      {last?.status === 'pending' && (
        <Waiting label="Lendo os criativos e consultando o modelo" since={last.submittedAt} />
      )}
      {last?.error && <Failure error={last.error} />}
      {last?.data && last.variables && (
        <CompareResult
          key={last.submittedAt}
          ranking={last.data}
          captions={last.variables.request.creatives.map((c) => c.caption)}
          withLlm={last.variables.request.with_llm ?? true}
          fresh={fresh}
        />
      )}
      <RecordedComparison />
    </Page>
  )
}
