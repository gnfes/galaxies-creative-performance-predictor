import { Failure, Waiting } from '@/components/feedback'
import { Page } from '@/components/page'
import { PageHeader } from '@/components/page-header'
import { Card } from '@/components/ui/card'
import { channels as recorded } from '@/features/examples/data'
import { type BacktestRequest, postBacktest } from '@/lib/api'
import { SECTOR_LABELS } from '@/lib/labels'
import { useApi } from '@/lib/use-api'
import { useLastRun } from '@/lib/use-last-run'
import { useUrlState } from '@/lib/use-url-state'
import { BacktestForm } from './backtest-form'
import { BacktestResult } from './backtest-result'

/** Previsto × real de canais fora do treino. Abre com o que já está gravado;
 * com a API no ar e a base coletada, prevê de novo na hora. */
export function BacktestPage() {
  const { mode, channels } = useApi()
  const { run, last, fresh } = useLastRun('backtest', (request: BacktestRequest) =>
    postBacktest(request),
  )
  // Quem volta pelo menu, sem o canal no endereço, cai no último que previu.
  const lastName = channels.find((c) => c.channel_id === last?.variables?.channel_id)?.name
  const initial = recorded.find((c) => c.name === lastName) ?? recorded[0]
  const [id, setId] = useUrlState('canal', initial?.id ?? '')
  const saved = recorded.find((c) => c.id === id) ?? recorded[0]
  if (!saved) return null

  const channel = channels.find((c) => c.holdout && c.name === saved.name)
  // Uma previsão pedida para outro canal não aparece neste.
  const current = channel && last?.variables?.channel_id === channel.channel_id ? last : undefined

  return (
    <Page className="grid gap-8">
      <PageHeader title="O modelo acertou?">
        Os Shorts mais recentes de canais que o modelo nunca viu, previstos como se ainda não
        tivessem sido publicados, ao lado das curtidas que tiveram.
      </PageHeader>
      <div className="grid items-start gap-5 lg:grid-cols-[20rem_minmax(0,1fr)]">
        <Card className="grid grid-cols-[minmax(0,1fr)] gap-5">
          <label className="grid grid-cols-[minmax(0,1fr)] gap-1 text-[13px]">
            Canal
            <select
              value={saved.id}
              onChange={(e) => setId(e.target.value)}
              className="h-10 rounded-[9px] border border-line bg-page px-3 text-[15px] text-ink"
            >
              {recorded.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name} ({SECTOR_LABELS[c.sector]})
                </option>
              ))}
            </select>
          </label>
          {channel && (
            <BacktestForm
              pending={last?.status === 'pending'}
              onSubmit={(options) => run({ channel_id: channel.channel_id, ...options })}
            />
          )}
          {mode !== 'loading' && !channel && (
            <p className="text-sm leading-relaxed">
              Estas previsões já estavam feitas. Para prever de novo, rode o projeto no seu
              computador com a base coletada.
            </p>
          )}
        </Card>
        <div className="grid min-w-0 gap-5">
          {current?.status === 'pending' && (
            <Waiting label="Prevendo os Shorts do canal" since={current.submittedAt} />
          )}
          {current?.error && <Failure error={current.error} />}
          {current?.data ? (
            <BacktestResult
              key={current.submittedAt}
              title={`${saved.name}, previsto agora`}
              shorts={current.data.shorts.map(({ title, likes, prediction }) => ({
                id: prediction.creative_id,
                title,
                predicted: prediction.predicted_metric,
                low: prediction.interval_low,
                high: prediction.interval_high,
                real: likes,
              }))}
              pairs={[current.data.pairs_right, current.data.pairs_total]}
              notes={current.data.shorts.flatMap((s) => s.prediction.notes ?? [])}
              fresh={fresh}
            />
          ) : (
            <BacktestResult
              key={saved.id}
              title={`${saved.name}, previsão gravada`}
              shorts={saved.shorts}
              pairs={[saved.pairs_right, saved.pairs_total]}
            />
          )}
        </div>
      </div>
    </Page>
  )
}
