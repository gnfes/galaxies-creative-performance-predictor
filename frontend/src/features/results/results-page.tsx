import type { ReactNode } from 'react'
import { Lollipop } from '@/components/charts/lollipop'
import { Page } from '@/components/page'
import { BigNumber } from '@/components/ui/big-number'
import { Card, CardTitle } from '@/components/ui/card'
import { Segmented } from '@/components/ui/segmented'
import results from '@/data/results.json'
import { allShorts, countInside } from '@/features/examples/data'
import { useUrlState } from '@/lib/use-url-state'
import { HundredPairs } from './hundred-pairs'
import {
  EXPERIMENT_LABELS,
  type Experiment,
  formatPercent,
  formatThree,
  METRICS,
  toRows,
} from './metrics'

const model = results.blocks.find((row) => row.id === 'lgbm_extrator')
const right = Math.round(100 * (model?.pairwise_accuracy ?? 0))
const COVERAGE = [
  { id: 'test', label: 'Teste do projeto', value: results.coverage.test },
  {
    id: 'unseen',
    label: 'Canais nunca vistos (só metadados e texto)',
    value: results.coverage.unseen_channels,
  },
  {
    id: 'demo',
    label: 'Shorts da demonstração',
    value: countInside(allShorts) / allShorts.length,
  },
]

export function ResultsPage() {
  const [metricId, setMetricId] = useUrlState('metrica', METRICS[0].id)
  const metric = METRICS.find((m) => m.id === metricId) ?? METRICS[0]

  return (
    <Page className="grid gap-8">
      <title>Resultados · Creative Predictor</title>
      <header className="grid items-end gap-x-14 gap-y-8 lg:grid-cols-[minmax(0,26rem)_minmax(0,1fr)]">
        <div>
          <BigNumber value={right} />
          <h1 className="mt-5 text-2xl leading-snug sm:text-[28px]">
            de cada 100 pares de Shorts na ordem certa
          </h1>
          <p className="mt-3 text-[17px] leading-relaxed">
            Para cada par de Shorts do mesmo canal, o modelo diz qual deve render mais. O teste usa{' '}
            {model?.n} Shorts do Brasil publicados de junho a agosto de 2026, que não entraram no
            treino.
          </p>
        </div>
        <HundredPairs right={right} />
      </header>

      <div>
        <Segmented
          label="Métrica"
          options={METRICS.map((m) => ({ value: m.id, label: m.name }))}
          value={metric.id}
          onChange={setMetricId}
        />
        <p className="mt-3 max-w-2xl text-[15px] leading-relaxed" aria-live="polite">
          {metric.explanation}
        </p>
      </div>

      <div className="grid items-start gap-5">
        <Chart
          title="Quanto cada fonte de dados acrescenta"
          text={`${results.blocks[0]?.n} Shorts com vídeo. Cada linha soma uma fonte às anteriores.`}
          experiments={results.blocks}
          highlight="lgbm_extrator"
          metric={metric}
        />
        <Chart
          title="Modelo treinado × LLM sem modelo"
          text={`${results.llm[0]?.n} Shorts. O LLM recebeu o título, cenas e fala do vídeo e o histórico do canal e estimou as curtidas sem o modelo.`}
          experiments={results.llm}
          highlight="lgbm_todos_os_blocos"
          metric={metric}
        />
        <Card>
          <CardTitle>Acerto do intervalo de 80%</CardTitle>
          <p className="mt-1 mb-3 max-w-2xl text-sm leading-relaxed">
            As curtidas reais deveriam cair no intervalo em 80% dos casos. Na demonstração, o acerto
            é bem menor: vários daqueles canais têm histórico desatualizado, o caso em que o modelo
            mais erra.
          </p>
          <Lollipop
            rows={COVERAGE.map((row) => ({ ...row, better: false }))}
            domain={[0.3, 1]}
            reference={{ value: 0.8, label: 'Esperado: 80%' }}
            format={formatPercent}
          />
        </Card>
      </div>
    </Page>
  )
}

type ChartProps = {
  title: string
  text: ReactNode
  experiments: Experiment[]
  highlight: string
  metric: (typeof METRICS)[number]
}

function Chart({ title, text, experiments, highlight, metric }: ChartProps) {
  const { rows, reference } = toRows(experiments, metric, highlight)
  return (
    <Card>
      <CardTitle>{title}</CardTitle>
      <p className="mt-1 mb-3 text-sm">{text}</p>
      <Lollipop rows={rows} domain={metric.domain} reference={reference} format={metric.format} />
      <details className="mt-4 text-sm">
        <summary className="w-fit cursor-pointer text-body hover:text-ink">
          Ver todos os números
        </summary>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full min-w-xl text-left tabular-nums">
            <thead>
              <tr className="text-[13px] text-muted [&_th]:pb-2 [&_th]:font-normal [&_th+th]:text-right">
                <th scope="col">Modelo</th>
                <th scope="col">MAE log</th>
                <th scope="col">Spearman no canal</th>
                <th scope="col">Par a par</th>
                <th scope="col">F1 das faixas</th>
              </tr>
            </thead>
            <tbody>
              {experiments.map((row) => (
                <tr key={row.id} className="border-line border-t [&_td]:py-2 [&_td]:text-right">
                  <th scope="row" className="py-2 pr-4 font-normal text-ink">
                    {EXPERIMENT_LABELS[row.id] ?? row.id}
                  </th>
                  <td>{formatThree(row.mae_log)}</td>
                  <td>{formatThree(row.spearman_within_channel)}</td>
                  <td>{formatThree(row.pairwise_accuracy)}</td>
                  <td>{formatThree(row.band_f1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </Card>
  )
}
