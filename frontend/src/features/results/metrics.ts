import type results from '@/data/results.json'

export type Experiment = (typeof results.blocks)[number] | (typeof results.llm)[number]

const decimals = (digits: number) =>
  new Intl.NumberFormat('pt-BR', { minimumFractionDigits: digits, maximumFractionDigits: digits })
const two = decimals(2)
const three = decimals(3)
export const formatPercent = (value: number) => `${decimals(1).format(100 * value)}%`
export const formatThree = (value: number | null) => (value === null ? 'n/a' : three.format(value))

type Metric = {
  id: string
  name: string
  explanation: string
  value: (row: Experiment) => number | null
  format: (value: number) => string
  domain: [number, number]
  /** Sem valor fixo, a referência é o baseline do próprio gráfico. */
  reference: { value?: number; label: string }
  higherIsBetter: boolean
}

export const METRICS: [Metric, ...Metric[]] = [
  {
    id: 'pairs',
    name: 'Ordem certa',
    explanation:
      'Entre dois Shorts do mesmo canal, em quantos pares o modelo acerta qual rende mais. É a métrica que mais importa para escolher qual versão publicar.',
    value: (row) => row.pairwise_accuracy,
    format: formatPercent,
    domain: [0.46, 0.72],
    reference: { value: 0.5, label: 'Chute: 50%' },
    higherIsBetter: true,
  },
  {
    id: 'error',
    name: 'Tamanho do erro',
    explanation:
      'Por quantas vezes a previsão erra as curtidas, em média geométrica: 2× quer dizer prever o dobro ou a metade. Quanto menor, melhor.',
    // O erro medido é em log; a exponencial o devolve em "vezes".
    value: (row) => Math.exp(row.mae_log),
    format: (value) => `${two.format(value)}×`,
    domain: [1.7, 3.4],
    reference: { label: 'Mediana do canal' },
    higherIsBetter: false,
  },
  {
    id: 'spearman',
    name: 'Correlação no canal',
    explanation:
      'Quanto a ordem prevista acompanha a real dentro de cada canal (Spearman): 0 é nenhuma relação e 1 é a mesma ordem.',
    value: (row) => row.spearman_within_channel,
    format: (value) => two.format(value),
    domain: [-0.08, 0.52],
    reference: { value: 0, label: 'Sem relação: 0' },
    higherIsBetter: true,
  },
]

export const EXPERIMENT_LABELS: Record<string, string> = {
  baseline_mediana_canal: 'Repetir a mediana do canal',
  lgbm_metadados: 'Legenda, horário e histórico',
  lgbm_sinais: '+ imagem, cortes e áudio',
  lgbm_embeddings: '+ tema do título, cenas e fala',
  lgbm_extrator: '+ avaliação do vídeo por IA (modelo final)',
  lgbm_extrator_sem_rubrica_na_previsao: 'Modelo final sem a avaliação por IA na hora de prever',
  'llm_sem_modelo_gemma4:12b': 'LLM sozinho (gemma4:12b)',
  lgbm_todos_os_blocos: 'Modelo treinado',
}

export function toRows(experiments: Experiment[], metric: Metric, highlight: string) {
  const baseline = experiments.find((e) => e.id === 'baseline_mediana_canal')
  const reference = metric.reference.value ?? (baseline ? (metric.value(baseline) ?? 0) : 0)
  const rows = experiments.map((experiment) => {
    const value = metric.value(experiment)
    return {
      id: experiment.id,
      label: EXPERIMENT_LABELS[experiment.id] ?? experiment.id,
      value,
      better: value !== null && value > reference === metric.higherIsBetter,
      highlight: experiment.id === highlight,
    }
  })
  return { rows, reference: { value: reference, label: metric.reference.label } }
}
