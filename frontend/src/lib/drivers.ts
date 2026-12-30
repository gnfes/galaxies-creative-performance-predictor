import { formatShare } from './format'

const WEEKDAYS = ['segunda', 'terça', 'quarta', 'quinta', 'sexta', 'sábado', 'domingo']
const number = new Intl.NumberFormat('pt-BR', { maximumFractionDigits: 1 })
const plain = (value: string) => number.format(Number(value))
const share = (value: string) => formatShare(Number(value), 1)

/** Fatores com valor que faz sentido para quem lê (como em `agent/graph.py`).
 * Os outros estão em escalas internas do modelo e saem só com o nome. */
const VALUES: Record<string, (value: string) => string> = {
  duration_s: plain,
  local_hour: (value) => `${plain(value)}h`,
  local_weekday: (value) => WEEKDAYS[Number(value)] ?? '',
  title_chars: plain,
  title_words: plain,
  title_hashtags: plain,
  title_emojis: plain,
  n_tags: plain,
  days_since_prev: plain,
  posts_prev_30d: plain,
  face_frames_share: share,
  face_in_hook: String,
  text_frames_share: share,
  text_in_hook: String,
  cuts: plain,
  cuts_per_10s: plain,
  first_cut_s: plain,
  speech_words_per_second: plain,
  speech_language: String,
}

const LABELS: Record<string, string> = {
  log_history_median_likes: 'tamanho do canal',
  __sem_video: 'vídeo não informado',
  __sem_rubrica: 'vídeo sem a avaliação por IA',
  __rubrica_outros_setores: 'perguntas da avaliação por IA que são de outros setores',
}

export function describeDriver({
  feature,
  label,
  value,
}: Record<'feature' | 'label' | 'value', string>) {
  const rubric = feature.startsWith('vlm_') ? (v: string) => (Number(v) ? plain(v) : v) : undefined
  const format = VALUES[feature] ?? rubric
  return { label: LABELS[feature] ?? label, value: value && format ? format(value) : '' }
}
