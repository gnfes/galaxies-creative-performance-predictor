import type { components } from './api-schema'

type Schemas = components['schemas']
export type Status = Schemas['Status']
export type Channel = Schemas['Channel']
export type Prediction = Schemas['Prediction']
export type PredictionRequest = Schemas['PredictionRequest']
export type Ranking = Schemas['Ranking']
export type RankingRequest = Schemas['RankingRequest']
export type ComparedCreative = Schemas['ComparedCreative']
export type Backtest = Schemas['Backtest']
export type BacktestRequest = Schemas['BacktestRequest']
export type Sector = Channel['sector']
export type Kind = Channel['kind']

async function readJson<T>(response: Response): Promise<T> {
  // Um site estático responde com o index.html a qualquer endereço.
  const isJson = response.headers.get('content-type')?.includes('application/json')
  const body = isJson ? await response.json() : null
  if (!response.ok || !isJson) {
    const detail = body?.detail
    throw new Error(typeof detail === 'string' ? detail : 'A API não respondeu como esperado.')
  }
  return body as T
}

export const getStatus = () => fetch('/api/status').then((r) => readJson<Status>(r))

export const getChannels = () => fetch('/api/channels').then((r) => readJson<Channel[]>(r))

function post<T>(url: string, request: object, files: [name: string, file: File][]) {
  const form = new FormData()
  form.append('payload', JSON.stringify(request))
  for (const [name, file] of files) form.append(name, file)
  return fetch(url, { method: 'POST', body: form }).then((r) => readJson<T>(r))
}

export const postPrediction = (request: PredictionRequest, video: File | null) =>
  post<Prediction>('/api/predictions', request, video ? [['video', video]] : [])

export const postRanking = (request: RankingRequest, videos: File[]) =>
  post<Ranking>(
    '/api/rankings',
    request,
    videos.map((video) => ['videos', video]),
  )

export const postBacktest = (request: BacktestRequest) =>
  fetch('/api/backtests', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(request),
  }).then((r) => readJson<Backtest>(r))
