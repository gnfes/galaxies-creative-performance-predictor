import { cleanup, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { createMemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import type { Prediction } from '@/lib/api'
import { App, queryClient, routes } from './app'

const channel = {
  channel_id: 'UC1',
  name: 'Canal A',
  sector: 'moda',
  region: 'br',
  kind: 'marca',
  country: 'BR',
  holdout: false,
}
const prediction: Prediction = {
  creative_id: 'criativo',
  predicted_metric: 1240,
  interval_low: 520,
  interval_high: 3380,
  relative_to_channel: 1.4,
  band: 'acima',
  channel_median_likes: 885,
  confidence_flag: true,
  confidence_reasons: ['histórico desatualizado'],
  explanation: 'texto padrão',
  explained_by_llm: false,
  blocks_used: ['metadados', 'extrator'],
  comparables: [],
  top_drivers: [
    { feature: 'title_pc', label: 'tema do título', value: '', effect: 0.1, direction: 'aumenta' },
  ],
}

const nissan = { ...channel, channel_id: 'UCzzNat', name: 'Nissan do Brasil', sector: 'automotivo' }

const json = (body: unknown, status = 200) => Response.json(body, { status })
const open = (path: string) =>
  render(<App appRouter={createMemoryRouter(routes, { initialEntries: [path] })} />)

beforeEach(() => {
  vi.stubGlobal('scrollTo', () => {})
})
afterEach(() => {
  cleanup()
  queryClient.clear()
  vi.unstubAllGlobals()
})

test('sem API, abre como demonstração', async () => {
  // Um site estático devolve o index.html, com status 200, em /api/status.
  const html = () => new Response('<html>', { headers: { 'content-type': 'text/html' } })
  vi.stubGlobal('fetch', async () => html())
  open('/')
  expect(await screen.findByText(/Esta é a demonstração/)).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: 'Prever' })).not.toBeInTheDocument()
})

test('o exemplo diz o previsto, o real e se caiu no intervalo', () => {
  vi.stubGlobal('fetch', async () => json({}, 404))
  open('/exemplos/chevroletbrasil/1')
  expect(screen.getByText('Acima do intervalo')).toBeInTheDocument()
  expect(
    screen.getByRole('img', { name: /Previsto 137, .* de 34 a 1\.001, curtidas reais 10\.100/ }),
  ).toBeInTheDocument()
})

test('prevê com o canal escolhido e mostra o resultado', async () => {
  const sent: FormData[] = []
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    if (url === '/api/status') return json({ has_base: true, history_end: null })
    if (url === '/api/channels') return json([channel])
    sent.push(init?.body as FormData)
    return json(prediction)
  })
  const user = userEvent.setup()
  open('/')

  const submit = await screen.findByRole('button', { name: 'Prever' })
  expect(submit).toBeDisabled()
  await user.click(screen.getByRole('button', { name: 'Canal: Escolher canal' }))
  await user.click(await screen.findByText('Canal A'))
  await user.type(screen.getByLabelText('Legenda do Short'), 'Look do dia')
  await user.click(submit)

  expect(await screen.findByText('curtidas previstas')).toBeInTheDocument()
  expect(screen.getByText('Baixa confiança')).toBeInTheDocument()
  expect(screen.getByText('+11%')).toBeInTheDocument()
  expect(
    screen.getByText(
      'O modelo usou: legenda, horário e histórico do canal; avaliação do vídeo por IA.',
    ),
  ).toBeInTheDocument()
  const request = JSON.parse(String(sent[0]?.get('payload')))
  expect(request).toMatchObject({
    caption: 'Look do dia',
    sector: 'moda',
    duration_s: 30,
    use_vlm: false,
    channel: { channel_id: 'UC1', country: 'BR' },
  })
})

test('uma falha da previsão aparece na tela', async () => {
  vi.stubGlobal('fetch', async (url: string) => {
    if (url === '/api/status') return json({ has_base: true, history_end: null })
    if (url === '/api/channels') return json([channel])
    return json({ detail: 'Não foi possível prever: modelo ausente' }, 500)
  })
  const user = userEvent.setup()
  open('/')
  await user.click(await screen.findByRole('button', { name: 'Canal: Escolher canal' }))
  await user.click(await screen.findByText('Canal A'))
  await user.type(screen.getByLabelText('Legenda do Short'), 'Look do dia')
  await user.click(screen.getByRole('button', { name: 'Prever' }))
  expect(await screen.findByRole('alert')).toHaveTextContent('modelo ausente')
})

test('compara os Shorts gravados e soma cem simulações', async () => {
  vi.stubGlobal('fetch', async () => json({}, 404))
  const user = userEvent.setup()
  open('/comparar')
  const wins = screen.getAllByText(/venceu \d+ de 100 simulações/)
  const total = wins.reduce((sum, el) => sum + Number(el.textContent?.match(/\d+/)?.[0]), 0)
  expect(wins).toHaveLength(3)
  expect(total).toBe(100)

  // Aqui a ordem em relação ao canal difere da ordem em curtidas.
  await user.selectOptions(screen.getByLabelText('Canal'), 'camilagaio')
  expect(screen.queryByText(/de 100 simulações/)).not.toBeInTheDocument()
  expect(screen.getByText(/a simulação de curtidas não aparece aqui/)).toBeInTheDocument()
})

test('os resultados abrem com os pares na ordem certa', () => {
  vi.stubGlobal('fetch', async () => json({}, 404))
  open('/resultados')
  expect(screen.getByRole('img', { name: /^65 de cada 100 pares/ })).toBeInTheDocument()
})

/** API com a base até 28/08/2026 e dois canais; `answer` responde à previsão. */
function stubApi(answer: () => Response) {
  vi.stubGlobal('fetch', async (url: string) => {
    if (url === '/api/status') {
      return json({ has_base: true, history_end: '2026-08-28T21:00:00Z' })
    }
    if (url === '/api/channels') return json([channel, nissan])
    return answer()
  })
}

test('a busca acha o canal pelo nome, e não pelas letras do id', async () => {
  stubApi(() => json(prediction))
  const user = userEvent.setup()
  open('/')
  await user.click(await screen.findByRole('button', { name: 'Canal: Escolher canal' }))
  const search = await screen.findByPlaceholderText('Buscar canal')
  await user.type(search, 'zz')
  expect(screen.queryAllByRole('option')).toHaveLength(0)
  expect(screen.getByText('Nenhum canal com esse nome.')).toBeInTheDocument()
  await user.clear(search)
  await user.type(search, 'níss{Enter}')
  expect(screen.getByRole('button', { name: 'Canal: Nissan do Brasil' })).toBeInTheDocument()
})

test('avisa até onde vai a base e quando o LLM não respondeu, e guarda o resultado', async () => {
  stubApi(() => json(prediction))
  const user = userEvent.setup()
  open('/')
  expect(await screen.findByText(/A base vai até 28\/08\/2026/)).toBeInTheDocument()
  await user.click(await screen.findByRole('button', { name: 'Canal: Escolher canal' }))
  await user.click(await screen.findByText('Canal A'))
  await user.type(screen.getByLabelText('Legenda do Short'), 'Look do dia')
  await user.click(screen.getByRole('button', { name: 'Prever' }))
  expect(await screen.findByText(/O LLM local não respondeu/)).toBeInTheDocument()
  expect(screen.queryByText('texto padrão')).not.toBeInTheDocument()

  await user.click(screen.getByRole('link', { name: 'Resultados' }))
  expect(screen.queryByText('curtidas previstas')).not.toBeInTheDocument()
  await user.click(screen.getByRole('link', { name: 'Prever' }))
  expect(await screen.findByText('curtidas previstas')).toBeInTheDocument()
})

test('na comparação, troca "criativo N" pela legenda e diz quando há empate', async () => {
  const best = { ...prediction, creative_id: 'criativo 2' }
  const other = { ...prediction, creative_id: 'criativo 1' }
  stubApi(() =>
    json({
      predictions: [best, other],
      explanation: 'O criativo 2 deve render mais.',
      explained_by_llm: true,
    }),
  )
  const user = userEvent.setup()
  open('/comparar')
  await user.click(await screen.findByRole('button', { name: 'Canal: Escolher canal' }))
  await user.click(await screen.findByRole('option', { name: /Canal A/ }))
  await user.type(screen.getByLabelText('Legenda do criativo 1'), 'Versão azul')
  await user.type(screen.getByLabelText('Legenda do criativo 2'), 'Versão verde')
  await user.click(screen.getByRole('button', { name: 'Comparar' }))
  expect(await screen.findByText('O criativo “Versão verde” deve render mais.')).toBeInTheDocument()
  const result = screen.getByRole('region', { name: 'Ordem prevista pelo modelo' })
  expect(within(result).getByText('Empate técnico')).toBeInTheDocument()
})

test('um endereço que não existe diz isso', () => {
  vi.stubGlobal('fetch', async () => json({}, 404))
  open('/nada-aqui')
  expect(screen.getByRole('heading', { name: 'Página não encontrada' })).toBeInTheDocument()
})

test('confere o gravado sem a API e não oferece prever de novo', () => {
  vi.stubGlobal('fetch', async () => json({}, 404))
  open('/conferir?canal=chevroletbrasil')
  const result = screen.getByRole('region', { name: 'Chevrolet Brasil, previsão gravada' })
  expect(within(result).getAllByText(/^fez /)).toHaveLength(5)
  expect(screen.queryByRole('button', { name: 'Prever de novo' })).not.toBeInTheDocument()
})

test('com a API, prevê de novo o canal escolhido e volta ao gravado nos outros', async () => {
  const sent: unknown[] = []
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    if (url === '/api/status') return json({ has_base: true, history_end: null })
    if (url === '/api/channels')
      return json([{ ...nissan, holdout: true, name: 'Chevrolet Brasil' }])
    sent.push(JSON.parse(String(init?.body)))
    const shorts = [
      { title: 'Short A', likes: 900, prediction },
      { title: 'Short B', likes: 9000, prediction: { ...prediction, creative_id: 'outro' } },
    ]
    return json({ shorts, pairs_right: 0, pairs_total: 1 })
  })
  const user = userEvent.setup()
  open('/conferir?canal=chevroletbrasil')
  await user.click(await screen.findByRole('button', { name: 'Prever de novo' }))
  const result = await screen.findByRole('region', { name: 'Chevrolet Brasil, previsto agora' })
  expect(within(result).getByText('Short B')).toBeInTheDocument()
  expect(result).toHaveTextContent('na ordem certa0 de 1')
  expect(result).toHaveTextContent('do intervalo1 de 2')
  // O Google só recebe o vídeo se a pessoa marcar.
  expect(sent).toEqual([{ channel_id: 'UCzzNat', count: 5, use_video: true, use_vlm: false }])

  await user.selectOptions(screen.getByLabelText('Canal'), 'camilagaio')
  expect(screen.getByRole('region', { name: /previsão gravada$/ })).toBeInTheDocument()

  // Pelo menu, o endereço volta sem o canal: abre no último que foi previsto.
  await user.click(screen.getByRole('link', { name: 'Resultados' }))
  await user.click(screen.getByRole('link', { name: 'Conferir' }))
  expect(
    screen.getByRole('region', { name: 'Chevrolet Brasil, previsto agora' }),
  ).toBeInTheDocument()
})
