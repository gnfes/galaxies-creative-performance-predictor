import { ArrowLeft, Check, Minus } from 'lucide-react'
import { Link, useParams } from 'react-router'
import { NotFoundPage } from '@/app/not-found-page'
import { FuturesFigure } from '@/components/charts/futures-figure'
import { IntervalStrip } from '@/components/charts/interval-strip'
import { Legend } from '@/components/charts/marks'
import { likesScale } from '@/components/charts/scale'
import { Page } from '@/components/page'
import { BigNumber } from '@/components/ui/big-number'
import { Card, CardTitle } from '@/components/ui/card'
import { Tooltip } from '@/components/ui/tooltip'
import { formatLikes, formatShare } from '@/lib/format'
import { BLOCKS, KIND_LABELS, SECTOR_LABELS } from '@/lib/labels'
import { cn } from '@/lib/utils'
import {
  allShorts,
  countInside,
  findShort,
  type Outcome,
  outcome,
  type RecordedChannel,
  type RecordedShort,
  shortPath,
} from './data'
import { OutcomeBadge } from './outcome-badge'

const OUTCOME_TEXT: Record<Outcome, string> = {
  inside: 'O modelo acertou a faixa.',
  above: 'O Short foi melhor do que o modelo esperava.',
  below: 'O Short foi pior do que o modelo esperava.',
}

export function ExamplePage() {
  const { channelId, shortId } = useParams()
  const found = findShort(channelId, shortId)
  if (!found) return <NotFoundPage />
  const { channel, short } = found
  const result = outcome(short)

  return (
    <Page>
      <title>{`${short.title} · Creative Predictor`}</title>
      <Link
        to="/#canais"
        className="inline-flex items-center gap-1.5 text-sm text-body transition-colors hover:text-ink"
      >
        <ArrowLeft className="size-4" aria-hidden="true" />
        Todos os canais
      </Link>
      <header className="mt-4 max-w-3xl">
        <h1 className="text-2xl leading-tight sm:text-[28px]">{short.title}</h1>
        <p className="mt-2 text-[15px]">
          {channel.name} · {SECTOR_LABELS[channel.sector]} · {KIND_LABELS[channel.kind]}
        </p>
      </header>

      <div key={shortPath(channel, short)} className="mt-6 grid gap-5 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <p className="text-ink">
              <BigNumber value={short.predicted} />
              <span className="mt-3 block text-[17px] text-body">curtidas previstas</span>
            </p>
            <OutcomeBadge outcome={result} />
          </div>
          <p className="mt-4 max-w-xl text-[17px] leading-relaxed">
            O provável era ficar entre {formatLikes(short.low)} e {formatLikes(short.high)}. Fez{' '}
            <strong className="font-semibold text-ink">{formatLikes(short.real)}</strong>.{' '}
            {OUTCOME_TEXT[result]}
          </p>
          <div className="mt-5">
            <FuturesFigure {...short} reference={{ kind: 'real', value: short.real }} />
          </div>
        </Card>

        <div className="grid content-start gap-5">
          <Card>
            <CardTitle>O que o modelo analisou</CardTitle>
            <BlockList used={short.blocks} />
          </Card>
          <Calibration />
        </div>
      </div>

      <ChannelShorts channel={channel} current={short} />
    </Page>
  )
}

function BlockList({ used }: { used: string[] }) {
  return (
    <ul className="mt-3 grid gap-2.5 text-sm">
      {BLOCKS.map(({ id, label }) => {
        const present = used.includes(id)
        const Icon = present ? Check : Minus
        return (
          <li key={id} className={cn('flex gap-2.5', !present && 'text-muted')}>
            <Icon
              className={cn('mt-0.5 size-4 shrink-0', present && 'text-brand')}
              aria-hidden="true"
            />
            <span>
              {label}
              {!present && ' (sem vídeo)'}
            </span>
          </li>
        )
      })}
    </ul>
  )
}

/** O intervalo promete 80% e aqui acerta bem menos: a tela diz isso. */
function Calibration() {
  const inside = countInside(allShorts)
  const share = (100 * inside) / allShorts.length
  return (
    <Card>
      <CardTitle>Leia o intervalo com cuidado</CardTitle>
      <div
        className="relative mt-4 mb-12"
        role="img"
        aria-label={`Acerto nestes canais: ${formatShare(inside, allShorts.length)}. Esperado: 80%.`}
      >
        <div className="h-2 overflow-hidden rounded-full bg-brand-soft">
          <div className="h-full rounded-full bg-brand" style={{ width: `${share}%` }} />
        </div>
        <div className="absolute -top-1 left-[80%] h-4 w-0.5 bg-ink" />
        <span
          className="absolute top-4 -translate-x-full text-[13px] font-medium text-ink"
          style={{ left: `${share}%` }}
        >
          {formatShare(inside, allShorts.length)} aqui
        </span>
        <span className="absolute top-4 left-[80%] -translate-x-1/2 whitespace-nowrap text-[13px]">
          80% esperado
        </span>
      </div>
      <p className="text-sm leading-relaxed">
        Só {inside} dos {allShorts.length} Shorts destes canais caíram no intervalo. Vários têm
        histórico desatualizado, o caso em que o modelo mais erra. No teste do projeto, o acerto foi
        de 79,7%.
      </p>
    </Card>
  )
}

type ChannelShortsProps = { channel: RecordedChannel; current: RecordedShort }

function ChannelShorts({ channel, current }: ChannelShortsProps) {
  const scale = likesScale(
    channel.shorts.flatMap((s) => [s.low, s.high, s.real]),
    0.04,
  )
  return (
    <Card className="mt-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <CardTitle>Os Shorts previstos de {channel.name}</CardTitle>
          <p className="mt-1 max-w-2xl text-sm">
            O modelo pôs {channel.pairs_right} de {channel.pairs_total}{' '}
            {channel.pairs_total === 1 ? 'par' : 'pares'} de Shorts na ordem certa. A lista vai do
            maior para o menor desempenho previsto em relação ao histórico do canal.
          </p>
        </div>
        <Legend kinds={['predicted', 'real']} />
      </div>
      <ul className="mt-4 -mx-2">
        {channel.shorts.map((short) => (
          <li key={short.id} className="border-line border-t first:border-t-0">
            <Tooltip
              content={`Previsto ${formatLikes(short.predicted)}, de ${formatLikes(short.low)} a ${formatLikes(short.high)}. Real ${formatLikes(short.real)}.`}
            >
              <Link
                to={shortPath(channel, short)}
                aria-current={short.id === current.id ? 'page' : undefined}
                className="grid items-center gap-x-5 gap-y-1 rounded-lg px-2 py-2.5 transition-colors hover:bg-page aria-[current=page]:bg-brand-soft md:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)_9.5rem]"
              >
                <span className="truncate text-sm text-ink">{short.title}</span>
                <IntervalStrip scale={scale} {...short} />
                <span className="text-[13px] tabular-nums md:text-right">
                  {formatLikes(short.predicted)} previsto
                  <br />
                  {formatLikes(short.real)} real
                </span>
              </Link>
            </Tooltip>
          </li>
        ))}
      </ul>
    </Card>
  )
}
