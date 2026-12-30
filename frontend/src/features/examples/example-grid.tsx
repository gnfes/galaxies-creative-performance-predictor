import { Link } from 'react-router'
import { IntervalStrip } from '@/components/charts/interval-strip'
import { Legend } from '@/components/charts/marks'
import { likesScale, likesTicks } from '@/components/charts/scale'
import { Segmented } from '@/components/ui/segmented'
import type { Sector } from '@/lib/api'
import { formatTick } from '@/lib/format'
import { SECTOR_LABELS } from '@/lib/labels'
import { useUrlState } from '@/lib/use-url-state'
import { allShorts, channels, countInside, type RecordedChannel, shortPath } from './data'

// Uma escala só para todos os cartões: dá para comparar um canal com outro.
const scale = likesScale(
  allShorts.flatMap((s) => [s.low, s.high, s.real]),
  0.03,
)
const ticks = likesTicks(scale, 18)
const FILTERS = [
  { value: 'todos', label: 'Todos' },
  { value: 'moda', label: SECTOR_LABELS.moda },
  { value: 'beleza', label: SECTOR_LABELS.beleza },
  { value: 'automotivo', label: SECTOR_LABELS.automotivo },
] satisfies { value: Sector | 'todos'; label: string }[]

export function ExampleGrid() {
  const [sector, setSector] = useUrlState('setor', 'todos')
  const shown = channels.filter((c) => sector === 'todos' || c.sector === sector)

  return (
    <section id="canais" aria-labelledby="examples" className="scroll-mt-24">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="max-w-2xl">
          <h2 id="examples" className="text-xl">
            Previsto × real em {channels.length} canais
          </h2>
          <p className="mt-1 text-[15px]">
            {allShorts.length} Shorts de canais que ficaram fora do treino, previstos como se ainda
            não tivessem sido publicados. Todos os cartões usam a mesma escala.
          </p>
        </div>
        <Segmented label="Setor" options={FILTERS} value={sector} onChange={setSector} />
      </div>
      <div className="mt-4">
        <Legend kinds={['predicted', 'real']} />
      </div>
      <ul className="mt-4 grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
        {shown.map((channel) => (
          <ChannelCard key={channel.id} channel={channel} />
        ))}
      </ul>
    </section>
  )
}

function ChannelCard({ channel }: { channel: RecordedChannel }) {
  const [first] = channel.shorts
  if (!first) return null
  return (
    <li>
      <Link
        to={shortPath(channel, first)}
        className="flex h-full flex-col rounded-2xl border border-line bg-surface p-5 shadow-card transition-[border-color,translate] hover:-translate-y-0.5 hover:border-brand/40"
      >
        <div className="flex items-baseline justify-between gap-3">
          <h3 className="truncate text-base">{channel.name}</h3>
          <span className="text-[13px] text-muted">{SECTOR_LABELS[channel.sector]}</span>
        </div>
        <div className="relative my-3 flex-1 pb-6">
          {ticks.map((tick) => (
            <div
              key={tick}
              aria-hidden="true"
              className="absolute inset-y-0 flex -translate-x-1/2 flex-col items-center gap-1"
              style={{ left: `${scale(tick)}%` }}
            >
              <div className="w-px flex-1 bg-line" />
              <span className="whitespace-nowrap text-xs text-muted">{formatTick(tick)}</span>
            </div>
          ))}
          {channel.shorts.map((short) => (
            <IntervalStrip key={short.id} scale={scale} {...short} />
          ))}
        </div>
        <p className="text-[13px] text-body">
          {countInside(channel.shorts)} de {channel.shorts.length} dentro do intervalo
        </p>
      </Link>
    </li>
  )
}
