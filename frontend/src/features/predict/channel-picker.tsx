import { Command } from 'cmdk'
import { Check, ChevronDown, Tv } from 'lucide-react'
import { useState } from 'react'
import { Button } from '@/components/ui/button'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import type { Channel, Kind, PredictionRequest, Sector } from '@/lib/api'
import { KIND_LABELS, SECTOR_LABELS } from '@/lib/labels'

export type ChannelChoice =
  | { type: 'base'; channel: Channel }
  | { type: 'other'; channelId: string; sector: Sector; kind: Kind }

/** Já dá para prever com este canal? */
export const isComplete = (choice: ChannelChoice | null) =>
  choice !== null && (choice.type === 'base' || choice.channelId !== '')

export function toChannel(choice: ChannelChoice): Pick<PredictionRequest, 'channel' | 'sector'> {
  if (choice.type === 'other') {
    const { channelId, kind, sector } = choice
    return { sector, channel: { channel_id: channelId, kind, region: 'br', country: 'BR' } }
  }
  const { channel_id, region, kind, country, sector } = choice.channel
  return { sector, channel: { channel_id, region, kind, country } }
}

const plain = (text: string) => text.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase()

/** Busca pelo nome ou setor, sem ligar para acentos. O `value` do item é o id,
 * que não entra na busca: as letras dele casariam com quase tudo. */
export function matchChannel(_id: string, search: string, keywords: string[] = []) {
  const wanted = plain(search.trim())
  const [name = '', sector = ''] = keywords.map(plain)
  if (name.startsWith(wanted)) return 1
  if (name.includes(` ${wanted}`)) return 0.8
  if (name.includes(wanted)) return 0.6
  return sector.startsWith(wanted) ? 0.4 : 0
}

type Props = {
  channels: Channel[]
  value: ChannelChoice | null
  onChange: (value: ChannelChoice) => void
}

const ITEM =
  'flex cursor-pointer items-center justify-between gap-3 rounded-lg px-3 py-2 text-sm text-ink data-[selected=true]:bg-page'

export function ChannelPicker({ channels, value, onChange }: Props) {
  const [open, setOpen] = useState(false)
  const label =
    value?.type === 'base' ? value.channel.name : value ? 'Outro canal' : 'Escolher canal'

  function choose(choice: ChannelChoice) {
    onChange(choice)
    setOpen(false)
  }

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button variant="field" size="sm" aria-label={`Canal: ${label}`}>
          <Tv />
          <span className="max-w-44 truncate">{label}</span>
          <ChevronDown className="text-muted" />
        </Button>
      </PopoverTrigger>
      <PopoverContent className="w-80 p-1.5">
        <Command label="Canais" filter={matchChannel}>
          <Command.Input
            placeholder="Buscar canal"
            className="mb-1 w-full rounded-lg bg-page px-3 py-2 text-sm text-ink outline-none placeholder:text-muted"
          />
          <Command.List className="max-h-72 overflow-y-auto">
            <Command.Empty className="px-3 py-2 text-sm">Nenhum canal com esse nome.</Command.Empty>
            {channels.map((channel) => (
              <Command.Item
                key={channel.channel_id}
                value={channel.channel_id}
                keywords={[channel.name, SECTOR_LABELS[channel.sector]]}
                onSelect={() => choose({ type: 'base', channel })}
                className={ITEM}
              >
                <span className="truncate">{channel.name}</span>
                <span className="flex items-center gap-1.5 whitespace-nowrap text-[13px] text-muted">
                  {SECTOR_LABELS[channel.sector]}
                  {channel.holdout && ', fora do treino'}
                  {value?.type === 'base' && value.channel.channel_id === channel.channel_id && (
                    <Check className="size-4 text-brand" aria-label="escolhido" />
                  )}
                </span>
              </Command.Item>
            ))}
          </Command.List>
        </Command>
        <button
          type="button"
          onClick={() => choose({ type: 'other', channelId: '', sector: 'moda', kind: 'marca' })}
          className="mt-1 w-full border-line border-t px-3 pt-2.5 pb-2 text-left text-sm text-brand-strong hover:underline"
        >
          Outro canal, pelo id do YouTube
        </button>
      </PopoverContent>
    </Popover>
  )
}

type OtherChannel = Extract<ChannelChoice, { type: 'other' }>

const FIELD = 'h-9 rounded-[9px] border border-line bg-page px-3 text-sm text-ink'

export function OtherChannelFields({
  value,
  onChange,
}: {
  value: OtherChannel
  onChange: (value: OtherChannel) => void
}) {
  return (
    <div className="flex flex-wrap items-end gap-3 border-line border-t pt-3">
      <label className="grid min-w-56 flex-1 gap-1 text-[13px]">
        Id do canal
        <input
          className={FIELD}
          placeholder="UC..."
          value={value.channelId}
          onChange={(e) => onChange({ ...value, channelId: e.target.value.trim() })}
        />
      </label>
      <label className="grid gap-1 text-[13px]">
        Setor
        <select
          className={FIELD}
          value={value.sector}
          onChange={(e) => onChange({ ...value, sector: e.target.value as Sector })}
        >
          {Object.entries(SECTOR_LABELS).map(([id, name]) => (
            <option key={id} value={id}>
              {name}
            </option>
          ))}
        </select>
      </label>
      <label className="grid gap-1 text-[13px]">
        Tipo
        <select
          className={FIELD}
          value={value.kind}
          onChange={(e) => onChange({ ...value, kind: e.target.value as Kind })}
        >
          {Object.entries(KIND_LABELS).map(([id, name]) => (
            <option key={id} value={id}>
              {name}
            </option>
          ))}
        </select>
      </label>
      <p className="w-full text-[13px] text-muted">
        O histórico desse canal vem da API do YouTube e precisa da sua chave no <code>.env</code>.
      </p>
    </div>
  )
}
