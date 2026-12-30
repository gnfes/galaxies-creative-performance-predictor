import { type FormEvent, useState } from 'react'
import { Button } from '@/components/ui/button'
import type { Channel, PredictionRequest } from '@/lib/api'
import {
  type ChannelChoice,
  ChannelPicker,
  isComplete,
  OtherChannelFields,
  toChannel,
} from './channel-picker'
import { CaptionField, CreativeChips, newDraft, toCreative } from './creative-fields'
import { HistoryNote } from './history-note'
import { DEFAULT_OPTIONS, RunOptionsPopover } from './run-options'

type Props = {
  channels: Channel[]
  historyEnd: string | null
  pending: boolean
  onSubmit: (request: PredictionRequest, video: File | null) => void
}

export function Composer({ channels, historyEnd, pending, onSubmit }: Props) {
  const [draft, setDraft] = useState(newDraft)
  const [choice, setChoice] = useState<ChannelChoice | null>(null)
  const [options, setOptions] = useState(DEFAULT_OPTIONS)

  const missing = !isComplete(choice)
    ? 'Escolha o canal para prever.'
    : !draft.caption.trim()
      ? 'Escreva a legenda para prever.'
      : null

  function submit(event: FormEvent) {
    event.preventDefault()
    if (missing || !choice || pending) return
    onSubmit(
      {
        ...toCreative(draft),
        ...toChannel(choice),
        use_vlm: options.useVlm && draft.video !== null,
        with_llm: options.withLlm,
      },
      draft.video,
    )
  }

  return (
    <form
      onSubmit={submit}
      className="grid gap-3 rounded-2xl border border-line bg-surface p-4 text-left shadow-card"
    >
      <CaptionField value={draft} onChange={setDraft} label="Legenda do Short" />
      {choice?.type === 'other' && <OtherChannelFields value={choice} onChange={setChoice} />}
      <div className="flex flex-wrap items-center gap-2">
        <ChannelPicker channels={channels} value={choice} onChange={setChoice} />
        <CreativeChips value={draft} onChange={setDraft} />
        <RunOptionsPopover value={options} onChange={setOptions} />
      </div>
      {choice?.type !== 'other' && <HistoryNote end={historyEnd} dates={[draft.date]} />}
      <div className="flex items-center justify-between gap-4">
        <p className="px-1 text-[13px] text-muted">{missing}</p>
        <Button type="submit" disabled={missing !== null || pending}>
          {pending ? 'Prevendo...' : 'Prever'}
        </Button>
      </div>
    </form>
  )
}
