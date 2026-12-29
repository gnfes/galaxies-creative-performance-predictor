import { Plus, X } from 'lucide-react'
import { type FormEvent, useRef, useState } from 'react'
import { Button } from '@/components/ui/button'
import {
  type ChannelChoice,
  ChannelPicker,
  isComplete,
  OtherChannelFields,
  toChannel,
} from '@/features/predict/channel-picker'
import {
  CaptionField,
  CreativeChips,
  type CreativeDraft,
  newDraft,
  toCreative,
} from '@/features/predict/creative-fields'
import { HistoryNote } from '@/features/predict/history-note'
import { DEFAULT_OPTIONS, RunOptionsPopover } from '@/features/predict/run-options'
import type { Channel, RankingRequest } from '@/lib/api'

const MAX = 4

type Props = {
  channels: Channel[]
  historyEnd: string | null
  pending: boolean
  onSubmit: (request: RankingRequest, videos: File[]) => void
}

export function CompareForm({ channels, historyEnd, pending, onSubmit }: Props) {
  const nextId = useRef(2)
  const [creatives, setCreatives] = useState(() => [0, 1].map((id) => ({ id, draft: newDraft() })))
  const [choice, setChoice] = useState<ChannelChoice | null>(null)
  const [options, setOptions] = useState(DEFAULT_OPTIONS)

  const missing = !isComplete(choice)
    ? 'Escolha o canal para comparar.'
    : creatives.some(({ draft }) => !draft.caption.trim())
      ? 'Escreva a legenda de todos os criativos.'
      : null

  function change(id: number, draft: CreativeDraft) {
    setCreatives((all) => all.map((c) => (c.id === id ? { id, draft } : c)))
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    if (missing || !choice || pending) return
    const videos: File[] = []
    const requested = creatives.map(({ draft }) => ({
      ...toCreative(draft),
      video: draft.video ? videos.push(draft.video) - 1 : null,
    }))
    onSubmit(
      {
        creatives: requested,
        ...toChannel(choice),
        use_vlm: options.useVlm && videos.length > 0,
        with_llm: options.withLlm,
      },
      videos,
    )
  }

  return (
    <form onSubmit={submit} className="grid gap-4 text-left">
      <div className="grid gap-4 xl:grid-cols-2">
        {creatives.map(({ id, draft }, index) => (
          <fieldset
            key={id}
            className="grid min-w-0 content-between gap-3 rounded-2xl border border-line bg-surface p-4 shadow-card"
          >
            <legend className="sr-only">Criativo {index + 1}</legend>
            <div className="flex items-center justify-between px-1">
              <span className="text-sm font-medium text-ink" aria-hidden="true">
                Criativo {index + 1}
              </span>
              {creatives.length > 2 && (
                <button
                  type="button"
                  aria-label={`Remover criativo ${index + 1}`}
                  onClick={() => setCreatives((all) => all.filter((c) => c.id !== id))}
                  className="rounded p-1 text-muted hover:text-ink"
                >
                  <X className="size-4" />
                </button>
              )}
            </div>
            <CaptionField
              value={draft}
              onChange={(value) => change(id, value)}
              label={`Legenda do criativo ${index + 1}`}
            />
            <div className="flex flex-wrap gap-2">
              <CreativeChips value={draft} onChange={(value) => change(id, value)} />
            </div>
          </fieldset>
        ))}
      </div>
      <div className="grid gap-3 rounded-2xl border border-line bg-surface p-4 shadow-card">
        {choice?.type === 'other' && <OtherChannelFields value={choice} onChange={setChoice} />}
        {choice?.type !== 'other' && (
          <HistoryNote end={historyEnd} dates={creatives.map((c) => c.draft.date)} />
        )}
        <div className="flex flex-wrap items-center gap-2">
          <ChannelPicker channels={channels} value={choice} onChange={setChoice} />
          <RunOptionsPopover value={options} onChange={setOptions} />
          {creatives.length < MAX && (
            <Button
              variant="outline"
              size="sm"
              onClick={() =>
                setCreatives((all) => [...all, { id: nextId.current++, draft: newDraft() }])
              }
            >
              <Plus />
              Outro criativo
            </Button>
          )}
          <p className="px-1 text-[13px] text-muted">{missing}</p>
          <Button type="submit" disabled={missing !== null || pending} className="ml-auto">
            {pending ? 'Comparando...' : 'Comparar'}
          </Button>
        </div>
      </div>
    </form>
  )
}
