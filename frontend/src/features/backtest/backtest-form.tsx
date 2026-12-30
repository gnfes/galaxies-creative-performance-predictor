import { type FormEvent, useState } from 'react'
import { Button } from '@/components/ui/button'
import { Option } from '@/features/predict/run-options'
import type { BacktestRequest } from '@/lib/api'

type Options = Omit<BacktestRequest, 'channel_id'>
type Props = { pending: boolean; onSubmit: (options: Options) => void }

export function BacktestForm({ pending, onSubmit }: Props) {
  const [options, setOptions] = useState({ count: 5, use_video: true, use_vlm: false })

  function submit(event: FormEvent) {
    event.preventDefault()
    if (!pending) onSubmit({ ...options, use_vlm: options.use_video && options.use_vlm })
  }

  return (
    <form onSubmit={submit} className="grid gap-5">
      <label className="grid gap-2 text-[13px]">
        <span className="flex justify-between">
          Shorts mais recentes
          <strong className="font-medium text-ink tabular-nums">{options.count}</strong>
        </span>
        <input
          type="range"
          min={2}
          max={8}
          value={options.count}
          onChange={(e) => setOptions({ ...options, count: Number(e.target.value) })}
          className="accent-brand"
        />
      </label>
      <Option
        checked={options.use_video}
        onChange={(use_video) => setOptions({ ...options, use_video })}
        title="Usar o vídeo"
        text="Só para os Shorts que já foram baixados. Leva cerca de 30 s por vídeo ainda não processado."
      />
      {options.use_video && (
        <Option
          checked={options.use_vlm}
          onChange={(use_vlm) => setOptions({ ...options, use_vlm })}
          title="Avaliar o vídeo por IA"
          text="As previsões gravadas usaram essa avaliação; sem ela, os números mudam um pouco. Envia cenas e a fala à API gratuita do Google quando o vídeo ainda não foi avaliado."
        />
      )}
      <Button type="submit" disabled={pending}>
        {pending ? 'Prevendo...' : 'Prever de novo'}
      </Button>
    </form>
  )
}
