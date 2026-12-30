import { Settings2 } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'

export type RunOptions = { useVlm: boolean; withLlm: boolean }

export const DEFAULT_OPTIONS: RunOptions = { useVlm: false, withLlm: true }

type Props = { value: RunOptions; onChange: (value: RunOptions) => void }

export function RunOptionsPopover({ value, onChange }: Props) {
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button variant="field" size="sm">
          <Settings2 />
          Opções
        </Button>
      </PopoverTrigger>
      <PopoverContent className="grid w-80 gap-4">
        <Option
          checked={value.withLlm}
          onChange={(withLlm) => onChange({ ...value, withLlm })}
          title="Explicar com o LLM local"
          text="Usa o gemma4:12b no Ollama. Sem ele, a previsão sai sem o texto de explicação."
        />
        <Option
          checked={value.useVlm}
          onChange={(useVlm) => onChange({ ...value, useVlm })}
          title="Avaliar o vídeo por IA"
          text="Precisa de um vídeo anexado e leva de 1 a 10 minutos. Envia cenas e a fala à API gratuita do Google, que pode usar os dados para treino: só para vídeos públicos."
        />
      </PopoverContent>
    </Popover>
  )
}

type OptionProps = {
  checked: boolean
  onChange: (checked: boolean) => void
  title: string
  text: string
}

export function Option({ checked, onChange, title, text }: OptionProps) {
  return (
    <label className="flex gap-3 text-sm">
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="mt-0.5 size-4 shrink-0 accent-brand"
      />
      <span>
        <span className="font-medium text-ink">{title}</span>
        <span className="mt-0.5 block text-[13px] leading-snug">{text}</span>
      </span>
    </label>
  )
}
