import { useId } from 'react'
import { cn } from '@/lib/utils'

type Props<T extends string> = {
  label: string
  options: { value: T; label: string }[]
  value: T
  onChange: (value: T) => void
}

export function Segmented<T extends string>({ label, options, value, onChange }: Props<T>) {
  const name = useId()
  return (
    <fieldset className="flex w-fit max-w-full flex-wrap rounded-xl bg-sunken p-1">
      <legend className="sr-only">{label}</legend>
      {options.map((option) => (
        <label
          key={option.value}
          className={cn(
            'rounded-[9px] px-3 py-1.5 text-sm transition-colors has-focus-visible:outline-2 has-focus-visible:outline-brand',
            option.value === value ? 'bg-surface text-ink shadow-card' : 'text-body hover:text-ink',
          )}
        >
          <input
            type="radio"
            name={name}
            className="sr-only"
            checked={option.value === value}
            onChange={() => onChange(option.value)}
          />
          {option.label}
        </label>
      ))}
    </fieldset>
  )
}
