import { ArrowDown, ArrowUp, Check } from 'lucide-react'
import { cn } from '@/lib/utils'
import type { Outcome } from './data'

const OUTCOMES = {
  inside: { label: 'Dentro do intervalo', icon: Check, className: 'bg-good-soft text-good' },
  above: { label: 'Acima do intervalo', icon: ArrowUp, className: 'bg-warn-soft text-warn' },
  below: { label: 'Abaixo do intervalo', icon: ArrowDown, className: 'bg-warn-soft text-warn' },
}

export function OutcomeBadge({ outcome }: { outcome: Outcome }) {
  const { label, icon: Icon, className } = OUTCOMES[outcome]
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 whitespace-nowrap rounded-full px-2.5 py-1 text-[13px] font-medium',
        className,
      )}
    >
      <Icon className="size-3.5" aria-hidden="true" />
      {label}
    </span>
  )
}
