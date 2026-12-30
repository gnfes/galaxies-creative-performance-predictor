import { describeDriver } from '@/lib/drivers'
import { formatEffect } from '@/lib/format'
import { cn } from '@/lib/utils'

type Driver = { feature: string; label: string; value: string; effect: number }

/** Fatores da previsão: barras para os dois lados de um zero comum. */
export function DriverBars({ drivers }: { drivers: Driver[] }) {
  const max = Math.max(...drivers.map((d) => Math.abs(d.effect)))
  return (
    <ul className="divide-y divide-line">
      {drivers.map((driver) => {
        const up = driver.effect > 0
        const { label, value } = describeDriver(driver)
        return (
          <li
            key={driver.feature}
            className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)] items-center gap-4 py-2.5"
          >
            <div className="text-sm leading-snug text-body first-letter:uppercase">
              {label}
              {value && <span className="text-muted"> ({value})</span>}
            </div>
            <div className="relative h-6">
              <div className="absolute inset-y-0 left-1/2 w-px bg-line-strong" />
              <div
                className={cn(
                  'absolute top-1 flex h-4 items-center',
                  up ? 'left-1/2' : 'right-1/2 flex-row-reverse',
                )}
                style={{ width: '50%' }}
              >
                <div
                  className={cn('h-full', up ? 'rounded-r bg-increase' : 'rounded-l bg-decrease')}
                  style={{ width: `${(Math.abs(driver.effect) / max) * 62}%` }}
                />
                <span className="px-1.5 text-[13px] font-medium text-ink tabular-nums">
                  {formatEffect(driver.effect)}
                </span>
              </div>
            </div>
          </li>
        )
      })}
    </ul>
  )
}
