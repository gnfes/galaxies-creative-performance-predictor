import { cn } from '@/lib/utils'

/** De cada 100 pares, quantos na ordem certa. A linha marca o chute. */
export function HundredPairs({ right }: { right: number }) {
  return (
    <div
      role="img"
      aria-label={`${right} de cada 100 pares na ordem certa. No chute seriam 50.`}
      className="relative pt-9 [--fall:-16px]"
    >
      <div className="grid grid-flow-col grid-rows-5 gap-[clamp(2px,0.5vw,7px)]">
        {Array.from({ length: 100 }, (_, i) => (
          <span
            // biome-ignore lint/suspicious/noArrayIndexKey: a posição é a identidade
            key={i}
            className={cn(
              'aspect-square rounded-full motion-safe:animate-[land_0.9s_cubic-bezier(0.2,0.7,0.2,1)_backwards]',
              i < right ? 'bg-predicted' : 'bg-interval/70',
            )}
            style={{ animationDelay: `${i * 9}ms` }}
          />
        ))}
      </div>
      <div className="absolute inset-y-0 left-1/2 border-ink border-l-[1.5px] border-dashed" />
      <span className="absolute top-0 left-1/2 pl-2.5 text-sm text-ink">Chute: 50</span>
    </div>
  )
}
