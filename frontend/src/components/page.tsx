import type { ReactNode } from 'react'
import { cn } from '@/lib/utils'

export function Page({ className, children }: { className?: string; children: ReactNode }) {
  return (
    <div className={cn('mx-auto w-full max-w-[1320px] px-4 py-10 sm:px-8', className)}>
      {children}
    </div>
  )
}
