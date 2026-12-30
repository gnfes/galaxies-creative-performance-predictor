import type { ReactNode } from 'react'

export function PageHeader({ title, children }: { title: string; children: ReactNode }) {
  return (
    <header className="max-w-2xl">
      <title>{`${title} · Creative Predictor`}</title>
      <h1 className="text-3xl leading-tight sm:text-4xl">{title}</h1>
      <p className="mt-2 text-[17px] leading-relaxed">{children}</p>
    </header>
  )
}
