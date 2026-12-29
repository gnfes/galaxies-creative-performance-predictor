import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { cn } from '@/lib/utils'

/** Texto do LLM, que às vezes vem com listas e tabelas em Markdown. */
export function Prose({ children, className }: { children: string; className?: string }) {
  return (
    <div
      className={cn(
        'grid gap-3 overflow-x-auto text-[15px] leading-relaxed [&_li]:ml-5 [&_ol]:list-decimal [&_strong]:text-ink [&_td]:border-line [&_td]:border-t [&_td]:py-1.5 [&_td]:pr-4 [&_th]:pr-4 [&_th]:text-left [&_ul]:list-disc',
        className,
      )}
    >
      <Markdown remarkPlugins={[remarkGfm]}>{children}</Markdown>
    </div>
  )
}
