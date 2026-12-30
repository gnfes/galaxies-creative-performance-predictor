import { cva, type VariantProps } from 'class-variance-authority'
import { Slot } from 'radix-ui'
import type { ComponentProps } from 'react'
import { cn } from '@/lib/utils'

const buttonVariants = cva(
  'inline-flex shrink-0 items-center justify-center gap-2 whitespace-nowrap rounded-[9px] font-medium transition-colors disabled:pointer-events-none disabled:opacity-45 [&_svg]:size-4 [&_svg]:shrink-0',
  {
    variants: {
      variant: {
        primary: 'bg-brand text-white shadow-button hover:bg-brand-strong',
        outline: 'border border-line-strong bg-surface text-ink hover:bg-page',
        field:
          'border border-line bg-page font-normal text-body hover:border-line-strong data-[state=open]:border-brand',
      },
      size: { md: 'h-10 px-4 text-[15px]', sm: 'h-9 px-3 text-sm' },
    },
    defaultVariants: { variant: 'primary', size: 'md' },
  },
)

type Props = ComponentProps<'button'> & VariantProps<typeof buttonVariants> & { asChild?: boolean }

export function Button({ className, variant, size, asChild, ...props }: Props) {
  const Comp = asChild ? Slot.Root : 'button'
  return (
    <Comp type="button" className={cn(buttonVariants({ variant, size }), className)} {...props} />
  )
}
