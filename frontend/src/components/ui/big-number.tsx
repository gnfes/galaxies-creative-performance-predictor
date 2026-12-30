import NumberFlow from '@number-flow/react'
import { useEffect, useState } from 'react'

/** 137 parte de 100: com a mesma quantidade de algarismos, a largura não muda e
 * nada desliza para fora do cartão. */
const start = (value: number) => 10 ** Math.max(String(Math.round(value)).length - 1, 0)

/** O número principal da tela: chega rolando até o valor. */
export function BigNumber({ value }: { value: number }) {
  const [shown, setShown] = useState(() => start(value))
  useEffect(() => setShown(value), [value])
  return (
    <NumberFlow
      value={shown}
      locales="pt-BR"
      format={{ maximumFractionDigits: 0 }}
      className="-my-[0.06em] w-fit text-[clamp(4.5rem,11vw,8.5rem)] font-semibold leading-[0.9] tracking-[-0.055em] text-ink [--number-flow-mask-height:0.12em]"
    />
  )
}
