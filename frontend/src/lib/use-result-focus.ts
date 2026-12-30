import { useEffect, useRef } from 'react'

/** O resultado aparece abaixo do formulário: leva a pessoa e o leitor de tela
 * até o título dele. Ao voltar para a página, a rolagem fica como estava. */
export function useResultFocus(fresh: boolean) {
  const heading = useRef<HTMLHeadingElement>(null)
  useEffect(() => {
    if (!fresh) return
    heading.current?.focus({ preventScroll: true })
    heading.current?.scrollIntoView({ block: 'start' })
  }, [fresh])
  return heading
}
