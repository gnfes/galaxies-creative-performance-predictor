import { useLayoutEffect, useRef, useState } from 'react'

/** Largura do elemento em pixels, para os gráficos que empilham pontos. */
export function useWidth<T extends HTMLElement>(initial = 640) {
  const ref = useRef<T>(null)
  const [width, setWidth] = useState(initial)
  useLayoutEffect(() => {
    const element = ref.current
    if (!element) return
    // Mede antes da primeira pintura: o gráfico já nasce no lugar.
    const measure = () => element.clientWidth && setWidth(element.clientWidth)
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return [ref, width] as const
}
