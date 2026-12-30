import { useSearchParams } from 'react-router'

/** Estado que mora no endereço: voltar para a tela traz a escolha de volta. */
export function useUrlState(key: string, initial: string) {
  const [params, setParams] = useSearchParams()
  const setValue = (value: string) =>
    setParams(
      (current) => {
        const next = new URLSearchParams(current)
        if (value === initial) next.delete(key)
        else next.set(key, value)
        return next
      },
      { replace: true, preventScrollReset: true },
    )
  return [params.get(key) ?? initial, setValue] as const
}
