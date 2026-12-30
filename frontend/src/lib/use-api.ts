import { useQuery } from '@tanstack/react-query'
import { getChannels, getStatus } from './api'

/** Com a API no ar, a tela prevê; sem ela, mostra só o que já está gravado. */
export function useApi() {
  const status = useQuery({ queryKey: ['status'], queryFn: getStatus })
  const channels = useQuery({
    queryKey: ['channels'],
    queryFn: getChannels,
    enabled: status.isSuccess,
  })
  const mode = status.isPending ? 'loading' : status.isSuccess ? 'live' : 'demo'
  const historyEnd = status.data?.history_end ?? null
  return { mode, channels: channels.data ?? [], historyEnd } as const
}
