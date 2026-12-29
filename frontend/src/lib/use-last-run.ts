import { type MutationState, useMutation, useMutationState } from '@tanstack/react-query'

/** A última chamada de uma previsão, mesmo depois de sair da página e voltar:
 * ela pode levar minutos. `fresh` diz se foi pedida nesta visita. */
export function useLastRun<Data, Variables>(
  name: string,
  mutationFn: (variables: Variables) => Promise<Data>,
) {
  const { mutate, isIdle } = useMutation({ mutationKey: [name], mutationFn })
  const last = useMutationState({
    filters: { mutationKey: [name] },
    select: (mutation) => mutation.state as MutationState<Data, Error, Variables>,
  }).at(-1)
  return { run: mutate, last, fresh: !isIdle }
}
