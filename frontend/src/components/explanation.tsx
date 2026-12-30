import { Card, CardTitle } from '@/components/ui/card'
import { Prose } from '@/components/ui/prose'

type Props = { text?: string; byLlm?: boolean; requested: boolean }

/** O texto do LLM. O texto padrão, que sai sem ele, só repete os números da
 * tela: no lugar dele vai o aviso de que o LLM faltou, se foi pedido. */
export function Explanation({ text, byLlm, requested }: Props) {
  if (!byLlm && !requested) return null
  return (
    <Card>
      <CardTitle>Explicação</CardTitle>
      {byLlm && text ? (
        <Prose className="mt-2 max-w-3xl">{text}</Prose>
      ) : (
        <p className="mt-2 text-sm leading-relaxed">
          O LLM local não respondeu, então não há texto de explicação. Os números não dependem dele.
          Para ter o texto, abra o Ollama com o gemma4:12b instalado.
        </p>
      )}
    </Card>
  )
}
