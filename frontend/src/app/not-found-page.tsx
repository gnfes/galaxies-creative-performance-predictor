import { Link } from 'react-router'
import { Page } from '@/components/page'
import { PageHeader } from '@/components/page-header'

export function NotFoundPage() {
  return (
    <Page className="min-h-[60dvh]">
      <PageHeader title="Página não encontrada">
        Este endereço não existe aqui.{' '}
        <Link to="/" className="font-medium text-brand-strong underline underline-offset-4">
          Voltar para a previsão
        </Link>
      </PageHeader>
    </Page>
  )
}
