export const SECTOR_LABELS = { moda: 'Moda', beleza: 'Beleza', automotivo: 'Automotivo' } as const

export const KIND_LABELS = { marca: 'Marca', criador: 'Criador' } as const

export const BAND_LABELS = {
  abaixo: 'Abaixo do normal do canal',
  na_media: 'Na média do canal',
  acima: 'Acima da média do canal',
  viral: 'Muito acima da média do canal',
} as const

export const BLOCKS = [
  { id: 'metadados', label: 'Legenda, horário e histórico do canal' },
  { id: 'sinais', label: 'Imagem, cortes e áudio do vídeo' },
  { id: 'embeddings', label: 'Tema do título, cenas e fala' },
  { id: 'extrator', label: 'Avaliação do vídeo por IA' },
] as const
