import { expect, test } from 'vitest'
import { describeDriver } from './drivers'

test('mostra só valores que fazem sentido para quem lê', () => {
  const value = (feature: string, raw: string) =>
    describeDriver({ feature, label: 'x', value: raw }).value
  expect(value('log_history_median_likes', '6.09')).toBe('')
  expect(value('local_weekday', '2')).toBe('quarta')
  expect(value('local_hour', '18')).toBe('18h')
  expect(value('cuts_per_10s', '3.25')).toBe('3,3')
  expect(value('text_frames_share', '0.42')).toBe('42%')
  expect(value('vlm_forca_hook_0a10', '7')).toBe('7')
  expect(value('vlm_tom_narracao', 'calmo')).toBe('calmo')
  expect(value('first_cut_s', '')).toBe('')
})
