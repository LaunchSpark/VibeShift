/** The 7 emotion labels, in the evaluation schema's order (evaluation/common/labels.py). */
export const LABELS = [
  'joy', 'sadness', 'anger', 'fear', 'disgust', 'surprise', 'neutral',
] as const

export type Label = (typeof LABELS)[number]

export const EMOTION_COLORS: Record<Label, string> = {
  joy: '#FACC15',
  sadness: '#3B82F6',
  anger: '#EF4444',
  fear: '#A855F7',
  disgust: '#8A8F2A',
  surprise: '#EC4899',
  neutral: '#a1a1aa',
}

export function labelName(l: Label): string {
  return l.charAt(0).toUpperCase() + l.slice(1)
}
