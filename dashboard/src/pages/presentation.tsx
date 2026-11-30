import { useEffect, useRef, type ReactNode } from 'react'
import Reveal from 'reveal.js'
import 'reveal.js/reveal.css'
import { Activity, Filter, MessageSquareText } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { EMOTION_COLORS, LABELS, labelName } from '@/lib/emotions'
import { BEST, DEMO_MODEL, METRICS, MODELS, TEAM_AGREEMENT } from '@/lib/presentation'
import { cn } from '@/lib/utils'

const TEAM = 'Lucas Starkey · Trigg Lampkins · Trey Gannod · Braylon Trail · Isaiah Chastain'

const DEFINITIONS = [
  ['Emotion', 'The tone of the text: one of seven labels. Not what the author truly feels.'],
  ['W=5 context', 'The target message plus up to four messages before it.'],
  ['Held-out test', '214 human-labeled messages kept out of training.'],
  ['Neutral cutoff (τ)', 'In testing, low-confidence predictions count as neutral. The live demo skips this.'],
]

const METRIC_DEFINITIONS = [
  ['Balanced accuracy', 'Share of each emotion found, averaged so all seven count equally.'],
  ['Macro-F1', 'Balances false alarms and misses, averaged across all seven.'],
  ["Cohen's kappa", 'Agreement with the human labels beyond chance. 0 means chance.'],
  ['Team agreement', 'Kappa between our own labels: the benchmark for the models. Not measured yet.'],
]

const USES = [
  { icon: Activity, title: 'See the shift', text: 'Track seven emotions across a server over time.' },
  { icon: Filter, title: 'Narrow it down', text: 'Filter by channel or member to see where to look.' },
  { icon: MessageSquareText, title: 'Try it live', text: 'Type a message and see a score for every emotion.' },
]

/** Reveal's own CSS is unlayered and beats Tailwind on <section>, so layout goes on this inner div. */
function Slide({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <section>
      <div className={cn('flex flex-col gap-5 text-left', className)}>{children}</div>
    </section>
  )
}

function Heading({ title, subtitle }: { title: string; subtitle?: string }) {
  return (
    <div className="flex flex-col gap-1">
      <h2 className="text-3xl font-light">{title}</h2>
      {subtitle && <p className="text-base text-muted-foreground">{subtitle}</p>}
    </div>
  )
}

function DefinitionCard({ title, items }: { title: string; items: string[][] }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-xl">{title}</CardTitle>
      </CardHeader>
      <CardContent>
        <dl className="flex flex-col gap-3 text-base leading-snug">
          {items.map(([term, text]) => (
            <div key={term}>
              <dt className="font-medium">{term}</dt>
              <dd className="text-muted-foreground">{text}</dd>
            </div>
          ))}
        </dl>
      </CardContent>
    </Card>
  )
}

function ModelTable() {
  return (
    <Card className="py-2">
      <CardContent>
        <Table className="text-base">
          <TableHeader>
            <TableRow>
              <TableHead>Model</TableHead>
              {METRICS.map((m) => (
                <TableHead key={m.key} className="text-right">{m.name}</TableHead>
              ))}
            </TableRow>
          </TableHeader>
          <TableBody>
            {MODELS.map(({ id, name, scores }) => (
              <TableRow key={id} data-state={id === DEMO_MODEL ? 'selected' : undefined}>
                <TableCell className="py-1.5">
                  <span className="flex items-center gap-2">
                    {name}
                    {id === DEMO_MODEL && <Badge>In the demo</Badge>}
                  </span>
                </TableCell>
                {METRICS.map(({ key }) => (
                  <TableCell
                    key={key}
                    className={cn(
                      'py-1.5 text-right font-mono',
                      scores[key] === BEST[key] ? 'font-bold' : 'text-muted-foreground',
                    )}
                  >
                    {scores[key].toFixed(3)}
                  </TableCell>
                ))}
              </TableRow>
            ))}
            <TableRow>
              <TableCell className="py-1.5">Our team's agreement</TableCell>
              {METRICS.map(({ key }) => (
                <TableCell key={key} className="py-1.5 text-right font-mono text-muted-foreground">
                  {key !== 'cohen_kappa' ? '—' : TEAM_AGREEMENT === null ? <Badge variant="outline">TBD</Badge> : TEAM_AGREEMENT.toFixed(3)}
                </TableCell>
              ))}
            </TableRow>
          </TableBody>
        </Table>
      </CardContent>
    </Card>
  )
}

export default function PresentationPage() {
  const deckRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    let deck: InstanceType<typeof Reveal> | undefined
    let ready: Promise<unknown> | undefined
    // Deferred so StrictMode's immediate unmount cancels it; two decks on one element would
    // each handle every key press.
    const timer = setTimeout(() => {
      deck = new Reveal(deckRef.current!, {
        embedded: true, // keep Reveal's classes off <html> and <body>, which the dashboard shares
        width: 960,
        height: 540,
        margin: 0.05,
        hash: false,
        controlsTutorial: false,
        progress: false,
        transition: 'slide',
      })
      ready = deck.initialize()
    })
    return () => {
      clearTimeout(timer)
      void ready?.then(() => deck?.destroy())
    }
  }, [])

  return (
    // Inline styles, because reveal.css sets these on .reveal-viewport outside Tailwind's layers.
    <div
      className="reveal-viewport [&_.controls]:text-muted-foreground!"
      style={{
        position: 'fixed',
        inset: 0,
        height: '100dvh',
        background: 'var(--background)',
        color: 'var(--foreground)',
        lineHeight: 1.5,
      }}
    >
      <div className="reveal" ref={deckRef}>
        <div className="slides">
          {/* One horizontal slide holding a vertical stack: the down arrow moves through it. */}
          <section>
            <Slide className="items-center gap-6 text-center">
              <h1 className="text-7xl font-light tracking-tight">VibeShift</h1>
              <p className="text-2xl text-muted-foreground">See how the mood of a Discord community changes</p>
              <div className="flex flex-wrap justify-center gap-2">
                {LABELS.map((l) => (
                  <Badge key={l} variant="outline" className="h-8 gap-2 px-3 text-sm">
                    <span className="size-3 rounded-full" style={{ background: EMOTION_COLORS[l] }} />
                    {labelName(l)}
                  </Badge>
                ))}
              </div>
              <div className="text-base text-muted-foreground">
                <p>{TEAM}</p>
                <p>CSC 4240/5240: Artificial Intelligence</p>
              </div>
            </Slide>

            <Slide>
              <Heading title="Definitions and metrics" />
              <div className="grid grid-cols-2 gap-4">
                <DefinitionCard title="Definitions" items={DEFINITIONS} />
                <DefinitionCard title="Metrics" items={METRIC_DEFINITIONS} />
              </div>
            </Slide>

            <Slide className="gap-3">
              <Heading
                title="Laya leads every baseline"
                subtitle="People disagree about emotion too. We expect Laya to compare well with our team's own agreement, once we measure it."
              />
              <ModelTable />
              <p className="text-sm text-muted-foreground">
                Bold = best model. Early result: 214 messages (78% neutral), one annotator, only 3 anger and 1 fear.
                Trained models (all but Laya and always-neutral) also learned from Laya-generated labels.
              </p>
            </Slide>

            <Slide className="gap-6">
              <Heading title="Demo: spot a mood shift, then look closer" />
              <div className="grid grid-cols-3 gap-4">
                {USES.map(({ icon: Icon, title, text }) => (
                  <Card key={title}>
                    <CardHeader>
                      <Icon className="mb-2 size-7" />
                      <CardTitle className="text-xl">{title}</CardTitle>
                      <CardDescription className="text-base">{text}</CardDescription>
                    </CardHeader>
                  </Card>
                ))}
              </div>
              <p className="text-xl">
                Useful today for knowing where to look. <span className="text-muted-foreground">People still make the call.</span>
              </p>
              {/* New tabs, so the deck keeps its place. */}
              <div className="flex gap-3">
                <Button asChild size="lg" className="h-11 px-5 text-base">
                  <a href="/" target="_blank" rel="noreferrer"><Activity />Open dashboard</a>
                </Button>
                <Button asChild size="lg" variant="outline" className="h-11 px-5 text-base">
                  <a href="/try-model" target="_blank" rel="noreferrer"><MessageSquareText />Try the model</a>
                </Button>
              </div>
            </Slide>
          </section>
        </div>
      </div>
    </div>
  )
}
