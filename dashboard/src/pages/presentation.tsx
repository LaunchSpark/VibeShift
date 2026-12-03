import { useEffect, useRef, type ReactNode } from 'react'
import Reveal from 'reveal.js'
import 'reveal.js/reveal.css'
import { Activity, ChevronRight, Filter, MessageSquareText } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { EMOTION_COLORS, LABELS, labelName } from '@/lib/emotions'
import {
  AGREEMENT, BEST, DEMO_MODEL, LABELED, LATENCY, LAYA_ERRORS, LAYA_F1, METRICS, MODELS, TEST,
} from '@/lib/presentation'
import { cn } from '@/lib/utils'

const TEAM = 'Lucas Starkey · Braylon Trail · Trey Gannod · Isaiah Chastain · Trigg Lampkins'

const PIPELINE = [
  ['Discord', 'New messages in the server'],
  ['Bot', 'Reads each one with the four before it'],
  ['Laya', 'Scores all seven emotions'],
  ['PocketBase', 'Stores scores and totals'],
  ['Dashboard', 'Shows the shift over time'],
]

const METRIC_DEFINITIONS = [
  ['Balanced accuracy', 'Share of each emotion found, averaged so all seven count equally.'],
  ['Macro-F1', 'Balances false alarms and misses, averaged across all seven.'],
  ["Cohen's kappa", 'Agreement beyond chance. 0 means chance, 1 means perfect.'],
]

const USES = [
  { icon: Activity, title: 'See the shift', text: 'Track seven emotions across a server over time.' },
  { icon: Filter, title: 'Narrow it down', text: 'Filter by channel or member to see where to look.' },
  { icon: MessageSquareText, title: 'Try it live', text: 'Type a message and see a score for every emotion.' },
]

const pct = (n: number, of: number) => `${Math.round((100 * n) / of)}%`

/** Reveal's own CSS is unlayered and beats Tailwind on <section>, so layout goes on this inner div. */
function Slide({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <section>
      <div className={cn('flex flex-col gap-5 text-left', className)}>{children}</div>
    </section>
  )
}

/** Who presents this part. */
function Speaker({ name }: { name: string }) {
  return <Badge variant="secondary" className="h-7 shrink-0 px-3 text-sm">{name}</Badge>
}

function Heading({ title, subtitle, speaker }: { title: string; subtitle?: ReactNode; speaker: string }) {
  return (
    <div className="flex items-start justify-between gap-6">
      <div className="flex flex-col gap-1">
        <h2 className="text-3xl font-light">{title}</h2>
        {subtitle && <p className="text-base text-muted-foreground">{subtitle}</p>}
      </div>
      <Speaker name={speaker} />
    </div>
  )
}

type Bar = { key: string; label: string; value: number; text: string; color: string; strong?: boolean }

/**
 * Labeled horizontal bars. Every bar carries its name and value as text, so identity never rests
 * on color alone (the emotion colors are too close for some color-blind viewers).
 */
function BarList({ bars, min = 0, max }: { bars: Bar[]; min?: number; max: number }) {
  const span = max - min
  const zero = (-min / span) * 100
  return (
    <div className="grid grid-cols-[auto_1fr_auto] items-center gap-x-3 gap-y-2 text-sm">
      {bars.map(({ key, label, value, text, color, strong }) => {
        const width = (Math.abs(value) / span) * 100
        return (
          <div key={key} className="contents" title={`${label}: ${text}`}>
            <span className={strong ? 'font-medium' : 'text-muted-foreground'}>{label}</span>
            <div className="relative h-3.5">
              {min < 0 && <div className="absolute inset-y-[-4px] w-px bg-border" style={{ left: `${zero}%` }} />}
              <div
                className={cn('absolute inset-y-0', value < 0 ? 'rounded-l' : 'rounded-r')}
                style={{
                  background: color,
                  left: `${value < 0 ? zero - width : zero}%`,
                  width: `max(${width}%, 2px)`,
                }}
              />
            </div>
            <span className={cn('text-right font-mono tabular-nums', strong ? 'font-medium' : 'text-muted-foreground')}>
              {text}
            </span>
          </div>
        )
      })}
    </div>
  )
}

function ModelTable() {
  return (
    <Card className="py-2">
      <CardContent>
        <Table className="text-sm">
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
                <TableCell className="py-1">
                  <span className="flex items-center gap-2">
                    {name}
                    {id === DEMO_MODEL && <Badge>In the demo</Badge>}
                  </span>
                </TableCell>
                {METRICS.map(({ key }) => (
                  <TableCell
                    key={key}
                    className={cn(
                      'py-1 text-right font-mono',
                      scores[key] === BEST[key] ? 'font-bold' : 'text-muted-foreground',
                    )}
                  >
                    {scores[key].toFixed(3)}
                  </TableCell>
                ))}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </CardContent>
    </Card>
  )
}

const LABEL_BARS: Bar[] = LABELS.map((l) => ({
  key: l,
  label: labelName(l),
  value: LABELED.counts[l],
  text: `${LABELED.counts[l]} · ${pct(LABELED.counts[l], LABELED.messages)}`,
  color: EMOTION_COLORS[l],
}))

const ERROR_BARS: Bar[] = LAYA_ERRORS.categories.map((e) => ({
  key: e.id,
  label: e.name,
  value: e.count,
  text: String(e.count),
  color: 'var(--muted-foreground)',
}))

const AGREEMENT_BARS: Bar[] = [
  {
    key: 'people',
    label: 'Braylon vs. Trey',
    value: AGREEMENT.people.kappa,
    text: AGREEMENT.people.kappa.toFixed(2),
    color: 'var(--foreground)',
    strong: true,
  },
  ...AGREEMENT.models.map((m) => ({
    key: m.id,
    label: `${m.name} vs. them`,
    value: m.kappa,
    text: m.kappa.toFixed(2).replace('-', '−'),
    color: 'var(--muted-foreground)',
    strong: m.id === DEMO_MODEL,
  })),
]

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

  const peopleRatio = AGREEMENT.people.kappa / AGREEMENT.models.find((m) => m.id === DEMO_MODEL)!.kappa
  const shortReplies = LAYA_ERRORS.categories.find((e) => e.id.startsWith('short'))!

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
            {/* Lucas */}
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

            <Slide className="gap-7">
              <Heading
                title="How it works"
                subtitle="Moderators can't read everything. VibeShift reads it and shows where the mood changes."
                speaker="Lucas"
              />
              <div className="flex items-stretch gap-1">
                {PIPELINE.map(([name, text], i) => (
                  <div key={name} className="flex flex-1 items-center gap-1">
                    <Card className="h-full flex-1 gap-2 py-4">
                      <CardHeader className="px-4">
                        <CardTitle className="text-lg">{name}</CardTitle>
                        <CardDescription className="text-sm leading-snug">{text}</CardDescription>
                      </CardHeader>
                    </Card>
                    {i < PIPELINE.length - 1 && <ChevronRight className="size-5 shrink-0 text-muted-foreground" />}
                  </div>
                ))}
              </div>
              <p className="text-lg text-muted-foreground">
                <span className="text-foreground">Laya</span> is an emotion model we fine-tuned. It reads the message
                plus the four before it (W=5), because tone depends on context.
              </p>
              {/* New tabs, so the deck keeps its place. */}
              <Button asChild size="lg" className="h-11 w-fit px-5 text-base">
                <a href="/" target="_blank" rel="noreferrer"><Activity />Open dashboard</a>
              </Button>
            </Slide>

            {/* Braylon */}
            <Slide className="gap-4">
              <Heading
                title="Building the test set"
                subtitle={`${LABELED.messages.toLocaleString()} messages from ${LABELED.conversations} conversations, each labeled by hand with its W=5 context.`}
                speaker="Braylon"
              />
              <div className="grid grid-cols-[1.15fr_1fr] gap-4">
                <Card className="gap-3">
                  <CardHeader>
                    <CardTitle className="text-lg">Labels: mostly neutral</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <BarList bars={LABEL_BARS} max={LABELED.counts.neutral} />
                  </CardContent>
                </Card>
                <Card className="gap-3">
                  <CardHeader>
                    <CardTitle className="text-lg">How we score models</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <dl className="flex flex-col gap-2.5 text-sm leading-snug">
                      {METRIC_DEFINITIONS.map(([term, text]) => (
                        <div key={term}>
                          <dt className="font-medium">{term}</dt>
                          <dd className="text-muted-foreground">{text}</dd>
                        </div>
                      ))}
                    </dl>
                  </CardContent>
                </Card>
              </div>
              <p className="text-base text-muted-foreground">
                Always guessing neutral is {TEST.neutralPct}% accurate, so we skip plain accuracy. Models are tested on{' '}
                {TEST.messages} messages from {TEST.conversations} conversations they never trained on.
              </p>
            </Slide>

            <Slide className="gap-5">
              <Heading title="How sure are we, and where does Laya miss?" speaker="Braylon" />
              <div className="grid grid-cols-[0.8fr_1.2fr] gap-4">
                <Card className="gap-3">
                  <CardHeader>
                    <CardDescription className="text-base">Laya's macro-F1</CardDescription>
                    <CardTitle className="font-mono text-6xl font-light">{LAYA_F1.value.toFixed(2)}</CardTitle>
                  </CardHeader>
                  <CardContent className="text-sm leading-snug text-muted-foreground">
                    95% range: <span className="font-mono text-foreground">{LAYA_F1.low.toFixed(2)}–{LAYA_F1.high.toFixed(2)}</span>,
                    from resampling the {TEST.conversations} test conversations. Small test set, wide range.
                  </CardContent>
                </Card>
                <Card className="gap-3">
                  <CardHeader>
                    <CardTitle className="text-lg">
                      Its {LAYA_ERRORS.total} wrong answers out of {TEST.messages}
                    </CardTitle>
                  </CardHeader>
                  <CardContent>
                    <BarList bars={ERROR_BARS} max={LAYA_ERRORS.categories[0].count} />
                  </CardContent>
                </Card>
              </div>
              <p className="text-xl">
                {pct(shortReplies.count, LAYA_ERRORS.total)} of misses are replies of three words or fewer.{' '}
                <span className="text-muted-foreground">They give the model little to go on.</span>
              </p>
            </Slide>

            {/* Trey */}
            <Slide className="gap-4">
              <Heading
                title="Do people even agree?"
                subtitle={`Braylon and Trey both labeled the same ${AGREEMENT.messages} messages. Cohen's kappa: 0 is chance, 1 is perfect.`}
                speaker="Trey"
              />
              <Card className="gap-3">
                <CardContent>
                  <BarList bars={AGREEMENT_BARS} min={-0.05} max={0.45} />
                </CardContent>
              </Card>
              <p className="text-xl">
                People agree with each other about {peopleRatio.toFixed(0)}× as much as Laya agrees with them.{' '}
                <span className="text-muted-foreground">
                  Even people only match {AGREEMENT.people.percent}% of the time.
                </span>
              </p>
              <div className="flex flex-col gap-1 text-sm text-muted-foreground">
                <p>
                  Time per message:{' '}
                  {LATENCY.map((l) => `${l.name} ${l.ms < 1 ? '<0.1 ms' : l.ms < 1000 ? `${l.ms} ms` : `${(l.ms / 1000).toFixed(1)} s`}`).join(' · ')}
                </p>
                <p>Models use their top label here, with no neutral cutoff, so kappa differs from the next slide.</p>
              </div>
            </Slide>

            {/* Isaiah */}
            <Slide className="gap-3">
              <Heading
                title="Laya leads every baseline"
                subtitle="Same 214 test messages for every model. More training on Laya's own labels made it worse."
                speaker="Isaiah"
              />
              <ModelTable />
              {/* Button on the left: Reveal's arrows sit at bottom right. */}
              <div className="flex items-center gap-4">
                <Button asChild size="lg" variant="outline" className="h-10 shrink-0 px-4 text-base">
                  <a href="/try-model" target="_blank" rel="noreferrer"><MessageSquareText />Try the model</a>
                </Button>
                <p className="text-sm text-muted-foreground">
                  Bold = best. Scored against Braylon's labels; only 3 anger and 1 fear in the test set.
                </p>
              </div>
            </Slide>

            {/* Lucas */}
            <Slide className="gap-6">
              <Heading title="So is it useful?" speaker="Lucas" />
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
              <p className="text-2xl">
                Yes, for knowing where to look. <span className="text-muted-foreground">People still make the call.</span>
              </p>
              <p className="text-base text-muted-foreground">
                Limits: a small test set that's {TEST.neutralPct}% neutral, two labelers, and a model that agrees with
                people less than they agree with each other.
              </p>
            </Slide>
          </section>
        </div>
      </div>
    </div>
  )
}
