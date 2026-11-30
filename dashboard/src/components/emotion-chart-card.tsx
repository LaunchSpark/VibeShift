import { Brush, CartesianGrid, Line, LineChart, XAxis, YAxis } from 'recharts'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { ChartContainer, ChartTooltip, type ChartConfig } from '@/components/ui/chart'
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from '@/components/ui/empty'
import { Skeleton } from '@/components/ui/skeleton'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { EMOTION_COLORS, LABELS, labelName, type Label } from '@/lib/emotions'
import type { SeriesPoint } from '@/lib/series'

const LAST_HINT = 'At least one emotion must stay visible'
const MONO = 'var(--font-mono)'
const MINUTE_MS = 60_000
const DAY_MS = 24 * 60 * MINUTE_MS
const SCRUB_DAYS = 7

function dotFor(color: string) {
  // Hollow circle in the line color; skip null points.
  return function Dot(props: { cx?: number; cy?: number; value?: unknown; index?: number }) {
    const { cx, cy, value, index } = props
    if (value === null || value === undefined || cx === undefined || cy === undefined) return <g key={index} />
    return <circle key={index} cx={cx} cy={cy} r={3} fill="var(--card)" stroke={color} strokeWidth={2} />
  }
}

/** Y-axis ceiling. Daily: (max visible value + 5) rounded up to a multiple of 10, capped at 100. */
function yMax(series: SeriesPoint[], visible: readonly Label[], resolution: 'daily' | 'minute'): number {
  let max = 0
  for (const p of series) for (const l of visible) max = Math.max(max, p.values[l] ?? 0)
  if (resolution === 'minute') return Math.max(2, 2 * Math.ceil(max / 2)) // even, so the middle tick is a whole number
  return Math.min(100, Math.ceil((max + 5) / 10) * 10)
}

function subtitle(days: number, ma: number, resolution: 'daily' | 'minute', minuteWindowDays: number): string {
  if (resolution === 'minute') {
    const span = minuteWindowDays === 1 ? 'Last 24 hours' : `Last ${minuteWindowDays} days`
    return `${span} · messages per emotion, counted by minute`
  }
  const span = `Last ${days} ${days === 1 ? 'day' : 'days'}`
  return ma === 1 ? `${span} · daily probability scores` : `${span} · ${ma}-day moving average of probability scores`
}

function Header({ days, ma, resolution, minuteWindowDays }: { days: number; ma: number; resolution: 'daily' | 'minute'; minuteWindowDays: number }) {
  return (
    <CardHeader>
      <CardTitle className="text-3xl font-light">Emotion Prevalence History</CardTitle>
      <CardDescription>{subtitle(days, ma, resolution, minuteWindowDays)}</CardDescription>
    </CardHeader>
  )
}

export function EmotionChartCardSkeleton({ days, ma }: { days: number; ma: number }) {
  return (
    <Card>
      <Header days={days} ma={ma} resolution="daily" minuteWindowDays={1} />
      <CardContent className="flex flex-col gap-4">
        <div className="flex flex-wrap gap-2">
          {Array.from({ length: 4 }, (_, i) => (
            <Skeleton key={i} className="h-9 w-28 rounded-full" />
          ))}
        </div>
        <Skeleton className="h-72 w-full" />
      </CardContent>
    </Card>
  )
}

export function EmotionChartCard({
  series,
  days,
  ma,
  visible,
  onChange,
  resolution,
  onResolutionChange,
  minuteWindowEnd,
  onMinuteWindowEndChange,
  minuteWindowDays,
  onMinuteWindowDaysChange,
}: {
  series: SeriesPoint[]
  days: number
  ma: number
  /** Canonical LABELS order. */
  visible: Label[]
  onChange: (labels: Label[]) => void
  resolution: 'daily' | 'minute'
  onResolutionChange: (resolution: 'daily' | 'minute') => void
  minuteWindowEnd: number
  onMinuteWindowEndChange: (end: number) => void
  minuteWindowDays: number
  onMinuteWindowDaysChange: (days: number) => void
}) {
  const config = Object.fromEntries(
    LABELS.map((l) => [l, { label: labelName(l), color: EMOTION_COLORS[l] }]),
  ) as ChartConfig
  const data = series.map((p) => ({ day: p.day, count: p.count, ...p.values }))
  const chartLabels = resolution === 'minute' ? LABELS : visible
  const empty = resolution === 'minute'
    ? !series.some((p) => p.count > 0)
    : !visible.some((l) => series.some((p) => p.values[l] !== null))
  const last = data.length - 1
  const minuteTickEvery = Math.max(1, Math.ceil(data.length / 12))
  const ticks = data.filter((_, i) => resolution === 'minute' ? i % minuteTickEvery === 0 : (last - i) % 4 === 0).map((d) => d.day)
  const top = yMax(series, chartLabels, resolution)

  return (
    <Card>
      <Header days={days} ma={ma} resolution={resolution} minuteWindowDays={minuteWindowDays} />
      <CardContent className="flex flex-col gap-4">
        <ToggleGroup
          type="single"
          variant="outline"
          value={resolution}
          onValueChange={(value) => { if (value === 'daily' || value === 'minute') onResolutionChange(value) }}
          aria-label="Chart time resolution"
          className="w-fit"
        >
          <ToggleGroupItem value="daily" className="h-8 px-3">Daily</ToggleGroupItem>
          <ToggleGroupItem value="minute" className="h-8 px-3">Minute by minute</ToggleGroupItem>
        </ToggleGroup>
        {resolution === 'minute' && (() => {
          const latest = Date.now()
          const earliest = latest - (SCRUB_DAYS - minuteWindowDays) * DAY_MS
          const windowStart = new Date(minuteWindowEnd - minuteWindowDays * DAY_MS + MINUTE_MS)
          const windowEnd = new Date(minuteWindowEnd)
          const format = (date: Date) => date.toLocaleString([], {
            weekday: 'short', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit',
          })
          return (
            <div className="flex flex-col gap-1.5" aria-label="Minute chart time range">
              <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
                <ToggleGroup
                  type="single"
                  variant="outline"
                  value={String(minuteWindowDays)}
                  onValueChange={(value) => {
                    const next = Number(value)
                    if (next === 1 || next === 3 || next === 7) {
                      const latestWindowEnd = Date.now() - (SCRUB_DAYS - next) * DAY_MS
                      onMinuteWindowEndChange(Math.max(minuteWindowEnd, latestWindowEnd))
                      onMinuteWindowDaysChange(next)
                    }
                  }}
                  aria-label="Minute chart range length"
                  className="w-fit"
                >
                  <ToggleGroupItem value="1" className="h-8 px-3">24 hours</ToggleGroupItem>
                  <ToggleGroupItem value="3" className="h-8 px-3">3 days</ToggleGroupItem>
                  <ToggleGroupItem value="7" className="h-8 px-3">7 days</ToggleGroupItem>
                </ToggleGroup>
                <span className="text-xs text-muted-foreground">{format(windowStart)} – {format(windowEnd)}</span>
              </div>
              <input
                aria-label={`Scrub the ${minuteWindowDays}-day chart window across the last 7 days`}
                type="range"
                min={earliest}
                max={latest}
                step={15 * MINUTE_MS}
                value={Math.min(minuteWindowEnd, latest)}
                onChange={(event) => onMinuteWindowEndChange(Number(event.currentTarget.value))}
                disabled={minuteWindowDays === SCRUB_DAYS}
                className="h-2 w-full cursor-pointer accent-primary"
              />
              <div className="flex justify-between text-[11px] text-muted-foreground">
                <span>{minuteWindowDays === SCRUB_DAYS ? '7-day range' : format(new Date(earliest - minuteWindowDays * DAY_MS + MINUTE_MS))}</span>
                <span>Now</span>
              </div>
            </div>
          )
        })()}
        {resolution === 'daily' && <ToggleGroup
          type="multiple"
          variant="outline"
          spacing={2}
          className="flex-wrap"
          aria-label="Visible emotions"
          value={visible}
          onValueChange={(v) => {
            // The last visible item is disabled, so v is never empty. Report in canonical order.
            onChange(LABELS.filter((l) => v.includes(l)))
          }}
        >
          {LABELS.map((l) => {
            const lastOne = visible.length === 1 && visible[0] === l
            return (
              <ToggleGroupItem
                key={l}
                value={l}
                disabled={lastOne}
                aria-describedby={lastOne ? 'last-emotion-hint' : undefined}
                title={lastOne ? LAST_HINT : undefined}
                className="h-9 rounded-full px-4 data-[state=off]:opacity-50"
              >
                <span className="size-4 rounded-full" style={{ background: EMOTION_COLORS[l] }} />
                {labelName(l)}
              </ToggleGroupItem>
            )
          })}
        </ToggleGroup>}
        <span id="last-emotion-hint" className="sr-only">
          {LAST_HINT}
        </span>
        {resolution === 'minute' && (
          <div className="flex flex-wrap gap-x-4 gap-y-2" aria-label="All emotions">
            {LABELS.map((l) => (
              <span key={l} className="flex items-center gap-1.5 text-xs">
                <span className="size-2 rounded-full" style={{ background: EMOTION_COLORS[l] }} />
                {labelName(l)}
              </span>
            ))}
          </div>
        )}
        <div className="rounded-xl bg-background/40 p-2 sm:p-4">
          {empty ? (
            <Empty className="h-72">
              <EmptyHeader>
                <EmptyTitle>No scored messages</EmptyTitle>
                <EmptyDescription>Nothing in this view has been scored yet. Try a wider range or fewer filters.</EmptyDescription>
              </EmptyHeader>
            </Empty>
          ) : (
            <ChartContainer config={config} className="h-72 w-full">
              <LineChart data={data} margin={{ left: 0, right: 28, top: 8 }}>
                <CartesianGrid vertical={false} stroke="var(--border)" />
                <XAxis
                  dataKey="day"
                  ticks={ticks}
                  tickLine={false}
                  axisLine={false}
                  tickMargin={8}
                  tickFormatter={(d: string) => resolution === 'minute'
                    ? new Date(d).toLocaleString([], minuteWindowDays > 1
                      ? { weekday: 'short', hour: 'numeric' }
                      : { hour: '2-digit', minute: '2-digit' })
                    : d.slice(5)}
                  tick={{ fontFamily: MONO, fontSize: 12 }}
                />
                <YAxis
                  domain={[0, top]}
                  ticks={[0, top / 2, top]}
                  tickFormatter={(v: number) => resolution === 'minute' ? String(Math.round(v)) : `${v}%`}
                  tickLine={false}
                  axisLine={false}
                  width={44}
                  tick={{ fontFamily: MONO, fontSize: 12 }}
                />
                <ChartTooltip
                  content={({ active, payload, label }) => {
                    if (!active || !payload?.length) return null
                    const count = payload[0]?.payload?.count ?? 0
                    return (
                      <div className="grid min-w-36 gap-1.5 rounded-lg border bg-popover px-2.5 py-1.5 text-xs shadow-xl">
                        <div className="font-medium">{resolution === 'minute'
                          ? new Date(String(label)).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })
                          : String(label)}</div>
                        <div className="text-muted-foreground">{count} messages</div>
                        {payload.map((p) => (
                          <div key={String(p.dataKey)} className="flex items-center justify-between gap-4">
                            <span className="flex items-center gap-1.5">
                              <span className="size-2 rounded-full" style={{ background: p.color }} />
                              {labelName(p.dataKey as Label)}
                            </span>
                            <span className="font-mono">{typeof p.value === 'number'
                              ? resolution === 'minute' ? `${Math.round(p.value)} messages` : `${Math.round(p.value)}%`
                              : '—'}</span>
                          </div>
                        ))}
                      </div>
                    )
                  }}
                />
                {chartLabels.map((l) => (
                  <Line
                    key={l}
                    dataKey={l}
                    type="monotone"
                    stroke={EMOTION_COLORS[l]}
                    strokeWidth={2.5}
                    connectNulls={false}
                    dot={resolution === 'minute' ? false : dotFor(EMOTION_COLORS[l])}
                    activeDot={{ r: 4 }}
                    isAnimationActive={false}
                  />
                ))}
                <Brush
                  dataKey="day"
                  height={24}
                  travellerWidth={10}
                  stroke="var(--primary)"
                  fill="var(--background)"
                  tickFormatter={(d: string) => resolution === 'minute'
                    ? new Date(d).toLocaleString([], minuteWindowDays > 1
                      ? { weekday: 'short', hour: 'numeric' }
                      : { hour: '2-digit', minute: '2-digit' })
                    : d.slice(5)}
                />
              </LineChart>
            </ChartContainer>
          )}
        </div>
      </CardContent>
    </Card>
  )
}
