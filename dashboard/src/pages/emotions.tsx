import { useEffect, useMemo, useState } from 'react'
import { useShell } from '@/lib/shell'
import { ErrorAlert, InfoAlert } from '@/components/app-alert'
import { EmotionChartCard, EmotionChartCardSkeleton } from '@/components/emotion-chart-card'
import { EmotionStatCards, EmotionStatCardsSkeleton } from '@/components/emotion-stat-cards'
import { FiltersPanel } from '@/components/filters-panel'
import { useFetched } from '@/hooks/use-fetched'
import { fetchChannels, fetchEarliestRollupDay, fetchGuild, fetchMembers, fetchPendingCount, fetchRecentScoredMessages, fetchRollups } from '@/lib/data'
import { LABELS, type Label } from '@/lib/emotions'
import { earliestDay, resolveRange, useFilters } from '@/lib/filters'
import { buildMinuteSeries, buildSeries, shiftDay, topEmotions } from '@/lib/series'

const DAY_MS = 86_400_000
const todayUtc = () => new Date().toISOString().slice(0, 10)

/** Remounted per guild so no state (rows, channels, ...) leaks between guilds. */
export default function EmotionsPage() {
  const { guild } = useShell()
  return <EmotionsView key={guild!.guild_id} gid={guild!.guild_id} historyDepth={guild!.history_depth} />
}

function EmotionsView({ gid, historyDepth }: { gid: string; historyDepth: string | null }) {
  const [filters, update] = useFilters()
  const [resolution, setResolution] = useState<'daily' | 'minute'>('daily')
  const [minuteWindowDays, setMinuteWindowDays] = useState(3)
  const [minuteWindowEnd, setMinuteWindowEnd] = useState(() => Date.now())
  useEffect(() => {
    // Keep the live window moving, but let a scrubbed historical window stay put.
    if (resolution !== 'minute' || minuteWindowEnd < Date.now() - 60_000) return
    const timer = window.setInterval(() => {
      setMinuteWindowEnd(Date.now())
    }, 60_000)
    return () => window.clearInterval(timer)
  }, [resolution, minuteWindowEnd])
  const { ma, emotions } = filters
  const peopleKey = filters.people.join(',')
  const channelsKey = filters.channels.join(',')

  const today = todayUtc()
  // "All time" starts at the oldest data we have: the extended depth (fresh, not the
  // page-load value) or, for a guild never extended, its oldest rollup day.
  const bounds = useFetched(gid, async () => {
    const [g, first] = await Promise.all([fetchGuild(gid), fetchEarliestRollupDay(gid)])
    return earliestDay(g.history_depth, first)
  })
  const waiting = filters.range === 'all' && bounds.loading
  const { from, to } = resolveRange(filters, today, bounds.data ?? historyDepth)
  const days = Math.round((Date.parse(to) - Date.parse(from)) / DAY_MS) + 1

  const channels = useFetched(gid, () => fetchChannels(gid))
  const members = useFetched(gid, () => fetchMembers(gid))
  const pending = useFetched(gid, () => fetchPendingCount(gid))
  const lifetimeFrom = bounds.data ?? historyDepth ?? today
  const lifetimeRollups = useFetched(`${gid}|lifetime|${bounds.loading}|${lifetimeFrom}|${today}`, () =>
    bounds.loading
      ? Promise.resolve(null)
      : fetchRollups({ guild: gid, from: lifetimeFrom, to: today, channels: [], people: [] }),
  )
  const rollups = useFetched(`${gid}|${waiting}|${from}|${to}|${ma}|${peopleKey}|${channelsKey}`, () =>
    waiting ? Promise.resolve(null) : fetchRollups({
      guild: gid,
      from: shiftDay(from, -(ma - 1)),
      to,
      channels: channelsKey ? channelsKey.split(',') : [],
      people: peopleKey ? peopleKey.split(',') : [],
    }),
  )
  const rows = waiting ? null : rollups.data

  const series = useMemo(() => (rows ? buildSeries(rows, from, to, ma) : []), [rows, from, to, ma])
  const minuteCount = minuteWindowDays * 24 * 60
  const minuteSince = new Date(Math.floor(minuteWindowEnd / 60_000) * 60_000 - (minuteCount - 1) * 60_000).toISOString()
  const minuteKey = `${gid}|${resolution}|${minuteSince}|${minuteWindowEnd}|${minuteWindowDays}|${peopleKey}|${channelsKey}`
  const minuteMessages = useFetched(minuteKey, () => resolution === 'minute'
    ? fetchRecentScoredMessages({
        guild: gid,
        channels: channelsKey ? channelsKey.split(',') : [],
        people: peopleKey ? peopleKey.split(',') : [],
      }, minuteSince)
    : Promise.resolve([]),
  )
  const minuteSeries = useMemo(
    () => minuteMessages.data ? buildMinuteSeries(minuteMessages.data, minuteWindowEnd, minuteWindowDays) : [],
    [minuteMessages.data, minuteWindowEnd, minuteWindowDays],
  )
  // Rank over the visible window only, not the moving-average lookback padding.
  const top = useMemo(
    () => (rows ? topEmotions(rows.filter((r) => r.day >= from && r.day <= to), 4) : []),
    [rows, from, to],
  )
  const emotionsKey = emotions?.join(',') ?? ''
  const visible: Label[] = useMemo(() => {
    const chosen = new Set<Label>(emotionsKey ? (emotionsKey.split(',') as Label[]) : top)
    return LABELS.filter((l) => chosen.has(l))
  }, [emotionsKey, top])

  return (
    <div className="flex flex-col gap-4">
      <FiltersPanel
        filters={filters}
        update={update}
        channels={channels.data ?? []}
        members={members.data ?? []}
        from={from}
        to={to}
        today={today}
      />
      {rollups.error && <ErrorAlert title="Could not load emotion data" message={rollups.error} />}
      {bounds.error && <ErrorAlert title="Could not load history range" message={bounds.error} />}
      {channels.error && <ErrorAlert title="Could not load channels" message={channels.error} />}
      {members.error && <ErrorAlert title="Could not load people" message={members.error} />}
      {pending.error && <ErrorAlert title="Could not load pending count" message={pending.error} />}
      {lifetimeRollups.error && <ErrorAlert title="Could not load all-time emotion totals" message={lifetimeRollups.error} />}
      {resolution === 'minute' && minuteMessages.error && <ErrorAlert title="Could not load minute-level data" message={minuteMessages.error} />}
      {(pending.data ?? 0) > 0 && <InfoAlert title={`${pending.data} messages waiting to be scored`} />}
      {rows === null ? (
        rollups.error ? null : (
          <>
            <EmotionChartCardSkeleton days={days} ma={ma} />
            <EmotionStatCardsSkeleton />
          </>
        )
      ) : (
        <>
          <EmotionChartCard
            series={resolution === 'minute' ? minuteSeries : series}
            days={days}
            ma={ma}
            visible={visible}
            onChange={(next) => update({ emotions: next })}
            resolution={resolution}
            onResolutionChange={setResolution}
            minuteWindowEnd={minuteWindowEnd}
            onMinuteWindowEndChange={setMinuteWindowEnd}
            minuteWindowDays={minuteWindowDays}
            onMinuteWindowDaysChange={setMinuteWindowDays}
          />
          <section className="flex flex-col gap-3" aria-labelledby="lifetime-emotion-heading">
            <h2 id="lifetime-emotion-heading" className="text-2xl font-light">Percentage Of Emotions Over Server Life</h2>
            {lifetimeRollups.data ? <EmotionStatCards rows={lifetimeRollups.data} /> : lifetimeRollups.loading ? <EmotionStatCardsSkeleton /> : null}
          </section>
        </>
      )}
    </div>
  )
}
