import React, { useState, useRef, useEffect, useCallback } from 'react'
import YouTube from 'react-youtube'

const SERVING_URL = import.meta.env.VITE_SERVING_URL || 'http://localhost:8000'
const EVENT_URL   = import.meta.env.VITE_EVENT_URL   || 'http://localhost:8010'
const PAGE_SIZE   = 20   // cards revealed per scroll step
const FETCH_N     = 80   // total candidates fetched upfront (4 pages of buffer)

function fmt(x, d = 3) {
  if (x == null) return '—'
  return typeof x === 'number' ? x.toFixed(d) : String(x)
}
function fmtMs(x) { return x == null ? '—' : `${x.toFixed(0)}ms` }
function fmtDuration(sec) {
  if (!sec) return ''
  const h = Math.floor(sec / 3600)
  const m = Math.floor((sec % 3600) / 60)
  const s = sec % 60
  if (h > 0) return `${h}:${String(m).padStart(2,'0')}:${String(s).padStart(2,'0')}`
  return `${m}:${String(s).padStart(2,'0')}`
}

export default function App() {
  const [inputId,      setInputId]      = useState('u_000042')
  const [userId,       setUserId]       = useState('u_000042')
  const [recs,         setRecs]         = useState(null)
  const [loading,      setLoading]      = useState(false)
  const [error,        setError]        = useState(null)
  const [watchingIdx,  setWatchingIdx]  = useState(null)
  const [displayCount, setDisplayCount] = useState(PAGE_SIZE)
  const [eventLog,     setEventLog]     = useState([])

  const playerRef   = useRef(null)
  const watchTimer  = useRef(null)
  const sentinelRef = useRef(null)

  // ── fetch ──────────────────────────────────────────────────────────────────
  const fetchRecs = useCallback(async (uid) => {
    setLoading(true)
    setError(null)
    try {
      const res = await fetch(`${SERVING_URL}/recommend`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ user_id: uid, request_id: crypto.randomUUID(), n: FETCH_N }),
      })
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      setRecs(await res.json())
      setDisplayCount(PAGE_SIZE)
      setWatchingIdx(null)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { fetchRecs(userId) }, [])

  const handleGo = () => { setUserId(inputId); fetchRecs(inputId) }

  // Re-fetch when returning from watch view so session changes in Redis are reflected
  const handleBack = useCallback(() => {
    setWatchingIdx(null)
    fetchRecs(userId)
  }, [userId, fetchRecs])

  // Generate a random user_id from the synthetic user pool (u_000000–u_000999)
  const handleGenerate = useCallback(() => {
    const id = `u_${String(Math.floor(Math.random() * 1000)).padStart(6, '0')}`
    setInputId(id)
    setUserId(id)
    fetchRecs(id)
  }, [fetchRecs])

  // ── infinite scroll ────────────────────────────────────────────────────────
  // The sentinel sits just below the last rendered card. When it enters the
  // viewport (+ 300 px lookahead), reveal the next PAGE_SIZE items from the
  // already-fetched recs.items buffer.
  useEffect(() => {
    const el = sentinelRef.current
    if (!el) return
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting && recs) {
          setDisplayCount(c => Math.min(c + PAGE_SIZE, recs.items.length))
        }
      },
      { rootMargin: '300px' }
    )
    observer.observe(el)
    return () => observer.disconnect()
  }, [recs])

  // ── events ─────────────────────────────────────────────────────────────────
  const sendEvent = useCallback(async (path, payload) => {
    try {
      await fetch(`${EVENT_URL}/events/${path}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
    } catch {}
  }, [])

  const log = (type, data) =>
    setEventLog(l => [{ type, ts: new Date(), ...data }, ...l.slice(0, 49)])

  const handleSelect = (idx) => {
    if (!recs) return
    setWatchingIdx(idx)
    const item = recs.items[idx]
    sendEvent('click', {
      user_id: userId, request_id: recs.request_id,
      video_id: item.video_id, position: idx,
      experiment_arm: recs.experiment_arm,
    })
    log('click', { video_id: item.video_id, position: idx })
  }

  // ── watch heartbeat (10 s) ─────────────────────────────────────────────────
  useEffect(() => {
    watchTimer.current = setInterval(() => {
      if (watchingIdx === null || !recs) return
      const item   = recs.items[watchingIdx]
      const player = playerRef.current?.getInternalPlayer?.()
      if (!player || !item) return
      try {
        if (player.getPlayerState?.() !== 1) return
        const current    = player.getCurrentTime?.() || 0
        const completion = item.duration_sec ? Math.min(current / item.duration_sec, 1) : 0
        sendEvent('watch', {
          user_id: userId, request_id: recs.request_id,
          video_id: item.video_id, watch_seconds: current,
          completion_pct: completion, experiment_arm: recs.experiment_arm,
        })
        log('watch', { video_id: item.video_id, watch: current.toFixed(1), pct: (completion * 100).toFixed(0) + '%' })
      } catch {}
    }, 10000)
    return () => clearInterval(watchTimer.current)
  }, [recs, watchingIdx, userId, sendEvent])

  // ── navbar ─────────────────────────────────────────────────────────────────
  const t = recs?.timing_ms
  const nav = (
    <nav className="navbar">
      <span
        className="logo"
        onClick={watchingIdx !== null ? handleBack : undefined}
        style={{ cursor: watchingIdx !== null ? 'pointer' : 'default' }}
      >
        iTube
      </span>
      <div className="nav-search">
        <input
          type="text"
          value={inputId}
          placeholder="user_id"
          onChange={e => setInputId(e.target.value)}
          onKeyDown={e => e.key === 'Enter' && handleGo()}
        />
        <button className="nav-btn" onClick={handleGenerate} disabled={loading}>
          {loading ? '…' : 'Generate'}
        </button>
      </div>
      {error && <span className="nav-error">{error}</span>}
      {t && (
        <span className="nav-timings">
          retrieval {fmtMs(t.retrieval_ms)} · L1 {fmtMs(t.l1_ms)} · L2 {fmtMs(t.l2_ms)}
          {' · '}
          <span className={`arm-pill ${recs.experiment_arm}`}>{recs.experiment_arm}</span>
        </span>
      )}
    </nav>
  )

  // ── home: video grid ───────────────────────────────────────────────────────
  if (watchingIdx === null) {
    const visible = recs?.items?.slice(0, displayCount) ?? []
    const hasMore = recs && displayCount < recs.items.length

    return (
      <div className="app">
        {nav}
        {loading && <div className="progress-bar" />}
        <div className="home-grid">
          {visible.map((item, i) => (
            <div key={item.video_id} className="video-card" onClick={() => handleSelect(i)}>
              <div className="card-thumb">
                <img
                  src={`https://img.youtube.com/vi/${item.video_id}/mqdefault.jpg`}
                  alt=""
                  loading="lazy"
                />
                {item.duration_sec > 0 && (
                  <span className="duration-badge">{fmtDuration(item.duration_sec)}</span>
                )}
              </div>
              <div className="card-body">
                <p className="card-title">{item.title}</p>
                <p className="card-channel">{item.channel_title}</p>
                <p className="card-stats">
                  <span className="stat-hi">L2 {fmt(item.l2_score)}</span>
                  <span>p_click {fmt(item.p_click)}</span>
                </p>
              </div>
            </div>
          ))}
        </div>

        <div ref={sentinelRef} className="scroll-sentinel" />

        {hasMore && (
          <div className="loading-more"><span className="spinner" /></div>
        )}
      </div>
    )
  }

  // ── watch view ─────────────────────────────────────────────────────────────
  const active = recs.items[watchingIdx]
  return (
    <div className="app">
      {nav}
      <div className="watch-layout">

        <div className="watch-main">
          <div className="player-wrap">
            <YouTube
              ref={playerRef}
              videoId={active.video_id}
              className="yt-player"
              opts={{ width: '100%', height: '100%', playerVars: { autoplay: 1, modestbranding: 1 } }}
            />
          </div>

          <div className="watch-meta">
            <h1 className="watch-title">{active.title}</h1>
            <p  className="watch-channel">{active.channel_title}</p>
            <div className="score-pills">
              {[
                ['L2',        fmt(active.l2_score)],
                ['P(click)',  fmt(active.p_click)],
                ['P(like)',   fmt(active.p_like)],
                ['L1',        fmt(active.l1_score)],
                ['retrieval', fmt(active.retrieval_score)],
              ].map(([k, v]) => (
                <div key={k} className="score-pill">
                  <span className="key">{k}</span><span className="val">{v}</span>
                </div>
              ))}
            </div>
          </div>

          {eventLog.length > 0 && (
            <div className="event-log">
              {eventLog.slice(0, 6).map((ev, i) => (
                <div key={i} className="ev-row">
                  <span className="ts">{ev.ts.toLocaleTimeString().slice(0, 8)}</span>
                  <span className={`ev-type ev-${ev.type}`}>{ev.type.toUpperCase()}</span>
                  <span className="ev-id">{ev.video_id}</span>
                  {ev.watch && <span className="ev-extra">{ev.watch}s · {ev.pct}</span>}
                </div>
              ))}
            </div>
          )}
        </div>

        <aside className="watch-sidebar">
          <p className="sidebar-hd">Up next</p>
          {recs.items.map((item, i) => (
            <div
              key={item.video_id}
              className={`sidebar-card${i === watchingIdx ? ' active' : ''}`}
              onClick={() => handleSelect(i)}
            >
              <div className="sidebar-thumb">
                <img
                  src={`https://img.youtube.com/vi/${item.video_id}/mqdefault.jpg`}
                  alt=""
                  loading="lazy"
                />
                {item.duration_sec > 0 && (
                  <span className="duration-badge">{fmtDuration(item.duration_sec)}</span>
                )}
              </div>
              <div className="sidebar-info">
                <p className="card-title">{item.title}</p>
                <p className="card-channel">{item.channel_title}</p>
                <p className="card-stats">
                  <span className="stat-hi">L2 {fmt(item.l2_score)}</span>
                  <span>p_c {fmt(item.p_click)}</span>
                </p>
              </div>
            </div>
          ))}
        </aside>

      </div>
    </div>
  )
}
