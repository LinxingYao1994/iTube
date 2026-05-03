import React, { useState, useRef, useEffect, useCallback } from 'react'
import YouTube from 'react-youtube'

const SERVING_URL = import.meta.env.VITE_SERVING_URL || 'http://localhost:8000'
const EVENT_URL = import.meta.env.VITE_EVENT_URL || 'http://localhost:8010'

function fmt(x, digits = 3) {
  if (x === undefined || x === null) return '—'
  if (typeof x !== 'number') return String(x)
  return x.toFixed(digits)
}

function fmtMs(x) {
  return x === undefined ? '—' : `${x.toFixed(1)}ms`
}

export default function App() {
  const [userId, setUserId] = useState('u_000042')
  const [recs, setRecs] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [activeIdx, setActiveIdx] = useState(0)
  const [eventLog, setEventLog] = useState([])
  const playerRef = useRef(null)
  const watchTimerRef = useRef(null)
  const watchStateRef = useRef({ video_id: null, started_at: null, accumulated: 0 })

  const fetchRecs = async () => {
    setLoading(true)
    setError(null)
    try {
      const requestId = crypto.randomUUID()
      const res = await fetch(`${SERVING_URL}/recommend`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ user_id: userId, request_id: requestId, n: 20 }),
      })
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      const data = await res.json()
      setRecs(data)
      setActiveIdx(0)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  const logEvent = (type, data) => {
    setEventLog((log) => [
      { type, ts: new Date(), ...data },
      ...log.slice(0, 49),
    ])
  }

  const sendEvent = useCallback(async (path, payload) => {
    try {
      await fetch(`${EVENT_URL}/events/${path}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
    } catch (e) {
      console.error('event send failed', e)
    }
  }, [])

  // Click event: emitted when user picks a candidate from the right panel
  const handleClick = (idx) => {
    setActiveIdx(idx)
    if (!recs) return
    const item = recs.items[idx]
    const payload = {
      user_id: userId,
      request_id: recs.request_id,
      video_id: item.video_id,
      position: idx,
      experiment_arm: recs.experiment_arm,
    }
    sendEvent('click', payload)
    logEvent('click', { video_id: item.video_id, position: idx })
    // Reset watch tracking
    watchStateRef.current = {
      video_id: item.video_id,
      started_at: Date.now(),
      accumulated: 0,
      duration: item.duration_sec || 0,
    }
  }

  // Watch heartbeat — every 10s while playing, emit a watch event with cumulative seconds
  useEffect(() => {
    watchTimerRef.current = setInterval(() => {
      const state = watchStateRef.current
      const player = playerRef.current?.getInternalPlayer?.()
      if (!player || !state.video_id) return
      try {
        const playerState = player.getPlayerState?.()  // 1=playing
        if (playerState !== 1) return
        const current = player.getCurrentTime?.() || 0
        if (!recs) return
        const item = recs.items[activeIdx]
        if (!item) return
        const completion = state.duration > 0 ? Math.min(current / state.duration, 1.0) : 0
        sendEvent('watch', {
          user_id: userId,
          request_id: recs.request_id,
          video_id: item.video_id,
          watch_seconds: current,
          completion_pct: completion,
          experiment_arm: recs.experiment_arm,
        })
        logEvent('watch', {
          video_id: item.video_id,
          watch: current.toFixed(1),
          pct: (completion * 100).toFixed(0) + '%',
        })
      } catch (e) {
        // player not ready
      }
    }, 10000)
    return () => clearInterval(watchTimerRef.current)
  }, [recs, activeIdx, userId, sendEvent])

  const activeItem = recs?.items?.[activeIdx]

  return (
    <div className="app">
      {/* LEFT PANEL — controls + timing */}
      <div className="panel">
        <div className="panel-header">vidrec</div>
        <div className="panel-sub">recommendation pipeline · debug</div>

        <label>user_id</label>
        <input
          type="text"
          value={userId}
          onChange={(e) => setUserId(e.target.value)}
          placeholder="u_000042"
        />

        <button onClick={fetchRecs} disabled={loading}>
          {loading ? 'fetching...' : 'fetch recommendations'}
        </button>

        {error && <div style={{ color: 'var(--warn)', marginTop: 12, fontSize: 11 }}>error: {error}</div>}

        <div className="section-divider" />

        <div style={{ fontSize: 11, color: 'var(--text-dim)', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: 12 }}>
          stage timings
        </div>
        {recs ? (
          <div className="timing-grid">
            <span className="label">retrieval (FAISS)</span>
            <span className="value">{fmtMs(recs.timing_ms?.retrieval_ms)}</span>
            <span className="label">L1 (distill MLP)</span>
            <span className="value">{fmtMs(recs.timing_ms?.l1_ms)}</span>
            <span className="label">L2 (DLRM+PLE)</span>
            <span className="value">{fmtMs(recs.timing_ms?.l2_ms)}</span>
            <span className="label">total</span>
            <span className="value">
              {fmtMs(
                (recs.timing_ms?.retrieval_ms || 0) +
                (recs.timing_ms?.l1_ms || 0) +
                (recs.timing_ms?.l2_ms || 0)
              )}
            </span>
          </div>
        ) : (
          <div style={{ color: 'var(--text-faint)', fontSize: 11 }}>no request yet</div>
        )}

        {recs && (
          <>
            <div className="section-divider" />
            <div style={{ fontSize: 11, color: 'var(--text-dim)', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: 12 }}>
              experiment
            </div>
            <div className="kv">
              <span className="k">request_id</span>
              <span className="v">{recs.request_id?.slice(0, 13)}…</span>
              <span className="k">arm</span>
              <span className="v">
                <span className={`arm-badge ${recs.experiment_arm}`}>{recs.experiment_arm}</span>
              </span>
              <span className="k">funnel</span>
              <span className="v">1000 → 200 → 20</span>
            </div>
          </>
        )}

        {eventLog.length > 0 && (
          <>
            <div className="section-divider" />
            <div style={{ fontSize: 11, color: 'var(--text-dim)', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: 8 }}>
              event stream
            </div>
            <div className="event-log">
              {eventLog.map((ev, i) => (
                <div className="row" key={i}>
                  <span className="ts">{ev.ts.toLocaleTimeString().slice(0, 8)}</span>
                  <span className={`type-${ev.type}`}>{ev.type.toUpperCase()}</span>
                  <span> {ev.video_id?.slice(0, 11)}</span>
                  {ev.position !== undefined && <span> @{ev.position}</span>}
                  {ev.watch && <span> {ev.watch}s</span>}
                  {ev.pct && <span> {ev.pct}</span>}
                </div>
              ))}
            </div>
          </>
        )}
      </div>

      {/* CENTER — player */}
      <div className="panel">
        {activeItem ? (
          <>
            <div className="player-wrap">
              <YouTube
                ref={playerRef}
                videoId={activeItem.video_id}
                className="yt-player"
                opts={{
                  width: '100%',
                  height: '100%',
                  playerVars: { autoplay: 0, modestbranding: 1 },
                }}
              />
            </div>
            <div className="now-playing">
              <div className="title">{activeItem.title}</div>
              <div className="channel">{activeItem.channel_title}</div>
              <div className="score-pills">
                <div className="score-pill">
                  <span className="key">L2</span><span className="val">{fmt(activeItem.l2_score)}</span>
                </div>
                <div className="score-pill">
                  <span className="key">P(click)</span><span className="val">{fmt(activeItem.p_click)}</span>
                </div>
                <div className="score-pill">
                  <span className="key">E[watch_s]</span><span className="val">{fmt(activeItem.e_watch, 1)}</span>
                </div>
                <div className="score-pill">
                  <span className="key">P(like)</span><span className="val">{fmt(activeItem.p_like)}</span>
                </div>
                <div className="score-pill">
                  <span className="key">L1</span><span className="val">{fmt(activeItem.l1_score)}</span>
                </div>
                <div className="score-pill">
                  <span className="key">retrieval</span><span className="val">{fmt(activeItem.retrieval_score)}</span>
                </div>
              </div>
            </div>
          </>
        ) : (
          <div className="empty-state">
            Enter a user_id and click <em>fetch recommendations</em> to start.
          </div>
        )}
      </div>

      {/* RIGHT — candidate list */}
      <div className="panel">
        <div className="panel-header">candidates</div>
        <div className="panel-sub">{recs?.items?.length || 0} after L2</div>
        {recs?.items?.length ? (
          <div className="candidate-list">
            {recs.items.map((item, i) => (
              <div
                key={item.video_id}
                className={`candidate ${i === activeIdx ? 'active' : ''}`}
                onClick={() => handleClick(i)}
              >
                <div className="rank">{String(i).padStart(2, '0')}</div>
                <img
                  className="thumb"
                  src={`https://img.youtube.com/vi/${item.video_id}/mqdefault.jpg`}
                  alt=""
                  loading="lazy"
                />
                <div className="meta">
                  <div className="title">{item.title}</div>
                  <div className="channel">{item.channel_title}</div>
                  <div className="scores">
                    <span className="l2">L2 {fmt(item.l2_score)}</span>
                    <span>p_c {fmt(item.p_click)}</span>
                    <span>w {fmt(item.e_watch, 1)}s</span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="empty-state">no candidates yet</div>
        )}
      </div>
    </div>
  )
}
