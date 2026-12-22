#!/usr/bin/env node
/**
 * Reproducible high-DPI README screenshots for the Rooster Physiology &
 * Schedule Panel (Issue #32, Slice 2).
 *
 * Zero new npm dependencies: the script drives the locally installed
 * Microsoft Edge / Google Chrome over the native DevTools Protocol using
 * Node's built-in fetch + WebSocket (Node >= 22).
 *
 * What it does:
 *  1. serves the already-built `dist/` on a random idle port (clean shutdown
 *     afterwards, no orphan processes);
 *  2. launches a headless browser with `deviceScaleFactor: 2` and a 1440 px
 *     desktop viewport;
 *  3. hard-fails on ANY `console.error` or `pageerror`;
 *  4. waits for the snapshot data and all five track SVGs, locks the
 *     cross-track crosshair on a deterministic lattice point, then runs a
 *     programmatic text-bounds spot check (no clipped or overlapping text
 *     inside the track SVGs, no horizontal card overflow);
 *  5. writes two English showcase screenshots into `docs/assets/`:
 *       - physiology-panel-5-tracks.png   (Eva D · Vanilla LLM vs
 *         Instinctive Sleeper · Effective view · Realized Sensitivity
 *         overlay · 144 h Tail · synchronized crosshair + readout bar)
 *       - physiology-panel-diagnostics.png (Eva A failing sample · Raw plan
 *         view · FAIL block badges + 2-column diagnostic cards + insight box)
 *
 * Usage:  pnpm build && pnpm capture:screenshots
 * (from web/physiology-panel/)
 */
import { spawn } from 'node:child_process'
import { execSync } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, writeFileSync, mkdtempSync, rmSync } from 'node:fs'
import { createServer } from 'node:http'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { tmpdir } from 'node:os'

const __dirname = dirname(fileURLToPath(import.meta.url))
const PANEL_ROOT = resolve(__dirname, '..')
const DIST = join(PANEL_ROOT, 'dist')
const ASSETS = resolve(PANEL_ROOT, '..', '..', 'docs', 'assets')

const WIDTH = 1440
const HEIGHT = 1000
const DEVICE_SCALE_FACTOR = 2

// Shared track geometry — the SAME single source the panel imports
// (src/track-geometry.json), so the capture script can never drift from the
// app's layout constants (R1: no duplicated hardcoded constants).
const GEOMETRY = JSON.parse(readFileSync(join(PANEL_ROOT, 'src', 'track-geometry.json'), 'utf8'))
const LABEL_W = GEOMETRY.labelWidth
const PLOT_W = GEOMETRY.plotWidth
const TRACK_WIDTH = LABEL_W + PLOT_W
const AXIS_STRIP_H = GEOMETRY.axisStripHeight

// ---------------------------------------------------------------- browser probe
function findBrowser() {
  const candidates = [
    process.env.ROOSTER_CAPTURE_BROWSER,
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
    join(process.env.LOCALAPPDATA ?? '', 'Google/Chrome/Application/chrome.exe'),
  ].filter(Boolean)
  for (const candidate of candidates) {
    if (existsSync(candidate)) {
      return candidate
    }
  }
  return null
}

// ---------------------------------------------------------------- static server
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.map': 'application/json',
  '.txt': 'text/plain; charset=utf-8',
}

function serveDist() {
  return new Promise((resolvePromise, reject) => {
    const server = createServer((request, response) => {
      const url = new URL(request.url, 'http://localhost')
      let filePath = join(DIST, decodeURIComponent(url.pathname))
      if (filePath.endsWith('/') || !existsSync(filePath) || filePath === DIST) {
        filePath = join(DIST, 'index.html')
      }
      if (url.pathname === '/favicon.ico') {
        response.writeHead(204)
        response.end()
        return
      }
      try {
        const body = readFileSync(filePath)
        response.writeHead(200, {
          'content-type': MIME[filePath.slice(filePath.lastIndexOf('.'))] ?? 'application/octet-stream',
        })
        response.end(body)
      } catch {
        response.writeHead(404)
        response.end('not found')
      }
    })
    server.on('error', reject)
    // port 0 → random idle port
    server.listen(0, '127.0.0.1', () => resolvePromise(server))
  })
}

// ---------------------------------------------------------------- CDP over native WebSocket
class Cdp {
  constructor(ws) {
    this.ws = ws
    this.nextId = 1
    this.pending = new Map()
    this.listeners = new Set()
    ws.addEventListener('message', (event) => {
      const message = JSON.parse(event.data)
      if (message.id !== undefined && this.pending.has(message.id)) {
        const { resolvePromise, reject } = this.pending.get(message.id)
        this.pending.delete(message.id)
        if (message.error) {
          reject(new Error(`${message.error.message} (${message.error.data ?? ''})`))
        } else {
          resolvePromise(message.result)
        }
      } else if (message.method) {
        for (const listener of this.listeners) {
          listener(message)
        }
      }
    })
  }

  send(method, params = {}) {
    const id = this.nextId++
    return new Promise((resolvePromise, reject) => {
      this.pending.set(id, { resolvePromise, reject })
      this.ws.send(JSON.stringify({ id, method, params }))
    })
  }

  on(listener) {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  close() {
    this.ws.close()
  }
}

function waitForWsEndpoint(child, timeoutMs = 30000) {
  return new Promise((resolvePromise, reject) => {
    let buffered = ''
    const timer = setTimeout(() => reject(new Error('browser did not expose a DevTools endpoint in time')), timeoutMs)
    const onData = (chunk) => {
      buffered += chunk.toString()
      const match = /DevTools listening on (ws:\/\/\S+)/.exec(buffered)
      if (match) {
        clearTimeout(timer)
        resolvePromise(match[1])
      }
    }
    child.stderr.on('data', onData)
    child.on('exit', (code) => {
      clearTimeout(timer)
      reject(new Error(`browser exited early with code ${code}: ${buffered.slice(-400)}`))
    })
  })
}

async function evalJson(cdp, expression) {
  const result = await cdp.send('Runtime.evaluate', {
    expression,
    returnByValue: true,
    awaitPromise: true,
  })
  if (result.exceptionDetails) {
    throw new Error(`evaluate failed: ${result.exceptionDetails.text}`)
  }
  return result.result.value
}

const sleep = (ms) => new Promise((resolvePromise) => setTimeout(resolvePromise, ms))

// ---------------------------------------------------------------- main
async function main() {
  if (typeof WebSocket !== 'function' || typeof fetch !== 'function') {
    throw new Error('Node >= 22 (native WebSocket + fetch) is required')
  }
  if (!existsSync(join(DIST, 'index.html'))) {
    throw new Error('dist/index.html not found — run `pnpm build` first')
  }
  if (!existsSync(join(DIST, 'data', 'panel-data.json'))) {
    throw new Error('dist/data/panel-data.json not found — run `pnpm build` first')
  }

  const browserPath = findBrowser()
  if (!browserPath) {
    throw new Error('no Edge/Chrome found; set ROOSTER_CAPTURE_BROWSER to the browser executable')
  }
  console.log(`[capture] browser: ${browserPath}`)

  const server = await serveDist()
  const { port } = server.address()
  const panelUrl = `http://127.0.0.1:${port}/index.html`
  console.log(`[capture] serving dist/ on ${panelUrl}`)

  const userDir = mkdtempSync(join(tmpdir(), 'rooster-panel-capture-'))
  const child = spawn(browserPath, [
    '--headless=new',
    '--disable-gpu',
    '--hide-scrollbars',
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-extensions',
    `--remote-debugging-port=0`,
    `--user-data-dir=${userDir}`,
    'about:blank',
  ], { stdio: ['ignore', 'pipe', 'pipe'] })

  let consoleErrors = []
  let pageErrors = []
  let cdpRef = null
  try {
    const wsUrl = await waitForWsEndpoint(child)
    const targets = await (await fetch(wsUrl.replace('ws://', 'http://').replace(/\/devtools\/browser\/\S+$/, '/json/list'))).json()
    const page = targets.find((target) => target.type === 'page')
    if (!page) {
      throw new Error('no page target found')
    }
    const ws = new WebSocket(page.webSocketDebuggerUrl)
    await new Promise((resolvePromise, reject) => {
      ws.addEventListener('open', resolvePromise)
      ws.addEventListener('error', () => reject(new Error('websocket failed')))
    })
    const cdp = new Cdp(ws)
    cdpRef = cdp
    cdp.on((message) => {
      if (message.method === 'Runtime.consoleAPICalled'
        && message.params.type === 'error') {
        consoleErrors.push(message.params.args.map((arg) => arg.value ?? arg.description ?? '').join(' '))
      }
      if (message.method === 'Runtime.exceptionThrown') {
        const detail = message.params.exceptionDetails
        pageErrors.push(detail.exception?.description ?? detail.text ?? 'pageerror')
      }
      if (message.method === 'Log.entryAdded' && message.params.entry.level === 'error') {
        consoleErrors.push(`log: ${message.params.entry.text}`)
      }
    })

    await cdp.send('Page.enable')
    await cdp.send('Runtime.enable')
    await cdp.send('Log.enable')
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: WIDTH,
      height: HEIGHT,
      deviceScaleFactor: DEVICE_SCALE_FACTOR,
      mobile: false,
    })

    await cdp.send('Page.navigate', { url: panelUrl })
    await new Promise((resolvePromise, reject) => {
      const off = cdp.on((message) => {
        if (message.method === 'Page.loadEventFired') {
          off()
          resolvePromise()
        }
      })
      setTimeout(() => { off(); reject(new Error('page load timed out')) }, 30000)
    })

    // wait for the snapshot data + all five track SVGs (fail on load error)
    const readyExpression = `(() => ({
      ready: !!document.querySelector('[data-testid="track5-svg"]')
        && !document.querySelector('[data-testid="panel-root"] .panel-loading')
        && !document.querySelector('[data-testid="panel-root"] .panel-error'),
      tracks: document.querySelectorAll('svg[data-testid$="-svg"]').length,
    }))()`
    let state = { ready: false, tracks: 0 }
    for (let attempt = 0; attempt < 80 && !state.ready; attempt++) {
      await sleep(250)
      state = await evalJson(cdp, readyExpression)
    }
    if (!state.ready) {
      throw new Error(`panel did not render all five tracks (tracks=${state.tracks})`)
    }
    await sleep(500)
    console.log(`[capture] panel ready with ${state.tracks} track SVGs`)

    // R1 Spec B3: in capture mode the sticky bottom readout bar must render
    // in normal flow (directly below the five tracks, zero occlusion).
    // Interactive browsing keeps the sticky convenience; only the screenshot
    // session un-sticks it.
    await evalJson(cdp, `(() => {
      const style = document.createElement('style');
      style.setAttribute('data-capture-unstick', '');
      style.textContent = '.readout { position: static !important; bottom: auto !important; box-shadow: none !important; }';
      document.head.appendChild(style);
      return !!document.querySelector('style[data-capture-unstick]');
    })()`)

    // Shared-geometry sanity: the page's viewBox width must equal the
    // constants this script derived from track-geometry.json.
    const viewBoxWidth = await evalJson(cdp,
      `document.querySelector('[data-testid="track2-svg"]').viewBox.baseVal.width`)
    if (viewBoxWidth !== TRACK_WIDTH) {
      throw new Error(`layout drift: track svg viewBox width ${viewBoxWidth} != ${TRACK_WIDTH}`)
    }

    // ---- Shot 1: Eva D · Vanilla LLM vs Instinctive Sleeper · Effective ·
    // Realized overlay · 144 h Tail · synchronized crosshair locked on the
    // off-duty waking point at offset +40 h (Eva D: the Vanilla LLM plan
    // leaves Eva awake at P(t) ≈ 393 ms — above the 340 ms line — while the
    // Instinctive Sleeper baseline is asleep).
    await evalJson(cdp, `(() => {
      const pill = document.querySelector('[data-testid="scenario-pill-3"]');
      pill && pill.click();
      const realized = document.querySelector('[data-testid="realized-toggle"]');
      realized && !realized.disabled && realized.click();
      const tail = document.querySelector('[data-testid="tail-toggle"]');
      tail && tail.click();
      return true;
    })()`)
    await sleep(400)
    // Lock the crosshair with real pointer events at the exact lattice point
    // +40 h (index 352 on the tail-ON domain [-48, +144]). MouseEvent
    // coordinates are integer-truncated by the browser, so aim at the CENTER
    // of the target lattice pixel interval and verify the round-trip index
    // inside the page BEFORE dispatching (R1 Standards S3).
    const TARGET_OFFSET_H = 40
    const lock = await evalJson(cdp, `(() => {
      const svg = document.querySelector('[data-testid="track2-svg"]');
      const rect = svg.getBoundingClientRect();
      const ratio = rect.width > 0 ? ${TRACK_WIDTH} / rect.width : 1;
      const domainStart = -48, domainEnd = 144; // tail is ON
      const pxPerHour = ${PLOT_W} / (domainEnd - domainStart);
      const stepH = 0.25;
      const targetIndex = Math.round(((${TARGET_OFFSET_H}) - domainStart) / stepH);
      // pixel-interval center of the target lattice point, snapped to an
      // integer clientX that provably maps back to targetIndex
      const xOf = (h) => rect.left + ((${LABEL_W}) + (h - domainStart) * pxPerHour) / ratio;
      let clientX = Math.round((xOf(${TARGET_OFFSET_H} - stepH / 2) + xOf(${TARGET_OFFSET_H} + stepH / 2)) / 2);
      // mirror of the app's pointer→index math: offset = domainStart +
      // (svgX − LABEL_W)/pxPerHour, index = (offset − domainStart)/stepH
      const roundTripIndex = (cx) => Math.round((((cx - rect.left) * ratio) - ${LABEL_W}) / pxPerHour / stepH);
      for (let nudge = 0; Math.abs(roundTripIndex(clientX) - targetIndex) !== 0 && nudge < 4; nudge++) {
        clientX += roundTripIndex(clientX) < targetIndex ? 1 : -1;
      }
      if (roundTripIndex(clientX) !== targetIndex) {
        return { ok: false, targetIndex, got: roundTripIndex(clientX) };
      }
      const clientY = rect.top + rect.height / 2;
      const opts = { clientX, clientY, bubbles: true, cancelable: true, pointerId: 1, pointerType: 'mouse', isPrimary: true };
      svg.dispatchEvent(new PointerEvent('pointermove', opts));
      svg.dispatchEvent(new MouseEvent('click', opts));
      return { ok: true, targetIndex, clientX };
    })()`)
    if (!lock || lock.ok !== true) {
      throw new Error(`crosshair lock failed: aimed at index ${lock?.targetIndex}, round-trip resolved ${lock?.got}`)
    }
    await sleep(300)

    // R1 Standards S3 hard assertion: the locked instant must be exactly
    // Eva D Reference Time + 40 h in the Home frame (matches the README
    // Figure 1 caption word for word).
    const readout1 = await evalJson(cdp, `document.querySelector('[data-testid="readout-time"]').textContent`)
    const expectedStamp = '11-21 11:00 UTC+08:00'
    if (!readout1.includes(expectedStamp)) {
      throw new Error(`crosshair lock drifted: readout "${readout1}" does not contain "${expectedStamp}" (+40 h)`)
    }
    console.log(`[capture] crosshair locked exactly at +40 h, readout: ${readout1}`)

    // programmatic text-bounds spot check (no clipping / overlap)
    const check = await evalJson(cdp, `(() => {
      const problems = [];
      const svgs = [...document.querySelectorAll('svg[data-testid$="-svg"]')];
      for (const svg of svgs) {
        const sr = svg.getBoundingClientRect();
        const boxes = [...svg.querySelectorAll('text')]
          .map((t) => ({ t, r: t.getBoundingClientRect(), s: (t.textContent || '').trim() }))
          .filter((b) => b.r.width > 0 || b.r.height > 0);
        for (const b of boxes) {
          if (b.r.left < sr.left - 0.5 || b.r.right > sr.right + 0.5
            || b.r.top < sr.top - 0.5 || b.r.bottom > sr.bottom + 0.5) {
            problems.push(svg.getAttribute('data-testid') + ': clipped text "' + b.s + '"');
          }
        }
        for (let i = 0; i < boxes.length; i++) {
          for (let j = i + 1; j < boxes.length; j++) {
            const a = boxes[i].r, c = boxes[j].r;
            const ox = Math.min(a.right, c.right) - Math.max(a.left, c.left);
            const oy = Math.min(a.bottom, c.bottom) - Math.max(a.top, c.top);
            if (ox > 2 && oy > 2) {
              problems.push(svg.getAttribute('data-testid') + ': overlapping text "' + boxes[i].s + '" vs "' + boxes[j].s + '"');
            }
          }
        }
      }
      document.querySelectorAll('.card').forEach((card) => {
        if (card.scrollWidth > card.clientWidth + 1) {
          problems.push('h-overflow: ' + (card.getAttribute('data-testid') ?? card.className));
        }
      });
      // R1 Spec B3: the readout bar must render in normal flow in capture
      // mode — zero intersection with every track SVG and every other card.
      const readout = document.querySelector('[data-testid="readout-bar"]');
      if (readout) {
        if (getComputedStyle(readout).position !== 'static') {
          problems.push('readout-bar: position is ' + getComputedStyle(readout).position + ' in capture mode');
        }
        const rr = readout.getBoundingClientRect();
        document.querySelectorAll('svg[data-testid$="-svg"]').forEach((svg) => {
          const sr = svg.getBoundingClientRect();
          const ox = Math.min(rr.right, sr.right) - Math.max(rr.left, sr.left);
          const oy = Math.min(rr.bottom, sr.bottom) - Math.max(rr.top, sr.top);
          if (ox > 0 && oy > 0) {
            problems.push('readout-bar occludes ' + svg.getAttribute('data-testid'));
          }
        });
        document.querySelectorAll('[data-testid="diagnostic-cards"], [data-testid^="track"] h2')
          .forEach((el) => {
            const er = el.getBoundingClientRect();
            const ox = Math.min(rr.right, er.right) - Math.max(rr.left, er.left);
            const oy = Math.min(rr.bottom, er.bottom) - Math.max(rr.top, er.top);
            if (ox > 0 && oy > 0) {
              problems.push('readout-bar occludes ' + (el.getAttribute('data-testid') ?? el.tagName));
            }
          });
      }
      // R1 Spec B1: every rendered curve <path> must live strictly inside
      // its track's plot area (viewBox units) — raw data units on any path
      // (curves drawn off-band / off-canvas) fail the capture.
      const pathCount = { total: 0 };
      svgs.forEach((svg) => {
        const sr = svg.getBoundingClientRect();
        if (sr.width <= 0) return;
        const toVb = (v) => (v - sr.left) * (${TRACK_WIDTH} / sr.width);
        const vbHeight = svg.viewBox.baseVal.height;
        const plotBottom = vbHeight - ${AXIS_STRIP_H};
        svg.querySelectorAll('path').forEach((p) => {
          if (!p.getAttribute('d')) return;
          pathCount.total++;
          const pr = p.getBoundingClientRect();
          const left = toVb(pr.left), right = toVb(pr.right);
          const top = (pr.top - sr.top) * (${TRACK_WIDTH} / sr.width);
          const bottom = (pr.bottom - sr.top) * (${TRACK_WIDTH} / sr.width);
          if (left < ${LABEL_W} - 2 || right > ${TRACK_WIDTH} + 2
            || top < -1 || bottom > plotBottom + 1) {
            problems.push(svg.getAttribute('data-testid') + ': path out of band (vb ' +
              [left, top, right, bottom].map((v) => v.toFixed(1)).join(', ') +
              ', plotBottom=' + plotBottom.toFixed(1) + ')');
          }
        });
      });
      return JSON.stringify({ problems, svgCount: svgs.length, pathCount: pathCount.total });
    })()`)
    const checkResult = JSON.parse(check)
    if (checkResult.problems.length > 0) {
      throw new Error(`text layout check failed:\n  - ${checkResult.problems.join('\n  - ')}`)
    }
    if (checkResult.pathCount < 10) {
      throw new Error(`path-in-band check found only ${checkResult.pathCount} paths — curves missing`)
    }
    console.log(`[capture] layout check clean across ${checkResult.svgCount} track SVGs, ${checkResult.pathCount} curve paths all in-band`)

    mkdirSync(ASSETS, { recursive: true })
    const shot1 = await cdp.send('Page.captureScreenshot', {
      format: 'png',
      captureBeyondViewport: true,
    })
    const shot1Path = join(ASSETS, 'physiology-panel-5-tracks.png')
    writeFileSync(shot1Path, Buffer.from(shot1.data, 'base64'))
    console.log(`[capture] wrote ${shot1Path}`)

    // ---- Shot 2: Eva A failing sample · Raw plan view · FAIL badges +
    // diagnostic cards with structured failure codes + insight box.
    await evalJson(cdp, `(() => {
      const pill = document.querySelector('[data-testid="scenario-pill-0"]');
      pill && pill.click();
      const raw = document.querySelector('[data-testid="mode-raw"]');
      raw && !raw.disabled && raw.click();
      return true;
    })()`)
    await sleep(400)
    const diagRect = await evalJson(cdp, `(() => {
      const el = document.querySelector('[data-testid="diagnostic-cards"]');
      if (!el) return 'null';
      const r = el.getBoundingClientRect();
      const insight = document.querySelector('[data-testid="insight-box"]');
      const ri = insight ? insight.getBoundingClientRect() : null;
      const top = Math.max(0, Math.floor(r.top + window.scrollY) - 14);
      const bottom = ri
        ? Math.ceil(ri.bottom + window.scrollY) + 14
        : Math.ceil(r.bottom + window.scrollY) + 14;
      return JSON.stringify({
        x: 0,
        y: top,
        width: Math.min(${WIDTH}, document.documentElement.scrollWidth),
        height: bottom - top,
      });
    })()`)
    if (diagRect === 'null') {
      throw new Error('diagnostic cards section not found')
    }
    const shot2 = await cdp.send('Page.captureScreenshot', {
      format: 'png',
      clip: { ...JSON.parse(diagRect), scale: 1 },
      captureBeyondViewport: true,
    })
    const shot2Path = join(ASSETS, 'physiology-panel-diagnostics.png')
    writeFileSync(shot2Path, Buffer.from(shot2.data, 'base64'))
    console.log(`[capture] wrote ${shot2Path}`)

    // ---- hard gate: zero console errors / zero page errors
    if (consoleErrors.length > 0 || pageErrors.length > 0) {
      throw new Error(
        `console/page errors detected (console=${consoleErrors.length}, page=${pageErrors.length}):\n`
        + [...consoleErrors, ...pageErrors].map((e) => `  - ${e}`).join('\n'))
    }
    console.log('[capture] 0 console.error, 0 pageerror ✓')

    for (const file of [shot1Path, shot2Path]) {
      const buffer = readFileSync(file)
      const width = buffer.readUInt32BE(16)
      const height = buffer.readUInt32BE(20)
      console.log(`[capture] ${file} → ${width}×${height}px, ${(buffer.length / 1024).toFixed(0)} KB`)
    }
    console.log('[capture] done ✓')
  } finally {
    // clean shutdown: CDP Browser.close → SIGTERM → taskkill tree fallback
    try { await cdpRef?.send('Browser.close') } catch { /* may not be supported */ }
    await sleep(300)
    if (child.exitCode === null && !child.killed) {
      try { child.kill() } catch { /* ignore */ }
      await sleep(300)
      if (child.exitCode === null) {
        try { execSync(`taskkill /pid ${child.pid} /T /F`, { stdio: 'ignore' }) } catch { /* ignore */ }
      }
    }
    server.close()
    try { rmSync(userDir, { recursive: true, force: true }) } catch { /* ignore */ }
  }
}

main().catch((error) => {
  console.error('[capture] FAILED:', error.message)
  process.exit(1)
})
