// 后台讲道提纲 WordPress 同步: POST {date, hymnalNo?} → 渲染 Gutenberg → WP REST 更新页面
// hymnalNo 可选: 纯数字时手动覆盖本次同步的诗歌 iframe 序号(不落盘), 留空走自动选号, 非法 400 invalid_hymnal_no
// 短路顺序(spec 钉死): 400 非法日期/非法 hymnalNo → 503 凭据未配置 → 404 无草稿 → 500 文档损坏
// → 400 outline_incomplete(带 missing) → 渲染+请求
// 凭据只进 Authorization 头; 日志只记 date/状态码/耗时, 绝不记凭据与请求体;
// 同步成功后回写 syncedAt/wpModified, 写盘失败只 console.error、仍返回成功(WP 写入是主效果,
// 本地标注丢失可接受, 不把已成功的同步报成失败——有意决策)
import { adminGuard } from '~/server/utils/adminAuth'
import { isRealCalendarDate } from '~/server/utils/transcripts'
import { computeMissing, readOutlineDoc, shanghaiStamp, writeOutlineDoc } from '~/server/utils/outline'
import { renderOutlineGutenberg, wpOutlineTitle } from '~/server/utils/outlineRender'

const WP_TIMEOUT_MS = 15000

// WP 配置读取: runtimeConfig 键(nuxt.config 需声明才会进 rc) → NUXT_ 前缀 env → 裸 env。
// 兼容垫片: nuxt.config 尚未声明 wp* 键(Task 5 接线)时 rc 里没有这些键, dev 内联 NUXT_WP_* 才能生效;
// 键声明后 rc 恒优先, 垫片成死代码无害。凭据取值绝不落日志。
function pickEnv(...vals: unknown[]): string {
  for (const v of vals) {
    const s = String(v ?? '').trim()
    if (s) return s
  }
  return ''
}

// fetch 异常详情: undici 把连接错误包成 "fetch failed", 真因(ECONNREFUSED/超时)在 cause 里
function fetchErrorDetail(e: unknown): string {
  const err = e as { message?: unknown; cause?: { message?: unknown; code?: unknown } }
  const cause = err?.cause
  const causeMsg = cause?.message ?? (cause?.code != null ? String(cause.code) : '')
  const main = err?.message != null ? String(err.message) : String(e)
  return causeMsg ? `${main} (${causeMsg})` : main
}

export default defineEventHandler(async (event) => {
  setResponseHeader(event, 'Cache-Control', 'no-store')
  try {
    const denied = adminGuard(event)
    if (denied) return denied

    // 只接受 JSON body(同 extract/login 的 media-type 校验模式)
    const contentType = String(getRequestHeader(event, 'content-type') || '')
      .split(';')[0].trim().toLowerCase()
    if (contentType !== 'application/json') {
      setResponseStatus(event, 400)
      return { ok: false, error: 'invalid_body' }
    }

    let body: any
    try {
      body = await readBody(event)
    } catch {
      setResponseStatus(event, 400)
      return { ok: false, error: 'invalid_body' }
    }
    if (!body || typeof body !== 'object') {
      setResponseStatus(event, 400)
      return { ok: false, error: 'invalid_body' }
    }

    const date = typeof body.date === 'string' ? body.date.trim() : ''
    if (!isRealCalendarDate(date)) {
      setResponseStatus(event, 400)
      return { ok: false, error: 'invalid_date' }
    }

    // 诗歌 iframe 序号手动覆盖: 留空/缺省走自动选号; 带值必须纯数字(1-6 位), 否则 400
    const hymnalNo = typeof body.hymnalNo === 'string' ? body.hymnalNo.trim() : ''
    if (hymnalNo && !/^\d{1,6}$/.test(hymnalNo)) {
      setResponseStatus(event, 400)
      return { ok: false, error: 'invalid_hymnal_no' }
    }

    // ---- 短路 1: WP 凭据未配置(任一为空即 503, 与草稿状态无关) ----
    const rc = useRuntimeConfig()
    const wpUser = pickEnv(rc.wpUsername, process.env.NUXT_WP_USERNAME, process.env.WP_USERNAME)
    const wpPass = pickEnv(rc.wpAppPassword, process.env.NUXT_WP_APP_PASSWORD, process.env.WP_APP_PASSWORD)
    if (!wpUser || !wpPass) {
      setResponseStatus(event, 503)
      return { ok: false, error: 'wp_not_configured' }
    }
    const wpSiteUrl = pickEnv(rc.wpSiteUrl, process.env.NUXT_WP_SITE_URL, process.env.WP_SITE_URL, 'https://www.hainingchurch.cn')
      .replace(/\/+$/, '') // 容忍 env 带尾斜杠, 避免拼出 //wp-json
    const wpPageId = pickEnv(rc.wpPageId, process.env.NUXT_WP_PAGE_ID, process.env.WP_PAGE_ID, '4071')
    const startedAt = Date.now()

    // ---- 短路 2/3: 草稿存在(404) / 文档损坏(500) ----
    let doc
    try {
      doc = await readOutlineDoc(date)
    } catch (e: any) {
      console.error(`[houtai] outline sync 读取失败 date=${date} 耗时=${Date.now() - startedAt}ms: ${e?.message || e}`)
      setResponseStatus(event, 500)
      return { ok: false, error: 'internal_error' }
    }
    if (!doc) {
      setResponseStatus(event, 404)
      return { ok: false, error: 'outline_not_found' }
    }

    // ---- 短路 4: 必填字段不齐全(带 missing 列表) ----
    const missing = computeMissing(doc)
    if (missing.length > 0) {
      setResponseStatus(event, 400)
      return { ok: false, error: 'outline_incomplete', missing }
    }

    const title = wpOutlineTitle(doc.date)
    const content = renderOutlineGutenberg(doc, hymnalNo ? { hymnalNo } : undefined)
    const usedHymnalNo = hymnalNo || null // 响应回传实际生效的手动覆盖(自动选号不回传, UI 本地可知)

    let resp: Response
    try {
      resp = await fetch(`${wpSiteUrl}/wp-json/wp/v2/pages/${wpPageId}`, {
        method: 'POST',
        headers: {
          Authorization: 'Basic ' + Buffer.from(`${wpUser}:${wpPass}`).toString('base64'),
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ title, content }),
        signal: AbortSignal.timeout(WP_TIMEOUT_MS),
      })
    } catch (e: any) {
      const detail = fetchErrorDetail(e)
      console.error(`[houtai] outline sync WP 请求异常 date=${date} 耗时=${Date.now() - startedAt}ms: ${detail}`)
      setResponseStatus(event, 502)
      return { ok: false, error: 'wp_update_failed', detail }
    }

    if (!resp.ok) {
      let detail = ''
      try {
        detail = (await resp.text()).slice(0, 500)
      } catch { /* body 读失败不遮蔽状态码 */ }
      console.error(`[houtai] outline sync WP HTTP ${resp.status} date=${date} 耗时=${Date.now() - startedAt}ms`)
      setResponseStatus(event, 502)
      return { ok: false, error: 'wp_update_failed', detail }
    }

    // 成功响应必须带 modified(WP REST 页面对象字段), 缺失/非 JSON 按失败处理
    let json: any
    try {
      json = await resp.json()
    } catch (e: any) {
      console.error(`[houtai] outline sync WP 响应非 JSON date=${date} 耗时=${Date.now() - startedAt}ms`)
      setResponseStatus(event, 502)
      return { ok: false, error: 'wp_update_failed', detail: String(e?.message || e) }
    }
    if (!json || typeof json.modified !== 'string' || !json.modified) {
      console.error(`[houtai] outline sync WP 响应缺少 modified date=${date} 耗时=${Date.now() - startedAt}ms`)
      setResponseStatus(event, 502)
      return { ok: false, error: 'wp_update_failed', detail: 'WP 响应缺少 modified 字段' }
    }

    // ---- 回写同步标注: 写盘失败只记日志, 同步本身已成功仍返回 ok ----
    const wpModified = json.modified
    try {
      await writeOutlineDoc({ ...doc, syncedAt: shanghaiStamp(), wpModified })
    } catch (e: any) {
      console.error(`[houtai] outline sync 回写失败 date=${date}: ${e?.message || e}`)
    }

    console.log(`[houtai] outline sync ok date=${date} status=200 耗时=${Date.now() - startedAt}ms`)
    return {
      ok: true,
      hymnalNo: usedHymnalNo,
      wp: {
        id: typeof json.id === 'number' ? json.id : wpPageId,
        title: typeof json?.title?.rendered === 'string' && json.title.rendered ? json.title.rendered : title,
        modified: wpModified,
      },
    }
  } catch (e: any) {
    console.error(`[houtai] outline sync failed: ${e?.message || e}`)
    setResponseStatus(event, 500)
    return { ok: false, error: 'internal_error' }
  }
})
