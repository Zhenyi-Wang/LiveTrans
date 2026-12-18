// 后台讲道提纲 AI 提取: JSON {date, text} → LLM 提取结构化字段 → 写该日期草稿文档
// 合并语义: 重提取只更新 rawText/fields/questionEn/extractedAt, syncedAt/wpModified 保留既有值
// (输入框文本是唯一真相源, 管理员补充后全量重提取, 不做逐字段编辑)
// 预期错误一律 {ok:false,error} + 状态码, 不抛 H3 默认错误页; 所有响应 no-store
import { adminGuard } from '~/server/utils/adminAuth'
import { isRealCalendarDate } from '~/server/utils/transcripts'
import {
  computeMissing,
  extractOutline,
  readOutlineDoc,
  shanghaiStamp,
  writeOutlineDoc,
  type OutlineDoc,
} from '~/server/utils/outline'

// text 软上限(防误贴超大文本); 提取输出上限 4096(长提纲全文翻译 + JSON 结构开销,
// 2048 曾有超长提纲被截断→JSON 解析连败→502 的风险, 阶段 6 审核建议上调)
const MAX_TEXT_LEN = 20000
const EXTRACT_MAX_TOKENS = 4096

export default defineEventHandler(async (event) => {
  setResponseHeader(event, 'Cache-Control', 'no-store')
  try {
    const denied = adminGuard(event)
    if (denied) return denied

    // 只接受 JSON body(同 login.post.ts 的 media-type 校验模式)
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
    const text = typeof body.text === 'string' ? body.text : ''
    if (!text.trim()) {
      setResponseStatus(event, 400)
      return { ok: false, error: 'invalid_body' }
    }
    if (text.length > MAX_TEXT_LEN) {
      setResponseStatus(event, 400)
      return { ok: false, error: 'text_too_long' }
    }

    const rc = useRuntimeConfig()
    let extracted: Awaited<ReturnType<typeof extractOutline>>
    try {
      extracted = await extractOutline(text, Number(rc.outlineExtractTimeoutMs) || 60000, EXTRACT_MAX_TOKENS)
    } catch (e: any) {
      console.error(`[houtai] outline extract failed date=${date}: ${e?.message || e}`)
      setResponseStatus(event, 502)
      return { ok: false, error: 'extract_failed' }
    }

    // 既有文档: 读失败/不存在都视为无既有(console.warn 不中断提取主流程), 尽力保留同步状态
    let existing: OutlineDoc | null = null
    try {
      existing = await readOutlineDoc(date)
    } catch (e: any) {
      console.warn(`[houtai] outline 既有文档读取失败(按无既有处理) date=${date}: ${e?.message || e}`)
    }

    const doc: OutlineDoc = {
      date,
      rawText: text,
      fields: { zh: extracted.zh, en: extracted.en },
      questionEn: extracted.questionEn,
      extractedAt: shanghaiStamp(),
      syncedAt: existing?.syncedAt ?? null,
      wpModified: existing?.wpModified ?? null,
    }
    try {
      await writeOutlineDoc(doc)
    } catch (e: any) {
      console.error(`[houtai] outline 写盘失败 date=${date}: ${e?.message || e}`)
      setResponseStatus(event, 500)
      return { ok: false, error: 'internal_error' }
    }

    return { ok: true, outline: doc, missing: computeMissing(doc) }
  } catch (e: any) {
    console.error(`[houtai] outline extract failed: ${e?.message || e}`)
    setResponseStatus(event, 500)
    return { ok: false, error: 'internal_error' }
  }
})
