// 后台存档详情/下载: GET ?date=YYYY-MM-DD[&download=1]
// 日期先正则+日历校验(非法 400), 文件不存在 404, 存量文件损坏/非法 JSON 500;
// 成功返回存档原文(仍设 application/json), download=1 时附 attachment 头
import { readFile } from 'node:fs/promises'
import { adminGuard } from '~/server/utils/adminAuth'
import { isRealCalendarDate, transcriptFilePath } from '~/server/utils/transcripts'

export default defineEventHandler(async (event) => {
  setResponseHeader(event, 'Cache-Control', 'no-store')
  try {
    const denied = adminGuard(event)
    if (denied) return denied

    const query = getQuery(event)
    const date = typeof query.date === 'string' ? query.date : ''
    if (!isRealCalendarDate(date)) {
      setResponseStatus(event, 400)
      return { ok: false, error: 'invalid_date' }
    }

    let text: string
    try {
      text = await readFile(transcriptFilePath(date), 'utf8')
    } catch (e: any) {
      if (e?.code === 'ENOENT') {
        setResponseStatus(event, 404)
        return { ok: false, error: 'not_found' }
      }
      console.error(`[houtai] transcript read failed date=${date}: ${e?.message || e}`)
      setResponseStatus(event, 500)
      return { ok: false, error: 'internal_error' }
    }

    // 完整性校验: 损坏/非法 JSON 视为服务端存量数据异常, 绝不把半截内容发给前端
    try {
      JSON.parse(text)
    } catch {
      console.error(`[houtai] transcript parse failed date=${date}`)
      setResponseStatus(event, 500)
      return { ok: false, error: 'internal_error' }
    }

    setResponseHeader(event, 'Content-Type', 'application/json; charset=utf-8')
    if (String(query.download ?? '') === '1') {
      setResponseHeader(
        event,
        'Content-Disposition',
        `attachment; filename="livetrans-${date}.json"`,
      )
    }
    return text
  } catch (e: any) {
    console.error(`[houtai] transcript detail failed: ${e?.message || e}`)
    setResponseStatus(event, 500)
    return { ok: false, error: 'internal_error' }
  }
})