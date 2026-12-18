// 后台讲道提纲读取: GET ?date=YYYY-MM-DD(可省略, 省略=未来最近周日)
// 返回 {ok:true, outline, missing, defaultDate}; 无草稿 → outline:null + missing 全集;
// 非法日期 400 / 文档损坏(非法 JSON 或形状不符) 500; 所有响应 no-store
import { adminGuard } from '~/server/utils/adminAuth'
import { isRealCalendarDate } from '~/server/utils/transcripts'
import {
  computeMissing,
  nextSundayDate,
  readOutlineDoc,
  REQUIRED_FIELDS,
} from '~/server/utils/outline'

export default defineEventHandler(async (event) => {
  setResponseHeader(event, 'Cache-Control', 'no-store')
  try {
    const denied = adminGuard(event)
    if (denied) return denied

    const query = getQuery(event)
    const raw = typeof query.date === 'string' ? query.date.trim() : ''
    // defaultDate 只算一次复用: 极端跨午夜场景下两处独立调用可能得到不同值
    const defaultDate = nextSundayDate()
    const date = raw || defaultDate
    if (!isRealCalendarDate(date)) {
      setResponseStatus(event, 400)
      return { ok: false, error: 'invalid_date' }
    }

    let doc
    try {
      doc = await readOutlineDoc(date)
    } catch (e: any) {
      console.error(`[houtai] outline get 读取失败 date=${date}: ${e?.message || e}`)
      setResponseStatus(event, 500)
      return { ok: false, error: 'internal_error' }
    }

    return {
      ok: true,
      outline: doc,
      missing: doc ? computeMissing(doc) : [...REQUIRED_FIELDS],
      defaultDate,
    }
  } catch (e: any) {
    console.error(`[houtai] outline get failed: ${e?.message || e}`)
    setResponseStatus(event, 500)
    return { ok: false, error: 'internal_error' }
  }
})
