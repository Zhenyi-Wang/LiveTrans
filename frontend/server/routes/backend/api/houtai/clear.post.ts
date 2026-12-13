// 后台清空字幕: 仅 POST(由文件路由约束, 其他方法 404), 不要求请求体;
// 与周三 cron 调用的 /backend/api/clear 效果同义, 但走独立鉴权, 不改公开接口行为
import { adminGuard } from '~/server/utils/adminAuth'
import { clearAllSegments } from '~/server/utils/segments'

export default defineEventHandler((event) => {
  setResponseHeader(event, 'Cache-Control', 'no-store')
  try {
    const denied = adminGuard(event)
    if (denied) return denied
    clearAllSegments()
    return { ok: true }
  } catch (e: any) {
    console.error(`[houtai] clear failed: ${e?.message || e}`)
    setResponseStatus(event, 500)
    return { ok: false, error: 'internal_error' }
  }
})