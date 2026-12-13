// 后台登出: 仅 POST(由文件路由约束), 不要求请求体; 清除会话 Cookie
import { ADMIN_COOKIE_NAME } from '~/server/utils/adminAuth'

export default defineEventHandler((event) => {
  setResponseHeader(event, 'Cache-Control', 'no-store')
  deleteCookie(event, ADMIN_COOKIE_NAME, { path: '/' })
  return { ok: true }
})