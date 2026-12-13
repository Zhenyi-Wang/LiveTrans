// 后台登录: JSON {password}; 成功签发 7 天签名 Cookie
// 预期错误一律 {ok:false,error} + 状态码, 不抛 H3 默认错误页; 所有响应 no-store
import {
  ADMIN_COOKIE_NAME,
  ADMIN_SESSION_TTL_MS,
  isAdminConfigured,
  isHttpsRequest,
  loginRateState,
  noteLoginFailure,
  noteLoginSuccess,
  signSessionToken,
  verifyAdminPassword,
} from '~/server/utils/adminAuth'

export default defineEventHandler(async (event) => {
  setResponseHeader(event, 'Cache-Control', 'no-store')

  // 未配置密码: 503, 在限速/比对之前短路(空 key 不参与任何签发)
  if (!isAdminConfigured()) {
    setResponseStatus(event, 503)
    return { ok: false, error: 'admin_password_not_configured' }
  }

  const rate = loginRateState(event)
  if (rate.blocked) {
    setResponseHeader(event, 'Retry-After', String(rate.retryAfterSec))
    setResponseStatus(event, 429)
    return { ok: false, error: 'too_many_attempts' }
  }

  // 只接受 JSON body: urlencoded 表单可跨站提交且不触发 CORS 预检,
  // 若放行, 攻击者可借管理员浏览器累加登录失败计数(链首=受害者 IP)造成锁桶 DoS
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
  const password = typeof body?.password === 'string' ? body.password : ''
  if (!password) {
    setResponseStatus(event, 400)
    return { ok: false, error: 'invalid_body' }
  }

  if (!verifyAdminPassword(password)) {
    noteLoginFailure(event)
    setResponseStatus(event, 401)
    return { ok: false, error: 'invalid_password' }
  }

  noteLoginSuccess(event)
  const token = signSessionToken(Date.now() + ADMIN_SESSION_TTL_MS)
  setCookie(event, ADMIN_COOKIE_NAME, token, {
    httpOnly: true,
    sameSite: 'strict',
    path: '/',
    maxAge: ADMIN_SESSION_TTL_MS / 1000, // setCookie 的 maxAge 单位是秒(604800)
    secure: isHttpsRequest(event),
  })
  return { ok: true }
})