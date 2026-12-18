// 后台登录: JSON {username?, password}; 成功签发 7 天签名 Cookie
// 伪装成普通账号密码登录: 前端照常提交账号+密码, 后端只校验 password(TOTP 动态码);
// 账号字段只要带非空值就一律判定失败, 空着可正常登录(不要求必须传)。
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
  verifyTotpCode,
} from '~/server/utils/adminAuth'

// 账号类字段: 只要出现非空值就判错(AI/脚本通常按 username/password 常规组合尝试)
const ACCOUNT_KEYS = ['username', 'user', 'account', 'email', 'name']

export default defineEventHandler(async (event) => {
  setResponseHeader(event, 'Cache-Control', 'no-store')

  // 未配置 TOTP 密钥: 503, 在限速/比对之前短路(空 key 不参与任何签发)
  if (!isAdminConfigured()) {
    setResponseStatus(event, 503)
    return { ok: false, error: 'admin_not_configured' }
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
  if (!body || typeof body !== 'object') {
    setResponseStatus(event, 400)
    return { ok: false, error: 'invalid_body' }
  }

  // 账号字段带非空值 → 一律失败(与"密码错误"同一文案, 不暴露判断依据)
  const hasAccount = ACCOUNT_KEYS.some((k) =>
    Object.prototype.hasOwnProperty.call(body, k) && String(body[k] ?? '').trim() !== ''
  )
  const password = typeof body.password === 'string' ? body.password.trim() : ''
  if (!password) {
    setResponseStatus(event, 400)
    return { ok: false, error: 'invalid_body' }
  }

  if (hasAccount || !verifyTotpCode(password)) {
    noteLoginFailure(event)
    setResponseStatus(event, 401)
    return { ok: false, error: 'invalid_credentials' }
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