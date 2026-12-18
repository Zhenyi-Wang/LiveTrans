// 后台(/houtai)认证: TOTP 校验、签名 Cookie 会话、接口 Guard 与登录限速
// 会话 token: v1.<expMs>.<hmacSha256Hex(totpSecret, 'v1.<expMs>')>, 有效期 7 天;
// HMAC key 用 TOTP 密钥(稳定值, 不随 30s 动态码变化), 换密钥即全部会话失效, 属预期行为。
// 安全要点:
// - TOTP: RFC 6238, 6 位数字, 30s 步长, 前后各 1 步容差(±30s); 密钥存 NUXT_ADMIN_TOTP_SECRET(base32)
// - 密钥为空 = 未配置: 所有 admin 接口一律 503, 绝不校验 Cookie(防空 key 伪造签名)
// - 密码/签名比较先 sha256 再 timingSafeEqual: 定长 Buffer 不抛错、不泄露长度
// - 登录限速状态挂 globalThis(dev HMR 下模块可能多副本, 模块级变量会分裂; 生产单 bundle 兼容)
import { createHash, createHmac, timingSafeEqual } from 'node:crypto'
import type { H3Event } from 'h3'

export const ADMIN_COOKIE_NAME = 'admin_session'
export const ADMIN_SESSION_TTL_MS = 7 * 24 * 3600 * 1000

// 登录限速: 10 分钟窗口内最多 5 次失败, 超出即 429(成功登录清空计数)
const LOGIN_WINDOW_MS = 10 * 60 * 1000
const LOGIN_MAX_FAILURES = 5

interface LoginFailureEntry {
  count: number
  firstAt: number // 窗口起点(首次失败时间)
}

const g = globalThis as any
const loginFailures: Map<string, LoginFailureEntry> =
  g.__livetransAdminLogin ??= new Map<string, LoginFailureEntry>()

export function getAdminTotpSecret(): string {
  return String(useRuntimeConfig().adminTotpSecret || '').trim()
}

export function isAdminConfigured(): boolean {
  return getAdminTotpSecret().length > 0
}

function sha256(input: string): Buffer {
  return createHash('sha256').update(input).digest()
}

// 哈希后比较: timingSafeEqual 要求等长 Buffer, 直接比原文会因长度不同抛错并泄露长度
function safeEqual(a: string, b: string): boolean {
  return timingSafeEqual(sha256(a), sha256(b))
}

const BASE32_ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ234567'

// base32 解码(RFC 4648, 忽略空格/连字符/填充, 大小写不敏感); 非法字符抛错由调用方吞掉
function base32Decode(input: string): Buffer {
  const clean = input.toUpperCase().replace(/[\s=-]/g, '')
  let bits = 0
  let value = 0
  const out: number[] = []
  for (const ch of clean) {
    const idx = BASE32_ALPHABET.indexOf(ch)
    if (idx < 0) throw new Error('invalid base32')
    value = (value << 5) | idx
    bits += 5
    if (bits >= 8) {
      out.push((value >>> (bits - 8)) & 0xff)
      bits -= 8
    }
  }
  return Buffer.from(out)
}

// RFC 6238 TOTP: HMAC-SHA1(secret, 8 字节大端计数) → 动态截断 → 6 位十进制
function hotp(key: Buffer, counter: number): string {
  const buf = Buffer.alloc(8)
  buf.writeBigUInt64BE(BigInt(counter))
  const h = createHmac('sha1', key).update(buf).digest()
  const offset = h[h.length - 1] & 0x0f
  const code = ((h[offset] & 0x7f) << 24) | (h[offset + 1] << 16) | (h[offset + 2] << 8) | h[offset + 3]
  return String(code % 1_000_000).padStart(6, '0')
}

// TOTP 校验(恒定时间): 只接受 6 位数字; 当前步及前后各 1 步(容忍 30s 时钟漂移)
export function verifyTotpCode(code: string, now = Date.now()): boolean {
  if (!/^\d{6}$/.test(code)) return false
  const secret = getAdminTotpSecret()
  if (!secret) return false
  let key: Buffer
  try {
    key = base32Decode(secret)
  } catch {
    return false
  }
  if (key.length === 0) return false
  const step = Math.floor(now / 30_000)
  const expected = Buffer.from(code)
  for (let i = -1; i <= 1; i++) {
    const candidate = Buffer.from(hotp(key, step + i))
    if (candidate.length === expected.length && timingSafeEqual(candidate, expected)) return true
  }
  return false
}

function sessionSignature(expMs: number): string {
  return createHmac('sha256', getAdminTotpSecret()).update(`v1.${expMs}`).digest('hex')
}

export function signSessionToken(expMs: number): string {
  const secret = getAdminTotpSecret()
  if (!secret) throw new Error('admin totp secret not configured')
  return `v1.${expMs}.${sessionSignature(expMs)}`
}

export function verifySessionToken(token: string | undefined, now = Date.now()): boolean {
  if (!isAdminConfigured() || !token) return false
  const parts = token.split('.')
  if (parts.length !== 3) return false
  const [version, expPart, sig] = parts
  if (version !== 'v1' || !/^\d{1,16}$/.test(expPart)) return false
  const expMs = Number(expPart)
  if (!Number.isSafeInteger(expMs) || expMs <= now) return false
  return safeEqual(sig, sessionSignature(expMs))
}

export function isAdminLoggedIn(event: H3Event): boolean {
  if (!isAdminConfigured()) return false
  return verifySessionToken(getCookie(event, ADMIN_COOKIE_NAME))
}

// 数据接口统一守卫: 已配置且已登录返回 null; 否则设置状态码并返回统一错误体,
// 调用方 `const denied = adminGuard(event); if (denied) return denied`
export function adminGuard(event: H3Event): Record<string, any> | null {
  if (!isAdminConfigured()) {
    setResponseHeader(event, 'Cache-Control', 'no-store')
    setResponseStatus(event, 503)
    return { ok: false, error: 'admin_not_configured' }
  }
  if (!isAdminLoggedIn(event)) {
    setResponseHeader(event, 'Cache-Control', 'no-store')
    setResponseStatus(event, 401)
    return { ok: false, error: 'unauthorized' }
  }
  return null
}

// https 判定: CDN/反代经 x-forwarded-proto 透传首个值(-proto: https), 兜底看请求协议
export function isHttpsRequest(event: H3Event): boolean {
  const proto = (getRequestHeader(event, 'x-forwarded-proto') || '').split(',')[0].trim().toLowerCase()
  if (proto) return proto === 'https'
  const protocol = getRequestURL(event).protocol
  return protocol === 'https:' || protocol === 'https'
}

// 限速键: XFF 链首(CDN 写入的真实访客 IP); 链尾是 Caddy/家里出口共享 IP,
// 用它会让全站共用一个桶, 攻击者 5 次错误即可锁死管理员登录。直连无 XFF 时回落 socket IP。
function loginKey(event: H3Event): string {
  const xff = getRequestHeader(event, 'x-forwarded-for')
  const first = xff ? xff.split(',')[0].trim() : ''
  return first || getRequestIP(event) || 'unknown'
}

export function loginRateState(event: H3Event): { blocked: boolean; retryAfterSec: number } {
  const entry = loginFailures.get(loginKey(event))
  if (!entry) return { blocked: false, retryAfterSec: 0 }
  const now = Date.now()
  if (now - entry.firstAt >= LOGIN_WINDOW_MS) return { blocked: false, retryAfterSec: 0 }
  if (entry.count >= LOGIN_MAX_FAILURES) {
    const retryAfterSec = Math.max(1, Math.ceil((entry.firstAt + LOGIN_WINDOW_MS - now) / 1000))
    return { blocked: true, retryAfterSec }
  }
  return { blocked: false, retryAfterSec: 0 }
}

export function noteLoginFailure(event: H3Event): void {
  const key = loginKey(event)
  const now = Date.now()
  const entry = loginFailures.get(key)
  if (!entry || now - entry.firstAt >= LOGIN_WINDOW_MS) {
    loginFailures.set(key, { count: 1, firstAt: now })
  } else {
    entry.count += 1
  }
  // 只记 IP(便于生产复验确认 XFF 形态), 绝不记录动态码; 去掉换行防日志注入
  console.log(`[admin] login failed key=${key.replace(/[\r\n\t]/g, ' ')}`)
  // Map 防无限增长: 超过 1000 条时顺带清掉已过窗口的旧条目
  if (loginFailures.size > 1000) {
    for (const [k, v] of loginFailures) {
      if (now - v.firstAt >= LOGIN_WINDOW_MS) loginFailures.delete(k)
    }
  }
}

export function noteLoginSuccess(event: H3Event): void {
  loginFailures.delete(loginKey(event))
}