// 后台会话探活(不要求登录): 供页面决定显示登录框/面板/"未配置密码"提示
import { isAdminConfigured, isAdminLoggedIn } from '~/server/utils/adminAuth'

export default defineEventHandler((event) => {
  setResponseHeader(event, 'Cache-Control', 'no-store')
  return {
    ok: true,
    loggedIn: isAdminLoggedIn(event),
    configured: isAdminConfigured(),
  }
})