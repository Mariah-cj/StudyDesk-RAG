import { defineConfig, loadEnv } from 'vite'
import vue from '@vitejs/plugin-vue'

// 契约 v1.0 规定后端在 8123（8000 在本机 WinNAT 排除范围 7968-8067，不可用）。
// 默认即 8123；如需指向其他端口，用 VITE_API_PORT 覆盖。
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const port = env.VITE_API_PORT || '8123'
  return {
    plugins: [vue()],
    server: {
      port: 5173,
      proxy: {
        // 前端只消费 JSON，不碰 RAG 内部（接口 3 约定）
        '/api': {
          target: `http://127.0.0.1:${port}`,
          changeOrigin: true,
        },
      },
    },
  }
})