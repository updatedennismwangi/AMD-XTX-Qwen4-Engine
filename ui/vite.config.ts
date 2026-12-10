import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

const target = 'http://127.0.0.1:8080'

export default defineConfig({
  plugins: [vue()],
  base: '/admin/',
  server: {
    port: 5173,
    proxy: {
      '/admin/api': target,
      '/admin/ws': { target: 'ws://127.0.0.1:8080', ws: true },
      '/v1': target,
      '/metrics': target,
    },
  },
})
