import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { resolve } from 'node:path'

export default defineConfig({
  root: resolve(__dirname, 'workstation'),
  plugins: [react()],
  cacheDir: resolve(__dirname, 'workstation/.vite'),
  publicDir: resolve(__dirname, 'public'),
  server: { port: 3001, host: '127.0.0.1', strictPort: true, proxy: { '/api/training': `http://127.0.0.1:${process.env.PITWALL_API_PORT || '8765'}` } },
  build: {
    outDir: resolve(__dirname, 'dist-workstation'), emptyOutDir: true,
  },
})
