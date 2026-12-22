import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'

// Rooster Physiology & Schedule Visualization Panel: pure static build that
// loads /data/panel-data.json (rooster-panel-v1) with zero backend service.
export default defineConfig({
  plugins: [react()],
  base: './',
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: './src/test/setup.ts',
    css: false,
  },
})
