import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Port 5173 matches the API's default NOSE_ALLOWED_ORIGINS (http://localhost:5173).
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, strictPort: true },
});
