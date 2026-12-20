import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  server: { port: 5183, host: "127.0.0.1" },
  preview: { port: 5183, host: "127.0.0.1" },
  build: { chunkSizeWarningLimit: 1200 },
});
