import { fileURLToPath } from "node:url";
import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import { askPlugin } from "./server/ask.ts";

// Static build: the app only reads the precomputed files in public/data (make demo-data).
// The optional follow-up questions go through a local proxy (server/ask.ts) that reads
// GEMINI_API_KEY from the repository's .env (never committed, never sent to the browser).
export default defineConfig(({ mode }) => {
  const repoRoot = fileURLToPath(new URL("..", import.meta.url));
  const env = { ...loadEnv(mode, repoRoot, ""), ...process.env };
  return {
    base: "./",
    plugins: [react(), askPlugin(env)],
    build: { target: "es2022", sourcemap: false, chunkSizeWarningLimit: 900 },
  };
});
