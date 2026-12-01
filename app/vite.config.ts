import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Static build: the app only reads the precomputed files in public/data (make demo-data).
export default defineConfig({
  base: "./",
  plugins: [react()],
  build: { target: "es2022", sourcemap: false, chunkSizeWarningLimit: 900 },
});
