import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "src"),
      "@chapters": path.resolve(__dirname, "../../docs/chapters"),
      "@dit/math": path.resolve(__dirname, "../../packages/math/src/index.ts"),
      "@dit/curriculum": path.resolve(
        __dirname,
        "../../packages/curriculum/src/index.ts",
      ),
    },
  },
  server: {
    port: 5173,
    fs: {
      // 允许 import docs/chapters/*.md?raw
      allow: [path.resolve(__dirname, "../..")],
    },
  },
});
