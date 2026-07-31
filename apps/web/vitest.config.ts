import path from "node:path";
import { defineConfig } from "vitest/config";
export default defineConfig({
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "src"),
      "@dit/math": path.resolve(__dirname, "../../packages/math/src/index.ts"),
      "@dit/curriculum": path.resolve(__dirname, "../../packages/curriculum/src/index.ts"),
    },
  },
  test: { include: ["src/**/*.test.ts"] },
});
