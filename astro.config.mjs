import { defineConfig } from "astro/config";
import react from "@astrojs/react";

const site = process.env.SITE_URL || "https://uwplasma.github.io";
const base = process.env.BASE_PATH || "/Stellarator_Webapp";

export default defineConfig({
  site,
  base,
  output: "static",
  integrations: [react()],
  vite: {
    worker: {
      format: "es",
    },
    build: {
      sourcemap: false,
    },
  },
});
