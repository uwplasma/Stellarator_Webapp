import { defineCollection, z } from "astro:content";
import { glob } from "astro/loaders";

const pages = defineCollection({
  loader: glob({ pattern: "**/*.md", base: "./src/content/pages" }),
  schema: z.object({
    title: z.string(),
    subtitle: z.string(),
    updated: z.string(),
  }),
});

const codes = defineCollection({
  loader: glob({ pattern: "**/*.md", base: "./src/content/codes" }),
  schema: z.object({
    name: z.string(),
    category: z.string(),
    summary: z.string(),
    repo: z.string(),
    order: z.number(),
    install: z.string().optional(),
  }),
});

export const collections = { pages, codes };
