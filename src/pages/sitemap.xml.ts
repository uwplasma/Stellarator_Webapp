import type { APIRoute } from "astro";

const ROUTES = [
  "",
  "catalog/",
  "nearax/",
  "explore/",
  "coils/",
  "coils/axis/",
  "codes/",
  "science/",
  "about/",
];

export const GET: APIRoute = ({ site }) => {
  const origin = site?.origin ?? "https://uwplasma.github.io";
  const rawBase = import.meta.env.BASE_URL || "/";
  const base = rawBase.endsWith("/") ? rawBase : `${rawBase}/`;
  const lastmod = new Date().toISOString().slice(0, 10);

  const urls = ROUTES.map((route) => {
    const loc = new URL(`${base}${route}`, origin).href;
    const priority = route === "" ? "1.0" : route === "catalog/" || route === "explore/" || route === "coils/" ? "0.9" : "0.8";
    return `  <url>\n    <loc>${loc}</loc>\n    <lastmod>${lastmod}</lastmod>\n    <priority>${priority}</priority>\n  </url>`;
  }).join("\n");

  const xml = `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urls}\n</urlset>\n`;

  return new Response(xml, {
    headers: {
      "Content-Type": "application/xml; charset=utf-8",
    },
  });
};
