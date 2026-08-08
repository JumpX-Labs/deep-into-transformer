import katex from "katex";
import "katex/dist/katex.min.css";
import { useMemo } from "react";
import { conceptHref, type ConceptId } from "@/course/concepts";
import type { ReadingLevel } from "@/course/readingLevel";

/**
 * 章节 Markdown：标题/列表/表格/链接 + KaTeX 公式
 * 支持 \(...\)、\[...\]、以及行内 $...$（不跨行）
 */
export function MarkdownBody({
  source,
  readingLevel = "complete",
}: {
  source: string;
  readingLevel?: ReadingLevel;
}) {
  const html = useMemo(() => {
    const body = stripFrontmatter(source);
    return mdToHtml(body, readingLevel);
  }, [readingLevel, source]);

  return (
    <div
      className="chapter-md text-sm leading-relaxed text-ink [&_.katex-display]:my-3 [&_.katex-display]:overflow-x-auto"
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}

function stripFrontmatter(src: string): string {
  if (!src.startsWith("---")) return src;
  const end = src.indexOf("\n---", 3);
  if (end === -1) return src;
  return src.slice(end + 4).replace(/^\s+/, "");
}

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderKatex(tex: string, displayMode: boolean): string {
  try {
    return katex.renderToString(tex.trim(), {
      displayMode,
      throwOnError: false,
      strict: "ignore",
      trust: false,
    });
  } catch {
    return `<code class="text-rose-700">${escapeHtml(tex)}</code>`;
  }
}

/** 抽出公式 → 占位符，避免 escape 弄坏；再渲染 */
function protectMath(md: string): { text: string; slots: string[] } {
  const slots: string[] = [];
  const put = (html: string) => {
    const i = slots.length;
    slots.push(html);
    return `\uE000${i}\uE001`;
  };

  let text = md;
  // display \[ ... \]
  text = text.replace(/\\\[([\s\S]*?)\\\]/g, (_, tex: string) =>
    put(renderKatex(tex, true)),
  );
  // display $$ ... $$
  text = text.replace(/\$\$([\s\S]*?)\$\$/g, (_, tex: string) =>
    put(renderKatex(tex, true)),
  );
  // inline \( ... \)
  text = text.replace(/\\\(([\s\S]*?)\\\)/g, (_, tex: string) =>
    put(renderKatex(tex, false)),
  );
  // inline $...$ （单行）
  text = text.replace(/\$([^$\n]+?)\$/g, (_, tex: string) =>
    put(renderKatex(tex, false)),
  );

  return { text, slots };
}

function restoreMath(html: string, slots: string[]): string {
  return html.replace(/\uE000(\d+)\uE001/g, (_, i) => slots[Number(i)] ?? "");
}

export const HIGHLIGHT_CLASSES: Record<string, string> = {
  coral: "rounded-sm bg-rose-200 px-0.5 py-0.5 font-medium text-ink box-decoration-clone",
  yellow:
    "rounded-sm bg-amber-200 px-0.5 py-0.5 font-medium text-ink box-decoration-clone",
  orange:
    "rounded-sm bg-orange-200 px-0.5 py-0.5 font-medium text-ink box-decoration-clone",
  blue: "rounded-sm bg-blue-200 px-0.5 py-0.5 font-medium text-ink box-decoration-clone",
  green:
    "rounded-sm bg-emerald-200 px-0.5 py-0.5 font-medium text-ink box-decoration-clone",
  gray: "rounded-sm bg-slate-200 px-0.5 py-0.5 text-ink-muted box-decoration-clone",
};

function inlineFormat(s: string, slots: string[]): string {
  let t = escapeHtml(s);
  // 恢复已在 protect 阶段放进行的占位（escape 后仍是私用区字符）
  t = restoreMath(t, slots);
  // 课程概念链接：显示文字可按语境变化，但目标由概念注册表统一决定。
  t = t.replace(
    /\[\[concept:([a-z-]+)\|(.+?)\]\]/g,
    (_, id: ConceptId, label: string) =>
      `<a href="${conceptHref(id)}" class="font-medium text-violet-700 underline decoration-violet-300 underline-offset-2">${label}</a>`,
  );
  // 教学语义高亮：==blue|定义==、==green|例子== 等。
  // tone 来自固定枚举，文字已经过 escapeHtml，避免开放任意 HTML。
  t = t.replace(
    /==(coral|yellow|orange|blue|green|gray)\|(.+?)==/g,
    (_, tone: string, content: string) =>
      `<mark class="${HIGHLIGHT_CLASSES[tone] ?? HIGHLIGHT_CLASSES.gray}">${content}</mark>`,
  );
  t = t.replace(
    /\[([^\]]+)\]\(([^)]+)\)/g,
    '<a href="$2" class="text-violet-700 underline underline-offset-2" target="_blank" rel="noreferrer">$1</a>',
  );
  t = t.replace(
    /`([^`]+)`/g,
    '<code class="rounded bg-line/60 px-1 py-0.5 font-mono text-[12px]">$1</code>',
  );
  t = t.replace(
    /\*\*([^*]+)\*\*/g,
    '<strong class="font-semibold text-ink">$1</strong>',
  );
  return t;
}

function removeGuidedEntries(md: string): string {
  const lines = md.replace(/\r\n/g, "\n").split("\n");
  const kept: string[] = [];
  let skipping = false;

  for (const line of lines) {
    if (/^:::entry\s+/.test(line)) {
      skipping = true;
      continue;
    }
    if (skipping && line.trim() === ":::") {
      skipping = false;
      continue;
    }
    if (!skipping) kept.push(line);
  }
  return kept.join("\n");
}

export function mdToHtml(
  md: string,
  readingLevel: ReadingLevel = "complete",
): string {
  const leveledMarkdown =
    readingLevel === "guided" ? md : removeGuidedEntries(md);
  const { text, slots } = protectMath(leveledMarkdown);
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const out: string[] = [];
  let i = 0;
  let inUl = false;
  let inOl = false;
  let inCode = false;
  let inDetails = false;
  let inEntry = false;
  let codeBuf: string[] = [];

  const closeLists = () => {
    if (inUl) {
      out.push("</ul>");
      inUl = false;
    }
    if (inOl) {
      out.push("</ol>");
      inOl = false;
    }
  };

  const fmt = (s: string) => inlineFormat(s, slots);

  while (i < lines.length) {
    const line = lines[i]!;

    if (line.startsWith("```")) {
      if (inCode) {
        out.push(
          `<pre class="my-3 overflow-x-auto rounded-lg bg-ink px-3 py-2 font-mono text-[11px] text-paper"><code>${escapeHtml(codeBuf.join("\n"))}</code></pre>`,
        );
        codeBuf = [];
        inCode = false;
      } else {
        closeLists();
        inCode = true;
      }
      i++;
      continue;
    }
    if (inCode) {
      codeBuf.push(line);
      i++;
      continue;
    }

    if (/^\s*$/.test(line)) {
      closeLists();
      i++;
      continue;
    }

    const detailsStart = /^:::details\s+(.+)$/.exec(line);
    if (detailsStart) {
      closeLists();
      out.push(
        `<details${readingLevel === "research" ? " open" : ""} class="my-4 rounded-xl border border-violet-200 bg-violet-50/50"><summary class="cursor-pointer px-3 py-3 font-semibold text-violet-950">${fmt(detailsStart[1]!)}</summary><div class="border-t border-violet-200 px-3 pb-3">`,
      );
      inDetails = true;
      i++;
      continue;
    }

    const entryStart = /^:::entry\s+(.+)$/.exec(line);
    if (entryStart) {
      closeLists();
      out.push(
        `<aside class="my-4 rounded-2xl border border-sky-200 bg-sky-50 px-3 py-3"><p class="m-0 text-[10px] font-semibold uppercase tracking-[0.14em] text-sky-700">第一次读 · 先搭这座桥</p><h3 class="mt-1 text-sm font-semibold text-sky-950">${fmt(entryStart[1]!)}</h3><div class="mt-2 border-t border-sky-200 pt-1">`,
      );
      inEntry = true;
      i++;
      continue;
    }

    if (line.trim() === ":::" && inDetails) {
      closeLists();
      out.push("</div></details>");
      inDetails = false;
      i++;
      continue;
    }


    if (line.trim() === ":::" && inEntry) {
      closeLists();
      out.push("</div></aside>");
      inEntry = false;
      i++;
      continue;
    }

    // 整行只是公式占位
    if (/^\uE000\d+\uE001$/.test(line.trim())) {
      closeLists();
      out.push(
        `<div class="my-3 overflow-x-auto py-1">${restoreMath(line.trim(), slots)}</div>`,
      );
      i++;
      continue;
    }

    if (line.startsWith("|") && line.includes("|")) {
      closeLists();
      const rows: string[][] = [];
      while (i < lines.length && lines[i]!.startsWith("|")) {
        const raw = lines[i]!;
        if (/^\|[\s\-:|]+\|$/.test(raw.replace(/\s/g, " "))) {
          i++;
          continue;
        }
        const cells = raw
          .split("|")
          .slice(1, -1)
          .map((c) => c.trim());
        rows.push(cells);
        i++;
      }
      if (rows.length) {
        const [head, ...body] = rows;
        out.push(
          '<div class="my-3 overflow-x-auto"><table class="w-full text-left text-xs">',
        );
        out.push(
          "<thead><tr>" +
            head!
              .map(
                (c) =>
                  `<th class="border-b border-line py-1.5 pr-2 font-medium text-ink-muted">${fmt(c)}</th>`,
              )
              .join("") +
            "</tr></thead><tbody>",
        );
        for (const row of body) {
          out.push(
            '<tr class="border-b border-line/60">' +
              row
                .map(
                  (c) =>
                    `<td class="py-1.5 pr-2 align-top">${fmt(c)}</td>`,
                )
                .join("") +
              "</tr>",
          );
        }
        out.push("</tbody></table></div>");
      }
      continue;
    }

    const h = /^(#{1,4})\s+(.+)$/.exec(line);
    if (h) {
      closeLists();
      const level = h[1]!.length;
      const cls =
        level === 1
          ? "mt-1 mb-3 text-lg font-semibold tracking-tight"
          : level === 2
            ? "mt-5 mb-2 text-base font-semibold"
            : "mt-4 mb-1.5 text-sm font-semibold";
      out.push(
        `<h${level} class="${cls}">${fmt(h[2]!)}</h${level}>`,
      );
      i++;
      continue;
    }

    if (line.startsWith("> ")) {
      closeLists();
      out.push(
        `<blockquote class="my-2 border-l-2 border-violet-400 bg-violet-50/50 py-1.5 pl-3 text-ink-muted">${fmt(line.slice(2))}</blockquote>`,
      );
      i++;
      continue;
    }

    if (/^---+$/.test(line.trim())) {
      closeLists();
      out.push('<hr class="my-4 border-line" />');
      i++;
      continue;
    }

    const ul = /^[-*]\s+(.+)$/.exec(line);
    if (ul) {
      if (inOl) {
        out.push("</ol>");
        inOl = false;
      }
      if (!inUl) {
        out.push(
          '<ul class="my-2 list-disc space-y-1 pl-5 text-ink-muted">',
        );
        inUl = true;
      }
      out.push(`<li class="text-ink">${fmt(ul[1]!)}</li>`);
      i++;
      continue;
    }

    const ol = /^(\d+)\.\s+(.+)$/.exec(line);
    if (ol) {
      if (inUl) {
        out.push("</ul>");
        inUl = false;
      }
      if (!inOl) {
        out.push(
          '<ol class="my-2 list-decimal space-y-1 pl-5 text-ink-muted">',
        );
        inOl = true;
      }
      out.push(`<li class="text-ink">${fmt(ol[2]!)}</li>`);
      i++;
      continue;
    }

    closeLists();
    out.push(
      `<p class="my-2 text-ink-muted [&_strong]:text-ink">${fmt(line)}</p>`,
    );
    i++;
  }
  closeLists();
  if (inDetails) out.push("</div></details>");
  if (inEntry) out.push("</div></aside>");
  if (inCode) {
    out.push(
      `<pre class="my-3 overflow-x-auto rounded-lg bg-ink px-3 py-2 font-mono text-[11px] text-paper"><code>${escapeHtml(codeBuf.join("\n"))}</code></pre>`,
    );
  }
  return out.join("\n");
}
