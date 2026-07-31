import { describe, expect, it } from "vitest";
import { mdToHtml } from "./MarkdownBody";

describe("layered course markdown", () => {
  it("renders optional deep dives as collapsed details", () => {
    const html = mdToHtml([
      "主线内容",
      "",
      ":::details 可选数学下潜",
      "",
      "## 导数",
      "",
      "内部内容",
      "",
      ":::",
    ].join("\n"));

    expect(html).toContain("<details");
    expect(html).toContain("<summary");
    expect(html).toContain("可选数学下潜");
    expect(html).toContain("<h2");
    expect(html).toContain("内部内容");
    expect(html).toContain("</details>");
    expect(html).not.toContain("<details open");
  });

  it("closes an unclosed deep dive safely", () => {
    expect(mdToHtml(":::details 深挖\n内容")).toContain("</details>");
  });
});
