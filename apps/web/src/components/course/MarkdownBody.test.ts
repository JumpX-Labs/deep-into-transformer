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

  it("shows beginner bridges only in the guided reading level", () => {
    const source = "主线\n\n:::entry 先看一个例子\n\n具体例子\n\n:::\n\n后续";
    expect(mdToHtml(source, "guided")).toContain("第一次读 · 先搭这座桥");
    expect(mdToHtml(source, "guided")).toContain("具体例子");
    expect(mdToHtml(source, "complete")).not.toContain("具体例子");
    expect(mdToHtml(source, "complete")).toContain("后续");
  });

  it("opens optional deep dives in research mode", () => {
    const source = ":::details 数学下潜\n内容\n:::";
    expect(mdToHtml(source, "complete")).not.toContain("<details open");
    expect(mdToHtml(source, "research")).toContain("<details open");
  });
});
