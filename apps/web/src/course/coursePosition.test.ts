import { describe, expect, it } from "vitest";
import { PARTS } from "./catalog";
import { chapterLocation } from "./coursePosition";

describe("course position", () => {
  it("locates C02 in both the whole course and its part", () => {
    const location = chapterLocation("C02")!;
    expect(location.globalNumber).toBe(2);
    expect(location.globalTotal).toBe(37);
    expect(location.chapter.part).toBe("P0");
    expect(location.partChapterNumber).toBe(2);
    expect(location.partChapterTotal).toBe(3);
  });

  it("locates the final chapter without an off-by-one error", () => {
    const location = chapterLocation("C37")!;
    expect(location.globalNumber).toBe(37);
    expect(location.globalTotal).toBe(37);
  });

  it("provides a complete collapsible learner guide for every course part", () => {
    for (const id of ["P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7"] as const) {
      const guide = PARTS.find((part) => part.id === id)?.learnerInfo;
      expect(guide?.purpose).toBeTruthy();
      expect(guide?.takeaways.length).toBeGreaterThanOrEqual(3);
      expect(guide?.bridge).toBeTruthy();
    }
  });
});
