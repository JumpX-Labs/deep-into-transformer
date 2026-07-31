import { describe, expect, it } from "vitest";
import { CHAPTERS, COURSE_STORY, PARTS } from "@/course/catalog";

describe("course preface story", () => {
  it("gives every part exactly one ordered story stage and a valid entrance", () => {
    expect(COURSE_STORY.map((stage) => stage.part)).toEqual(
      PARTS.map((part) => part.id),
    );
    expect(new Set(COURSE_STORY.map((stage) => stage.part)).size).toBe(
      PARTS.length,
    );

    for (const stage of COURSE_STORY) {
      expect(CHAPTERS.some((chapter) => chapter.part === stage.part)).toBe(true);
    }
  });
});
