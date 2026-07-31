import { describe, expect, it } from "vitest";
import { conceptHref, conceptsForChapter, getConcept } from "@/course/concepts";

describe("concept registry", () => {
  it("points borrowed concepts to the chapter that formally explains them", () => {
    expect(getConcept("forward-pass").formalChapter).toBe("C12");
    expect(conceptHref("forward-pass")).toBe(
      "/course/c12?concept=forward-pass#concept-map",
    );
  });

  it("keeps both the earlier appearance and the formal chapter", () => {
    expect(getConcept("vector").appearsIn).toEqual(["C02", "C03", "C14"]);
    expect(conceptsForChapter("C03").map((concept) => concept.id)).toContain(
      "vector",
    );
  });
});
