import { describe, expect, it } from "vitest";
import {
  COURSE_ROUTES,
  getCourseRoute,
  routeLocation,
} from "@/course/routes";

describe("course routes", () => {
  it("keeps every route ordered, unique, and anchored at C01", () => {
    for (const route of COURSE_ROUTES) {
      expect(route.chapters[0]).toBe("C01");
      expect(new Set(route.chapters).size).toBe(route.chapters.length);
    }
  });

  it("puts the seq2seq bottleneck before attention on the fast route", () => {
    const route = getCourseRoute("fast")!;
    expect(route.chapters.indexOf("C17")).toBeLessThan(
      route.chapters.indexOf("C18"),
    );
  });

  it("navigates within the selected route rather than numeric adjacency", () => {
    const route = getCourseRoute("fast")!;
    const location = routeLocation(route, "C03")!;
    expect(location.prev?.id).toBe("C02");
    expect(location.next?.id).toBe("C06");
  });
});
