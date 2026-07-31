import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { Layout } from "@/components/Layout";
import { ChapterPage } from "@/pages/course/ChapterPage";
import { CourseHubPage } from "@/pages/course/CourseHubPage";
import { HomePage } from "@/pages/HomePage";
import { MapPage } from "@/pages/legacy/MapPage";
import { StartGuidePage } from "@/pages/legacy/StartGuidePage";
import { StubPage } from "@/pages/legacy/StubPage";

export function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<HomePage />} />
          <Route path="course" element={<CourseHubPage />} />
          <Route path="course/:chapterId" element={<ChapterPage />} />

          <Route path="start" element={<StartGuidePage />} />
          <Route path="map" element={<MapPage />} />
          <Route path="stub/:nodeId" element={<StubPage />} />

          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
