export type NodeStatus = "live" | "stub" | "planned";

export interface CurriculumNode {
  id: string;
  title: string;
  /** Short label for chips */
  shortTitle: string;
  chapter?: number;
  status: NodeStatus;
  /** Route path in the web app */
  path: string;
  summary: string;
  requires: string[];
  provides: string[];
  /** What a stub visitor should remember (for incomplete chapters) */
  rememberIfStub?: string[];
  /** Original tutorial anchors (human-readable) */
  tutorialRef?: string;
}

export interface CurriculumGraph {
  courseId: string;
  courseTitle: string;
  nodes: CurriculumNode[];
}
