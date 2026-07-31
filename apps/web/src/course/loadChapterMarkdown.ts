/**
 * 静态打包各章 md（Vite ?raw）。
 * 新增章节：在 docs/chapters 建文件 + 此处加一行 import。
 */
import C01 from "@chapters/C01_why-gpt-spits-tokens.md?raw";
import C02 from "@chapters/C02_forward-pass.md?raw";
import C03 from "@chapters/C03_math-toolbox-1.md?raw";
import C04 from "@chapters/C04_vocab.md?raw";
import C05 from "@chapters/C05_counts.md?raw";
import C06 from "@chapters/C06_bigram-birthday.md?raw";
import C07 from "@chapters/C07_temperature.md?raw";
import C08 from "@chapters/C08_checkpoint-generate.md?raw";
import C09 from "@chapters/C09_perceptron-playground.md?raw";
import C10 from "@chapters/C10_mlp-layer.md?raw";
import C11 from "@chapters/C11_loss-gradient.md?raw";
import C12 from "@chapters/C12_train-loop.md?raw";
import C13 from "@chapters/C13_lm-meet.md?raw";
import C14 from "@chapters/C14_dot-product.md?raw";
import C15 from "@chapters/C15_embeddings.md?raw";
import C16 from "@chapters/C16_rnn.md?raw";
import C17 from "@chapters/C17_attention-idea.md?raw";
import C18 from "@chapters/C18_enc-dec-contrast.md?raw";
import C19 from "@chapters/C19_checkpoint-why-tf.md?raw";
import C20 from "@chapters/C20_transformer-block.md?raw";
import C21 from "@chapters/C21_self-attention.md?raw";
import C22 from "@chapters/C22_causal-mask.md?raw";
import C23 from "@chapters/C23_depth-heads.md?raw";
import C24 from "@chapters/C24_logits-pick.md?raw";
import C25 from "@chapters/C25_checkpoint-shape.md?raw";
import C26 from "@chapters/C26_train-tiny.md?raw";
import C27 from "@chapters/C27_train-checkpoint.md?raw";
import C28 from "@chapters/C28_model-pack.md?raw";
import C29 from "@chapters/C29_explainer-pack.md?raw";
import C30 from "@chapters/C30_data-card.md?raw";
import C31 from "@chapters/C31_bpe.md?raw";
import C32 from "@chapters/C32_train-medium.md?raw";
import C33 from "@chapters/C33_zh-pipeline.md?raw";
import C34 from "@chapters/C34_vertical.md?raw";
import C35 from "@chapters/C35_scale.md?raw";
import C36 from "@chapters/C36_lora.md?raw";
import C37 from "@chapters/C37_recap.md?raw";
import type { ChapterId } from "@/course/catalog";

const MAP: Record<ChapterId, string> = {
  C01,
  C02,
  C03,
  C04,
  C05,
  C06,
  C07,
  C08,
  C09,
  C10,
  C11,
  C12,
  C13,
  C14,
  C15,
  C16,
  C17,
  C18,
  C19,
  C20,
  C21,
  C22,
  C23,
  C24,
  C25,
  C26,
  C27,
  C28,
  C29,
  C30,
  C31,
  C32,
  C33,
  C34,
  C35,
  C36,
  C37,
};

export function loadChapterMarkdown(id: ChapterId): string {
  return MAP[id] ?? "";
}
