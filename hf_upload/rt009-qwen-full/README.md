---
base_model: Qwen/Qwen3-Reranker-0.6B
base_model_relation: finetune
library_name: transformers
language:
  - ja
license: apache-2.0
---

# rt009_Qwen_full

LLM講座2 2026最終課題の日本語RAG向けのリランカーです。先行のリランカーで絞った資料を、質問と先に取得した根拠を入力として再採点します。LoRAで追加学習し、差分を元の重みにマージしました。

## ベースモデル

`Qwen/Qwen3-Reranker-0.6B` のリビジョン `e61197ed45024b0ed8a2d74b80b4d909f1255473` を使用しました。 [ベースモデル](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/tree/e61197ed45024b0ed8a2d74b80b4d909f1255473) · [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)

## 学習データの出典とライセンス

- JEMHopQA。複数段の質問と根拠資料を対応付け、検索候補とともに再順位付け用の学習例に整形しました。 [出典](https://github.com/aiishii/JEMHopQA) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- TyDi QA（日本語・Primary Task）。日本語の単段質問と根拠資料を対応付け、学習例に整形しました。 [出典](https://huggingface.co/datasets/google-research-datasets/tydiqa) · [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)
- NIILC QA。日本語の単段質問と根拠資料を対応付け、学習例に整形しました。 [出典](https://github.com/mynlp/niilc-qa) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- cl-nagoya/auto-wiki-qa。配布資料に対応付けた単段QAを組み合わせ、複数の資料を必要とする学習例に加工しました。 [出典](https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- 最終課題の配布チャンク（日本語Wikipedia由来）。本文と分割を保った配布チャンクを候補資料とし、その内容に基づく合成QAも学習に使用しました。 [出典](https://huggingface.co/datasets/bumbuboon/llm-course-final-2026) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
