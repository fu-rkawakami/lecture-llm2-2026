---
base_model: cl-nagoya/ruri-v3-reranker-310m
base_model_relation: finetune
library_name: transformers
language:
  - ja
license: apache-2.0
---

# rt009_Ruri_full

LLM講座2 2026最終課題の日本語RAG向けのリランカーです。質問と先に取得した根拠資料を手がかりに、次に必要な根拠候補を採点します。追加学習済みのQwen3リランカーのスコアを学習に用い、LoRAの差分は元の重みにマージしました。

## ベースモデル

`cl-nagoya/ruri-v3-reranker-310m` のリビジョン `2c23c61a90583f0348880a2ffb2d7fd29e2d14f1` を使用しました。 [ベースモデル](https://huggingface.co/cl-nagoya/ruri-v3-reranker-310m/tree/2c23c61a90583f0348880a2ffb2d7fd29e2d14f1) · [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)

## 学習データの出典とライセンス

- JEMHopQA。複数段の質問と根拠資料を対応付け、既知の根拠と次の候補資料の組に整形しました。 [出典](https://github.com/aiishii/JEMHopQA) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- TyDi QA（日本語・Primary Task）。日本語の単段質問と根拠資料を対応付け、学習例に整形しました。 [出典](https://huggingface.co/datasets/google-research-datasets/tydiqa) · [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)
- NIILC QA。日本語の単段質問と根拠資料を対応付け、学習例に整形しました。 [出典](https://github.com/mynlp/niilc-qa) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- cl-nagoya/auto-wiki-qa。配布資料に対応付けた単段QAを組み合わせ、複数の資料を必要とする学習例に加工しました。 [出典](https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- 最終課題の配布チャンク（日本語Wikipedia由来）。本文と分割を保った配布チャンクを候補資料とし、その内容に基づく合成QAも学習に使用しました。 [出典](https://huggingface.co/datasets/bumbuboon/llm-course-final-2026) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
