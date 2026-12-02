---
base_model: Qwen/Qwen3.5-0.8B
base_model_relation: finetune
library_name: transformers
language:
  - ja
license: apache-2.0
---

# qd001_model_full — エポック2

LLM講座2 2026最終課題の日本語RAG向けに、初回検索候補からアンカーを選ぶための補助質問（Q1）を生成するモデルです。初回の候補は元の質問で取得し、Q1はその候補の並べ替えに使います。質問に分解が不要な場合は、その旨を返します。LoRAで追加学習し、エポック2の差分を元の重みにマージしました。

## ベースモデル

`Qwen/Qwen3.5-0.8B` のリビジョン `2fc06364715b967f1860aea9cf38778875588b17` を使用しました。 [ベースモデル](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) · [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)

## 学習データの出典とライセンス

- JEMHopQA。複数段の質問と根拠から、アンカー選択に使う補助質問の学習例を作成しました。 [出典](https://github.com/aiishii/JEMHopQA) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- JaQuAD。単段質問を選別し、分解が不要な学習例として整形しました。 [出典](https://github.com/SkelterLabsInc/JaQuAD) · [CC BY-SA 3.0 Unported](https://creativecommons.org/licenses/by-sa/3.0/)
- TyDi QA（日本語・Primary Task）。単段質問を選別し、分解が不要な学習例として整形しました。 [出典](https://huggingface.co/datasets/google-research-datasets/tydiqa) · [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)
- cl-nagoya/auto-wiki-qa。配布資料に対応付けた単段QAを組み合わせ、複数の資料を必要とする学習例に加工しました。 [出典](https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- 最終課題の配布チャンク（日本語Wikipedia由来）。本文と分割を保った配布チャンクを、根拠の対応付けと合成学習例の作成に利用しました。 [出典](https://huggingface.co/datasets/bumbuboon/llm-course-final-2026) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
