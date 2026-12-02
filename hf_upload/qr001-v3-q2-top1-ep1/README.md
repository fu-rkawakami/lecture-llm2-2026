---
base_model: Qwen/Qwen3.5-0.8B
base_model_relation: finetune
library_name: transformers
language:
  - ja
license: apache-2.0
---

# qr001-v3-q2-top1-ep1

LLM講座2 2026最終課題の日本語RAG向けに、元の質問と初回1位文書（アンカー）から2段目の追加検索クエリ（Q2）を生成するモデルです。追加の検索クエリが不要な場合は「なし」を返します。LoRAで2エポック追加学習したうち、1エポック目の差分をベースモデルの重みにマージしました。

## ベースモデル

`Qwen/Qwen3.5-0.8B` のリビジョン `2fc06364715b967f1860aea9cf38778875588b17` を使用しました。 [ベースモデル](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) · [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)

## 学習データの出典とライセンス

- JEMHopQA。複数段の質問と初回1位文書を対応付け、次の検索クエリを予測する事例に整形しました。 [出典](https://github.com/aiishii/JEMHopQA) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- TyDi QA（日本語・Primary Task）。単段質問を選別し、追加のクエリが不要な学習例に整形しました。 [出典](https://huggingface.co/datasets/google-research-datasets/tydiqa) · [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)
- NIILC QA。根拠の対応を確認できる単段質問を選別し、追加のクエリが不要な学習例に整形しました。 [出典](https://github.com/mynlp/niilc-qa) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- cl-nagoya/auto-wiki-qa。配布資料に対応付けた単段QAからルールベース検証済みの複数記事合成QAを構築し、追加クエリ生成および負例・不要判定の学習例に加工しました。 [出典](https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- 最終課題の配布チャンク（日本語Wikipedia由来）。本文と分割を保った配布チャンクを、根拠候補の検索と合成学習例の作成に使用しました。 [出典](https://huggingface.co/datasets/bumbuboon/llm-course-final-2026) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
