---
base_model: Qwen/Qwen3.5-0.8B
base_model_relation: finetune
library_name: transformers
language:
  - ja
license: apache-2.0
---

# lt013-full-3seed-ep2

LLM講座2 2026最終課題の日本語RAG向けの回答生成モデルです。質問と実検索トップ10の検索資料に基づき、回答 `answer` と根拠を示す `chunk_id` をJSONで返します。`Qwen/Qwen3.5-0.8B` の追加学習済みモデル `lt001` を起点に、3つの乱数シード（seed 42 / 101 / 202）でそれぞれ2エポック LoRA 追加学習を行い、各シードのエポック2モデル重みを均等平均（Model Soup）したうえでベースモデルの重みにマージしました。

## ベースモデル

`Qwen/Qwen3.5-0.8B` のリビジョン `2fc06364715b967f1860aea9cf38778875588b17` を使用しました。 [ベースモデル](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) · [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)

## 学習データの出典とライセンス

- JSQuAD（JGLUE）。起点の `lt001` の学習用に条件で選別し、配布資料に対応付けたRAG形式に整形しました。 [出典](https://github.com/yahoojapan/JGLUE) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- cl-nagoya/auto-wiki-qa。起点の `lt001` ではRAG形式に整形し、今回の追加学習では単段QAを組み合わせた複数段の合成例にも使用しました。 [出典](https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- JEMHopQA。複数段の質問・回答と対応する根拠を選別し、RAG形式に整形しました。 [出典](https://github.com/aiishii/JEMHopQA) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- JaQuAD。質問と正解を配布資料に対応付け、単段のRAG学習例に整形しました。 [出典](https://github.com/SkelterLabsInc/JaQuAD) · [CC BY-SA 3.0 Unported](https://creativecommons.org/licenses/by-sa/3.0/)
- TyDi QA（日本語・Primary Task）。日本語の質問と根拠を配布資料に対応付け、単段のRAG学習例に整形しました。 [出典](https://huggingface.co/datasets/google-research-datasets/tydiqa) · [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)
- NIILC QA。根拠を対応付けられる事例を選び、単段のRAG学習例に整形しました。 [出典](https://github.com/mynlp/niilc-qa) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- 最終課題の配布チャンク（日本語Wikipedia由来）。本文と分割を保った配布チャンクを、`lt001` と今回の追加学習の根拠資料および合成学習例の作成に使用しました。 [出典](https://huggingface.co/datasets/bumbuboon/llm-course-final-2026) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
