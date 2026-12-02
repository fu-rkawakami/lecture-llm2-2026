---
base_model: BAAI/bge-m3
base_model_relation: finetune
library_name: transformers
language:
  - ja
license: mit
---

# et002-bge

LLM講座2 2026最終課題の日本語RAG向けに、BGE-M3をLoRAで追加学習し、差分を元の重みにマージした密ベクトル検索用モデルです。

## 使用方法

質問と文書は接頭辞を付けずに入力します。文書は記事名と本文を改行で連結し、CLS poolingとL2正規化を検索と索引作成で共通して使います。

## ベースモデル

`BAAI/bge-m3` のリビジョン `5617a9f61b028005a4858fdac845db406aefb181` を使用しました。 [ベースモデル](https://huggingface.co/BAAI/bge-m3/tree/5617a9f61b028005a4858fdac845db406aefb181) · [MIT](https://opensource.org/license/mit)

## 学習データの出典とライセンス

- JSQuAD（JGLUE）。質問と資料を対応付け、検索エンコーダの学習用に選別・整形しました。 [出典](https://github.com/yahoojapan/JGLUE) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- cl-nagoya/auto-wiki-qa。質問と資料を対応付け、検索エンコーダの学習用に選別・整形しました。 [出典](https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- 最終課題の配布チャンク（日本語Wikipedia由来）。本文と分割を保った配布チャンクを候補資料とし、学習用の正例・負例の組を作成しました。 [出典](https://huggingface.co/datasets/bumbuboon/llm-course-final-2026) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
