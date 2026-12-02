---
base_model: cl-nagoya/ruri-v3-310m
base_model_relation: finetune
library_name: transformers
language:
  - ja
license: apache-2.0
---

# et002

LLM講座2 2026最終課題の日本語RAG向けの埋め込みモデルです。検索クエリと根拠資料を近づけるようにRuriをLoRAで追加学習し、差分を元の重みにマージしました。

## 使用方法

質問の先頭に `検索クエリ: `、文書の先頭に `検索文書: ` を付けます。文書は記事名と本文を改行で連結し、検索と索引作成で同じモデルを使います。

## ベースモデル

`cl-nagoya/ruri-v3-310m` のリビジョン `18b60fb8c2b9df296fb4212bb7d23ef94e579cd3` を使用しました。 [ベースモデル](https://huggingface.co/cl-nagoya/ruri-v3-310m/tree/18b60fb8c2b9df296fb4212bb7d23ef94e579cd3) · [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)

## 学習データの出典とライセンス

- JSQuAD（JGLUE）。質問と資料を対応付け、検索エンコーダの学習用に選別・整形しました。 [出典](https://github.com/yahoojapan/JGLUE) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- cl-nagoya/auto-wiki-qa。質問と資料を対応付け、検索エンコーダの学習用に選別・整形しました。 [出典](https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- 最終課題の配布チャンク（日本語Wikipedia由来）。本文と分割を保った配布チャンクを候補資料とし、学習用の正例・負例の組を作成しました。 [出典](https://huggingface.co/datasets/bumbuboon/llm-course-final-2026) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
