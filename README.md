# LLM講座2 2026 最終課題 提出物

大規模言語モデル講座2（2026）最終課題の提出コードおよび学習コード一式です（最終スコア `0.77907`／Tesla T4 通し実行 `138分33秒`・再計測 `118分02秒`）。手法・実験・結果の詳細は別途提出する最終レポートをご参照ください。

---

## ディレクトリ構成

| パス | 内容 |
|---|---|
| `llm2_my_rag.ipynb` | 最終提出用 RAG 推論ノートブック（公開用にセル出力・実行情報を除去済み） |
| `submit_tools/` | 推論ランタイム（`submission_runtime.py`）・記事ホップ検索・共通補助モジュール |
| `notebooks/` | エンコーダ・リランカー・回答器1段目等の学習・索引作成・データ準備ノートブック（公開用にセル出力・実行情報を除去済み） |
| `scripts/` | 規則ベースの複数記事 QA 合成および各採用モデルの学習実行スクリプト |
| `encoder_tools/`, `eval_tools/`, `experiment_tools/`, `lora_tools/`, `rerank_tools/`, `retrieval_tools/`, `rewrite_tools/` | 学習・評価・データ監査用ライブラリ群 |
| `hf_upload/` | Hugging Face 採用8モデル分のモデルカード（`README.md`） |

※エンコーダ学習・索引ノート実行時は、講座配布の `rag_baseline.ipynb` を作業フォルダ直下に配置してください。

---

## 採用8モデル一覧

| 項番 | モデル | ベースモデル | HF 固定リビジョン |
|---|---|---|---|
| E1 | `et002` | `cl-nagoya/ruri-v3-310m` | [`raitakawakami/et002@52b8594`](https://huggingface.co/raitakawakami/et002/tree/52b8594cb13dcbc85dba2aaac7f2e4a6bee63fb6) |
| E2 | `et005_ruri_full` | `cl-nagoya/ruri-v3-310m` | [`raitakawakami/et005-ruri-full@34be733`](https://huggingface.co/raitakawakami/et005-ruri-full/tree/34be7330acecab245fb4d893e2f6e208b1b3ce73) |
| E3 | `et002_BGE` | `BAAI/bge-m3` | [`raitakawakami/et002-bge@0628967`](https://huggingface.co/raitakawakami/et002-bge/tree/0628967970ab67a9e23338317eb231f77f80a282) |
| R3 | `rt009_Ruri` | `cl-nagoya/ruri-v3-reranker-310m` | [`raitakawakami/rt009-ruri-full@cfd93cc`](https://huggingface.co/raitakawakami/rt009-ruri-full/tree/cfd93cc7c6a499fd72c90a8ce38f82d152c748a4) |
| R4 | `rt009_Qwen` | `Qwen/Qwen3-Reranker-0.6B` | [`raitakawakami/rt009-qwen-full@6fadb82`](https://huggingface.co/raitakawakami/rt009-qwen-full/tree/6fadb8206254a3672b26d18e8ccc0f6ecbf3ee9f) |
| Q1 | `qd001` | `Qwen/Qwen3.5-0.8B` | [`raitakawakami/qd001-full-ep2@4e5aa1e`](https://huggingface.co/raitakawakami/qd001-full-ep2/tree/4e5aa1e1d5700e37720a2ca5bd07d66d0695daf4) |
| Q2 | `qr001（v3_top1）` | `Qwen/Qwen3.5-0.8B` | [`raitakawakami/qr001-v3-q2-top1-ep1@8a04307`](https://huggingface.co/raitakawakami/qr001-v3-q2-top1-ep1/tree/8a043074079c6997e7def0b11dc184b2ae9e94f0) |
| G1 | `lt013（3seed）` | `Qwen/Qwen3.5-0.8B` | [`raitakawakami/lt013-full-3seed-ep2@e27491a`](https://huggingface.co/raitakawakami/lt013-full-3seed-ep2/tree/e27491a29766101a9c158f1bfb20a78bbd824859) |

---

## 使用モデル・データセットのライセンス

### ベースモデル

| モデル | 用途 | ライセンス | 出典 |
|---|---|---|---|
| `cl-nagoya/ruri-v3-310m` | 検索エンコーダ基盤（`et002`, `et005_ruri_full`・未学習検索） | Apache-2.0 | [Hugging Face](https://huggingface.co/cl-nagoya/ruri-v3-310m) |
| `cl-nagoya/ruri-v3-reranker-310m` | リランカー基盤（`rt009_Ruri`・Step 6.1/6.3 未学習リランカー） | Apache-2.0 | [Hugging Face](https://huggingface.co/cl-nagoya/ruri-v3-reranker-310m) |
| `BAAI/bge-m3` | 検索エンコーダ基盤（`et002_BGE`） | MIT | [Hugging Face](https://huggingface.co/BAAI/bge-m3) |
| `BAAI/bge-reranker-v2-m3` | Step 6.1 未学習リランカー | Apache-2.0 | [Hugging Face](https://huggingface.co/BAAI/bge-reranker-v2-m3) |
| `Qwen/Qwen3-Reranker-0.6B` | リランカー基盤（`rt009_Qwen`・教師モデル `rt008_Qwen`） | Apache-2.0 | [Hugging Face](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) |
| `Qwen/Qwen3.5-0.8B` | クエリ分解・書換・回答生成（`qd001`, `qr001`, `lt013`）・初期単段QA合成（`synth_v1`） | Apache-2.0 | [Hugging Face](https://huggingface.co/Qwen/Qwen3.5-0.8B) |

### データセット・コーパス

| データセット・コーパス | 用途 | ライセンス | 出典 |
|---|---|---|---|
| 最終課題配布チャンク（日本語Wikipedia由来） | 検索対象コーパス・規則ベース複数記事QA合成元 | CC BY-SA 4.0 | [`bumbuboon/llm-course-final-2026`](https://huggingface.co/datasets/bumbuboon/llm-course-final-2026) |
| JSQuAD（JGLUE） | エンコーダ・回答器1段目（`lt001`）・単段ガード学習 | CC BY-SA 4.0 | [`yahoojapan/JGLUE`](https://github.com/yahoojapan/JGLUE) |
| `cl-nagoya/auto-wiki-qa` | エンコーダ・`lt001`・規則ベース複数記事QA連結素材 | CC BY-SA 4.0 | [`cl-nagoya/auto-wiki-qa`](https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) |
| JEMHopQA | 複数記事検索・条件付きリランク・`Q1`/`Q2`・回答生成 | CC BY-SA 4.0 | [`aiishii/JEMHopQA`](https://github.com/aiishii/JEMHopQA) |
| JaQuAD | 条件付きリランク・`Q1`・回答生成 | CC BY-SA 3.0 Unported | [`SkelterLabsInc/JaQuAD`](https://github.com/SkelterLabsInc/JaQuAD) |
| TyDi QA（日本語・Primary Task） | エンコーダ評価・条件付きリランク・`Q1`・回答生成 | Apache-2.0 | [`google-research-datasets/tydiqa`](https://huggingface.co/datasets/google-research-datasets/tydiqa) |
| NIILC QA | エンコーダ評価・条件付きリランク単段ガード・回答生成 | CC BY-SA 4.0 | [`mynlp/niilc-qa`](https://github.com/mynlp/niilc-qa) |
