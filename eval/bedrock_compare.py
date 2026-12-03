# ============================================================
#  Bedrock KB でRAG → 同じ物差し(30問・文章化正解・同じRagas)で評価
#
#  設計（フェアな比較のため）:
#   - 検索 : Bedrock Knowledge Base（マネージド埋め込み＋ハイブリッド検索）で top-10
#   - 生成 : ローカルと"同じ厳密型プロンプト"で Claude Sonnet 4.6 に投げる
#   → 埋め込み+ストア+LLM の違いだけが変数（プロンプトは固定＝交絡を排除）
#   - リランカーは両者とも無し（ローカルに合わせる）
#
#  前提:
#   - pip install boto3 （未導入なら）
#   - aws configure 済み（CLIと同じ認証情報を boto3 が使う）
#   - OPENAI_API_KEY をセット済み（Ragasの判定用。ローカル評価と同じ）
#   - test_data は test_data_30.py（test_data_30.json）から読み込む（★v2 文章化版＝共通の物差し）
# ============================================================

import os
import time

import boto3
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_correctness,
    answer_relevancy,
    context_precision,
    context_recall,
)

from test_data_30 import test_data  # 評価用30問（test_data_30.json から読み込み）

# ---- 設定（環境変数で上書き可。ID・モデルは直書きしない）----
REGION = os.environ.get("AWS_REGION", "us-east-1")
KB_ID = os.environ.get(
    "BEDROCK_KB_ID", "XXXXXXXXXX"
)  # KB IDは環境変数 BEDROCK_KB_ID で渡す
GEN_MODEL = os.environ.get(
    "BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-4-6"
)  # 推論プロファイルID
TOP_K = 10  # ローカルと合わせる

# ---- ローカルと完全に同じ「厳密型」システムプロンプト ----
SYSTEM_PROMPT = (
    "You are a precise assistant that answers strictly based on the provided context.\n"
    "Answer the user's question in Japanese, using ONLY the information in the context below.\n"
    "Do NOT use your own external knowledge or add general explanations not found in the context.\n"
    "If the answer is not found in the context, respond exactly with: "
    "「提供された資料には記載がありません。」\n\n"
    "Context:\n{context}"
)

agent_rt = boto3.client("bedrock-agent-runtime", region_name=REGION)  # 検索用
runtime = boto3.client("bedrock-runtime", region_name=REGION)  # 生成用


def retrieve_contexts(question, k=TOP_K):
    """Bedrock KB からハイブリッド検索で top-k チャンクを取得"""
    resp = agent_rt.retrieve(
        knowledgeBaseId=KB_ID,
        retrievalQuery={"text": question},
        retrievalConfiguration={
            "vectorSearchConfiguration": {
                "numberOfResults": k,
                "overrideSearchType": "HYBRID",  # ← ハイブリッド検索
            }
        },
    )
    return [r["content"]["text"] for r in resp.get("retrievalResults", [])]


def generate_answer(question, contexts):
    """ローカルと同じ厳密プロンプトで Sonnet 4.6 に生成させる"""
    ctx = "\n\n".join(contexts) if contexts else "（該当なし）"
    resp = runtime.converse(
        modelId=GEN_MODEL,
        system=[{"text": SYSTEM_PROMPT.format(context=ctx)}],
        messages=[{"role": "user", "content": [{"text": question}]}],
        inferenceConfig={"temperature": 0, "maxTokens": 1024},
    )
    return resp["output"]["message"]["content"][0]["text"].strip()


def call_with_retry(fn, *args, tries=5, wait=3):
    """新規アカウントはスロットリングしやすいので簡易リトライ"""
    for i in range(tries):
        try:
            return fn(*args)
        except Exception as e:
            if i == tries - 1:
                raise
            print(f"  retry {i+1}/{tries}: {type(e).__name__} → {wait}s待機")
            time.sleep(wait)


# ---- 30問を実行 ----
rows = []
t0 = time.time()
for i, item in enumerate(test_data, 1):
    q = item["question"]
    gt = item["ground_truth"]
    ctxs = call_with_retry(retrieve_contexts, q)
    ans = call_with_retry(generate_answer, q, ctxs)
    rows.append({"question": q, "answer": ans, "contexts": ctxs, "ground_truth": gt})
    print(f"[{i:>2}/30] {q[:24]}… → {ans[:30]}…")
    time.sleep(0.5)  # 軽くレート緩和
print(f"\n生成完了：{time.time()-t0:.1f}秒")

# ---- Ragas 評価（ローカルと同じ5指標）----
dataset = Dataset.from_list(rows)
result = evaluate(
    dataset,
    metrics=[
        faithfulness,
        context_recall,
        context_precision,
        answer_correctness,
        answer_relevancy,
    ],
)
print("\n=== Bedrock（Sonnet 4.6 + KBハイブリッド）===")
print(result)

# ---- 保存＆難易度別 ----
df = result.to_pandas()
df.to_csv("bedrock_evaluation_result.csv", index=False, encoding="utf-8-sig")
print("保存: bedrock_evaluation_result.csv")

cat = ["単純抽出"] * 10 + ["推論"] * 10 + ["統合"] * 10  # test_dataの並び順
df["難易度"] = cat[: len(df)]
print(
    df.groupby("難易度")[
        [
            "answer_correctness",
            "faithfulness",
            "answer_relevancy",
            "context_recall",
            "context_precision",
        ]
    ]
    .mean()
    .round(3)
)
