# ============================================================================
#  ローカルRAG システム本体（Streamlit / ハイブリッド検索→リランク→生成→根拠・確信度）
#  このファイルは notebooks/local_rag_demo.ipynb が %%writefile で生成するものと同一。
#  GitHub上で読みやすいよう単体でも配置。実行は同ノートブック（Colab）を参照。
# ============================================================================

# ローカル完全版 RAG（ハイブリッド検索＋リランカー＋計測＋確信度）／ langchain・chromadb 非依存
import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
import re
import json
import time
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st
import ollama

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from janome.tokenizer import Tokenizer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ----------------------------------------------------------------------------
#  設定（config.json に外出し。無ければ既定値にフォールバックして動く）
# ----------------------------------------------------------------------------
_DEFAULTS = {
    "llm_model": "qwen3:14b",
    "embed_model": "sentence-transformers/all-mpnet-base-v2",  # 評価版の既定
    "rerank_model": "BAAI/bge-reranker-v2-m3",
    "fetch_k": 30,
    "rerank_top_n": 5,
    "chunk_size": 1000,
    "chunk_overlap": 200,
    "max_tokens": 600,  # 生成の上限（暴走防止）
    "usdjpy": 150.0,  # 以下はコスト換算（参考表示）
    "cloud_label": "Groq gpt-oss-120b",
    "cloud_in_usd_1m": 0.15,
    "cloud_out_usd_1m": 0.60,
}


def _load_config():
    """config.json があれば読み込み、無ければ既定値を使う（どの環境でも動くように）。"""
    cfg = dict(_DEFAULTS)
    try:
        path = Path(__file__).with_name("config.json")
        if path.exists():
            cfg.update(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        pass  # 壊れていても既定値で動かす
    return cfg


_CFG = _load_config()
LLM_MODEL = _CFG["llm_model"]
EMBED_MODEL = _CFG["embed_model"]
RERANK_MODEL = _CFG["rerank_model"]
FETCH_K = _CFG["fetch_k"]
RERANK_TOP_N = _CFG["rerank_top_n"]
CHUNK_SIZE = _CFG["chunk_size"]
CHUNK_OVER = _CFG["chunk_overlap"]
MAX_TOKENS = _CFG["max_tokens"]
USDJPY = _CFG["usdjpy"]
CLOUD_LABEL = _CFG["cloud_label"]
CLOUD_IN_USD_1M = _CFG["cloud_in_usd_1m"]
CLOUD_OUT_USD_1M = _CFG["cloud_out_usd_1m"]


# ----------------------------------------------------------------------------
#  システムプロンプト（評価版と同一：日本語・厳密モード）
# ----------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "あなたは、提供された文脈だけに基づいて答えるアシスタントです。\n"
    "以下のルールを厳格に守ってください。\n"
    "1. 回答は、質問に直接答える簡潔なもの（1〜2文）にする。\n"
    "2. 文脈に『ラベル: 数値』や『項目: 数値』の形で明記があれば、その数値をそのまま答える。数値を推測で作らない。\n"
    "3. 候補が複数あるときは質問の語に最も一致する項目を選ぶ。『最も多い/最大』と問われたら数値が最大のものを答える。\n"
    "4. 文脈に無い一般知識・背景説明・推測を加えない。答えが無ければ『提供された資料には記載がありません。』とだけ答える。\n"
    "5. 回答の最後に必ず1行、確信度を付ける：『確信度: 高』『確信度: 中』『確信度: 低』。\n"
    "【良い例】\n質問：会員数は？（文脈に『会員数: 1,200人』とある）\n回答：1,200人です。\n確信度: 高\n\n"
    "【悪い例（禁止）】\n質問：会員数は？\n回答：数百〜数千人と推測されます。（文脈の数値を無視して推測）\n\n"
    "文脈：\n{context}"
)


# ----------------------------------------------------------------------------
#  重いモデルはプロセス内で1回だけロード
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="埋め込みモデルを読み込み中…")
def load_embedder():
    m = SentenceTransformer(EMBED_MODEL)
    # GPUがあれば半精度(fp16)にして高速化（失敗時はそのまま）
    try:
        import torch

        if torch.cuda.is_available():
            m = m.half()
    except Exception:
        pass
    return m


@st.cache_resource(show_spinner="リランカーを読み込み中…")
def load_reranker():
    return CrossEncoder(RERANK_MODEL)


_jt = Tokenizer()


def _ja_tokenize(text: str):
    return [t.surface for t in _jt.tokenize(text)]


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


# ----------------------------------------------------------------------------
#  インデックス構築（チャンク分割 → 埋め込み & BM25）
# ----------------------------------------------------------------------------
def build_index(source_text: str):
    t_start = time.perf_counter()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVER
    )
    chunks = [c for c in splitter.split_text(source_text) if c.strip()]
    if not chunks:
        return None

    embedder = load_embedder()  # 初回のみモデルをロード（2回目以降は即時）

    t0 = time.perf_counter()
    emb = embedder.encode(
        chunks,
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    emb = emb.astype(np.float32)  # 検索時のdtype不一致を防ぐ
    t_emb = time.perf_counter() - t0

    t1 = time.perf_counter()
    bm25 = BM25Okapi([_ja_tokenize(c) for c in chunks])
    t_bm = time.perf_counter() - t1

    build = {
        "n": len(chunks),
        "emb_sec": t_emb,
        "bm25_sec": t_bm,
        "total_sec": time.perf_counter() - t_start,  # 初回はモデル読込を含む
    }
    return {"chunks": chunks, "emb": emb, "bm25": bm25, "build": build}


# ----------------------------------------------------------------------------
#  検索（BM25上位30 ∪ ベクトル上位30 → リランカーで上位10）
# ----------------------------------------------------------------------------
def retrieve(index, query: str):
    chunks = index["chunks"]

    # ベクトル（cosine）
    embedder = load_embedder()
    qv = embedder.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0]
    vscores = index["emb"] @ qv
    vtop = np.argsort(-vscores)[:FETCH_K].tolist()

    # BM25
    bscores = index["bm25"].get_scores(_ja_tokenize(query))
    btop = np.argsort(-bscores)[:FETCH_K].tolist()

    # 和集合（重複排除・順序維持）
    cand = list(dict.fromkeys(vtop + btop))

    # リランカーで上位10
    reranker = load_reranker()
    pairs = [[query, chunks[i]] for i in cand]
    rscores = reranker.predict(pairs)
    order = np.argsort(-np.asarray(rscores))[:RERANK_TOP_N].tolist()
    return [chunks[cand[i]] for i in order]


# ----------------------------------------------------------------------------
#  生成（ollama 直叩き・think=False で思考オフ）
# ----------------------------------------------------------------------------
def _get(resp, key):
    if isinstance(resp, dict):
        return resp.get(key)
    return getattr(resp, key, None)


def generate(context: str, question: str):
    sys_msg = SYSTEM_PROMPT.format(context=context)
    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": question},
    ]
    opts = {"temperature": 0, "num_predict": MAX_TOKENS}
    try:
        resp = ollama.chat(
            model=LLM_MODEL, messages=msgs, think=False, keep_alive=-1, options=opts
        )
    except TypeError:
        # 古い ollama-python（think未対応）→ /no_think を使う
        msgs[-1]["content"] = question + " /no_think"
        resp = ollama.chat(model=LLM_MODEL, messages=msgs, keep_alive=-1, options=opts)

    msg = _get(resp, "message")
    content = msg["content"] if isinstance(msg, dict) else msg.content
    answer = _strip_think(content or "")
    in_tok = int(_get(resp, "prompt_eval_count") or 0)
    out_tok = int(_get(resp, "eval_count") or 0)
    return answer, in_tok, out_tok


def answer_question(index, question: str):
    t0 = time.perf_counter()
    docs = retrieve(index, question)
    t_ret = time.perf_counter() - t0

    context = "\n\n--- Code Chunk ---\n\n".join(docs)

    t1 = time.perf_counter()
    answer, in_tok, out_tok = generate(context, question)
    t_gen = time.perf_counter() - t1

    stats = {
        "retrieve_sec": t_ret,
        "generate_sec": t_gen,
        "total_sec": t_ret + t_gen,
        "in_tok": in_tok,
        "out_tok": out_tok,
        "total_tok": in_tok + out_tok,
    }
    return answer, docs, stats


def _cloud_equiv_jpy(in_tok, out_tok):
    usd = in_tok / 1_000_000 * CLOUD_IN_USD_1M + out_tok / 1_000_000 * CLOUD_OUT_USD_1M
    return usd * USDJPY


def show_build_result(index):
    """解析（インデックス構築）の計測を表示。"""
    if not index:
        st.warning("内容が空か、チャンクを作れませんでした。")
        return
    b = index["build"]
    st.success(
        f"準備完了（{b['n']} チャンク／解析 {b['total_sec']:.1f} 秒）。下で質問できます。"
    )
    st.caption(
        f"内訳: 埋め込み {b['emb_sec']:.1f}s ・ BM25 {b['bm25_sec']:.1f}s"
        "（※初回はモデル読込を含むため長め。2回目以降の解析はこれより速くなります）"
    )


# ----------------------------------------------------------------------------
#  Kaggleノートブック取得（URL取得モードの一例・任意）
#  ※ 認証は環境変数 KAGGLE_USERNAME / KAGGLE_KEY か ~/.kaggle/kaggle.json。直書き禁止。
# ----------------------------------------------------------------------------
def fetch_kaggle_source(url: str) -> str:
    import subprocess
    import glob
    import nbformat
    from nbconvert import PythonExporter

    m = re.search(r"kaggle\.com/code/([^/]+)/([^/?#]+)", url)
    if not m:
        raise ValueError(
            "KaggleのコードURL（.../code/ユーザー/スラッグ）を入力してください。"
        )
    ref = f"{m.group(1)}/{m.group(2)}"
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(
            ["kaggle", "kernels", "pull", ref, "-p", d, "-m"],
            check=True,
            capture_output=True,
            text=True,
        )
        nbs = glob.glob(os.path.join(d, "*.ipynb"))
        if nbs:
            nb = nbformat.read(nbs[0], as_version=4)
            body, _ = PythonExporter().from_notebook_node(nb)
            return body
        pys = glob.glob(os.path.join(d, "*.py"))
        if pys:
            with open(pys[0], encoding="utf-8") as f:
                return f.read()
    raise RuntimeError("ノートブックの取得に失敗しました。")


# ============================================================================
#  UI
# ============================================================================
st.set_page_config(page_title="ローカル根拠明示AI", page_icon="", layout="wide")

st.title("ローカル・ドキュメント / コード解説AI")
st.write(
    "社内のドキュメントやコードを読み込み、根拠（参照箇所）を示しながら解説"
    "すべて完全ローカル実行（データは外部に送信されません）。"
)
with st.sidebar:
    st.header("エンジン")
    st.markdown(
        f"- LLM: `{LLM_MODEL}`（ローカル）\n"
        f"- 検索: ハイブリッド(BM25+ベクトル)\n"
        f"- リランカー: `{RERANK_MODEL}`（{FETCH_K*2}→{RERANK_TOP_N}）\n"
        f"- 埋め込み: `{EMBED_MODEL}`"
    )
    st.caption("※ 外部API不使用／トークン課金なし（電気代のみ）")

if "index" not in st.session_state:
    st.session_state.index = None

# --- 入力 ---
tab_url, tab_paste, tab_file = st.tabs(["URLから取得", "貼り付け", "変換済みファイル"])

with tab_url:
    url = st.text_input(
        "ソースURL", placeholder="https://www.kaggle.com/code/ユーザー/スラッグ"
    )
    if st.button("取得して解説を準備", key="build_url"):
        try:
            with st.spinner("取得中…"):
                src = fetch_kaggle_source(url)
            with st.spinner("インデックス構築中…"):
                st.session_state.index = build_index(src)
            show_build_result(st.session_state.index)
        except Exception as e:
            st.error(f"取得に失敗: {e}")

with tab_paste:
    pasted = st.text_area("ここにドキュメント / コードを貼り付け", height=220)
    if st.button("この内容で解説を準備", key="build_paste"):
        if pasted.strip():
            with st.spinner("インデックス構築中…"):
                st.session_state.index = build_index(pasted)
            show_build_result(st.session_state.index)
        else:
            st.warning("内容が空です。")

with tab_file:
    fpath = st.text_input(
        "テキストファイルのパス", value="multimodal_source.txt", key="mm_path"
    )
    if st.button("ファイルを読み込んで解説を準備", key="build_file"):
        try:
            with open(fpath, encoding="utf-8") as f:
                content = f.read()
            with st.spinner("インデックス構築中…"):
                st.session_state.index = build_index(content)
            show_build_result(st.session_state.index)
        except Exception as e:
            st.error(f"読み込み失敗: {e}")

st.divider()

# --- 質問 ---
st.subheader("質問")
if "user_q" not in st.session_state:
    st.session_state.user_q = ""

presets = [
    "この資料の全体像を要約して",
    "重要なポイントを3つ挙げて",
    "使われている手法とその理由を説明して",
]
cols = st.columns(len(presets))
for i, p in enumerate(presets):
    if cols[i].button(p, key=f"preset_{i}"):
        st.session_state.user_q = p

user_q = st.text_input("自由に質問を入力", key="user_q")

if st.button("回答する", type="primary"):
    if st.session_state.index is None:
        st.warning("先に上のタブで『解説を準備』を実行してください。")
    elif not user_q.strip():
        st.warning("質問を入力してください。")
    else:
        with st.spinner("検索 → リランク → 生成…"):
            answer, docs, stats = answer_question(st.session_state.index, user_q)

        st.markdown("### 回答")
        st.write(answer)

        st.markdown("### 計測")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "回答時間",
            f"{stats['total_sec']:.1f} 秒",
            help=f"検索 {stats['retrieve_sec']:.1f}s / 生成 {stats['generate_sec']:.1f}s",
        )
        c2.metric("入力トークン", f"{stats['in_tok']:,}")
        c3.metric("出力トークン", f"{stats['out_tok']:,}")
        c4.metric("コスト", "¥0", help="完全ローカル実行・外部課金なし")

        cloud_jpy = _cloud_equiv_jpy(stats["in_tok"], stats["out_tok"])
        st.caption(
            f"参考: 同じ {stats['total_tok']:,} トークンをクラウドAPI"
            f"（{CLOUD_LABEL}, 入力 ${CLOUD_IN_USD_1M}/出力 ${CLOUD_OUT_USD_1M} per 1M, "
            f"為替 ¥{USDJPY:.0f}）で処理した場合の概算 ≈ **¥{cloud_jpy:.4f} /クエリ**"
            "（＋データが外部へ送信される）。本アプリはこれが ¥0・送信なし。"
        )

        with st.expander(
            f"参照した根拠（リランク後 上位{len(docs)}件）", expanded=False
        ):
            for i, d in enumerate(docs, 1):
                st.markdown(f"**[{i}]**")
                st.code(d[:800])
