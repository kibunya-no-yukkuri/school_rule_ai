import json
import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

ALLOWED_EXTENSIONS = ["pdf", "txt", "md", "json"]

# ページ設定
st.set_page_config(page_title="校則AI αasystem", page_icon="🏫")

# サイドバーでモード・APIキー・ファイルを設定
with st.sidebar:
    st.header("設定")
    mode = st.radio(
        "モードを選択",
        options=["校則モード", "自由資料モード"],
        help="校則モードは校則案内専用、自由資料モードはPDF・TXT・MD・JSONの各種資料に対応します。",
    )
    groq_api_key = st.text_input("Groq APIキーを入力", type="password")

    if mode == "校則モード":
        uploaded_file = st.file_uploader(
            "校則ファイルをアップロード", type=ALLOWED_EXTENSIONS
        )
    else:
        uploaded_file = st.file_uploader(
            "資料ファイルをアップロード（PDF / TXT / MD / JSON）",
            type=ALLOWED_EXTENSIONS,
        )

# モード変更時にチャット履歴をクリア
if "current_mode" not in st.session_state:
    st.session_state.current_mode = mode
    st.session_state.messages = []
elif st.session_state.current_mode != mode:
    st.session_state.current_mode = mode
    st.session_state.messages = []

# 画面タイトルの切替
if mode == "校則モード":
    st.title("校則AI")
    st.caption("アップロードした校則データに基づいて回答します。")
else:
    st.title("資料参照AI（自由資料モード）")
    st.caption("PDF・テキスト・Markdown・JSONなどの資料に基づいて回答します。")


def load_json_documents(tmp_path: str, source_name: str) -> list[Document]:
    with open(tmp_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # リスト形式の場合は要素ごとに分割しやすくし、それ以外は整形して1件にまとめる
    if isinstance(data, list):
        docs = []
        for idx, item in enumerate(data):
            formatted = json.dumps(item, ensure_ascii=False, indent=2)
            docs.append(
                Document(
                    page_content=formatted,
                    metadata={"source": source_name, "index": idx},
                )
            )
        return docs

    formatted = json.dumps(data, ensure_ascii=False, indent=2)
    return [Document(page_content=formatted, metadata={"source": source_name})]


# ファイル形式に応じた読み込みとデータベース化（キャッシュ化）
@st.cache_resource(show_spinner="ファイルデータを解析・データベース化しています...")
def build_retriever(file_name: str, file_bytes: bytes):
    suffix = os.path.splitext(file_name)[1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        tmp_file.write(file_bytes)
        tmp_path = tmp_file.name

    try:
        if suffix == ".pdf":
            loader = PyPDFLoader(tmp_path)
            raw_documents = loader.load()
        elif suffix == ".json":
            raw_documents = load_json_documents(tmp_path, file_name)
        else:
            loader = TextLoader(tmp_path, encoding="utf-8")
            raw_documents = loader.load()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400, chunk_overlap=40
    )
    documents = text_splitter.split_documents(raw_documents)

    embeddings = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-small")
    vector_store = Chroma.from_documents(documents, embeddings)
    return vector_store.as_retriever(search_kwargs={"k": 5})


# モードに応じたプロンプト生成
def get_prompt(selected_mode: str) -> ChatPromptTemplate:
    if selected_mode == "校則モード":
        return ChatPromptTemplate.from_template("""
あなたは学校の校則マスターです。必ず提供された【校則の抜粋】だけに基づいて質問に答えてください。
【校則の抜粋】に答えが載っていない場合は、知ったかぶりをせず「校則には記載がありません。先生に確認してください」と答えてください。
また、校則以外の質問に関しては簡潔に返答してください。

【校則の抜粋】:
{context}

質問: {question}
答え:""")

    return ChatPromptTemplate.from_template("""
あなたは提供された【資料の抜粋】をもとに質問へ答えるアシスタントです。
【資料の抜粋】に書かれている事実を優先して正確に答えてください。
資料に該当する情報がない場合は、推測で断定せず「提供された資料には記載がありません」と伝えてください。

【資料の抜粋】:
{context}

質問: {question}
答え:""")


# メイン画面の制御
if not groq_api_key or not uploaded_file:
    st.info(
        "左側のサイドバーから「Groq APIキー」の入力と「対象ファイル（PDF / TXT / MD / JSON）」のアップロードを行ってください。"
    )
else:
    retriever = build_retriever(uploaded_file.name, uploaded_file.getvalue())

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        groq_api_key=groq_api_key,
        temperature=0,
    )

    prompt = get_prompt(mode)

    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # チャット履歴の表示
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # ユーザーの質問受付
    placeholder_text = (
        "校則について質問を入力してください..."
        if mode == "校則モード"
        else "アップロードした資料について質問を入力してください..."
    )
    if question := st.chat_input(placeholder_text):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("データを確認中..."):
                reply = rag_chain.invoke(question)
                st.markdown(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
