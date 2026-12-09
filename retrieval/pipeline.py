import jieba,re
from rag_project.core.config import APP_DIR, settings
from langchain_community.retrievers import BM25Retriever
from sentence_transformers import CrossEncoder
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_classic.retrievers import EnsembleRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag_project.retrieval.chunk_expansion import ExpansionConfig, PageChunkIndex
from rag_project.retrieval.chunk_expansion import expand_adjacent_chunks as expand_page_chunks

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5",
    model_kwargs={
        "device": "cpu"
    },
    encode_kwargs={
        "normalize_embeddings": True  # 归一化处理
    }
)
reranker_model = CrossEncoder(
    "BAAI/bge-reranker-base",
    device="cpu",
    max_length=512
)
vector_store = Chroma(
    collection_name="Byd_RAG",
    embedding_function=embeddings,
    # Keep existing relative CHROMA_PATH overrides relative to the old launch directory.
    persist_directory=str((APP_DIR / "services" / settings.chroma_path).resolve())
)
# %%

#%%
## 文档加载
report_source = "../../langchain1.1+/my_knowledge/BYD_2024.pdf"
default_report = APP_DIR / "data" / "BYD_2024.pdf"
if settings.report_pdf_path:
    report_path = APP_DIR / settings.report_pdf_path
elif default_report.is_file():
    report_path = default_report
else:
    legacy_report = (APP_DIR / "services" / report_source).resolve()
    report_path = legacy_report if legacy_report.is_file() else default_report
loader = PyPDFLoader(
    file_path=str(report_path.resolve()),
    mode="page",
)
documents = loader.load()
for document in documents:
    document.metadata["source"] = report_source
print("加载完成")
# 文本切块
splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=120,
    add_start_index=True,
    separators=[
            "\n\n",
            "\n",
            "。",
            "！",
            "？",
            "；",
            "，",
            "、",
            "",
        ]
    )
chunks = splitter.split_documents(documents)

def format_docs(docs):
    if not docs:
        return "当前检索未找到相关年报资料。"
    return "\n\n".join(
        f"长度：{len(doc.page_content)}\n"
        f"来源：{doc.metadata.get('source', '未知')}\n"
        f"页码：{doc.metadata.get('page_label', '未知')}\n"
        f"内容：{doc.page_content}"
        for doc in docs
    )
#中文分词
def chinese_tokenize(text):
    words = jieba.lcut(text)

    return [
        word.lower()
        for word in words
        if word.strip()
        and re.search(r"[\u4e00-\u9fffA-Za-z0-9]", word)
    ]

#重排函数

def retrieve_ranked_documents(question, top_n=5):

    # 1. 混合检索，获取原始候选
    docs = ensemble_retriever.invoke(question)

    if not docs:
        return []

    # 2. 对原始Chunk进行重排
    pairs = [
        (question, doc.page_content)
        for doc in docs[:20]
    ]

    scores = reranker_model.predict(
        pairs,
        batch_size=4
    )

    ranked_docs = sorted(
        zip(docs[:20], scores),
        key=lambda x: float(x[1]),
        reverse=True
    )

    return ranked_docs[:top_n]


def rerank_documents(question, top_n=5, use_expand=True):
    top_docs = [doc for doc, _ in retrieve_ranked_documents(question, top_n)]
    if use_expand:
        return expand_adjacent_chunks(top_docs).documents
    return top_docs


def rerank_with_scores(question,top_n =5):

    docs = ensemble_retriever.invoke(question)

    if not docs:
        return []

    pairs = [
        (question, doc.page_content)
        for doc in docs
    ]

    scores = reranker_model.predict(
        pairs,
        batch_size=4
    )

    ranked_results = sorted(
        zip(docs, scores),
        key=lambda x: float(x[1]),
        reverse=True
    )

    return ranked_results[:top_n]

#打印检索结果
def print_results(name, docs):

    print(f"\n===== {name} =====")

    for i, doc in enumerate(docs[:5]):

        print(f"第{i+1}条")
        print("页码：", doc.metadata.get("page_label"))
        print(doc.page_content)
        print("-" * 50)
#%%

EXPANSION_CONFIG = ExpansionConfig(
    enabled=True,
    before_chunks=1,
    after_chunks=1,
    respect_sections=True,
    max_context_tokens=2200,
    debug=False,
)
chunk_index = PageChunkIndex(documents, chunks)


def count_context_tokens(text):
    # Reuse the local BGE tokenizer without the reranker's 512-token truncation.
    return len(reranker_model.tokenizer.encode(
        text, add_special_tokens=False, truncation=False, verbose=False
    ))


def expand_adjacent_chunks(retrieved_docs, config=None):
    return expand_page_chunks(
        retrieved_docs,
        index=chunk_index,
        config=EXPANSION_CONFIG if config is None else config,
        format_docs=format_docs,
        count_tokens=count_context_tokens,
    )
#%%

vector_retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={
        "k": 20
    }
)
bm25_retriever = BM25Retriever.from_documents(
    chunks,
    k=20,
    preprocess_func=chinese_tokenize
)
ensemble_retriever = EnsembleRetriever(
    retrievers=[
        vector_retriever,
        bm25_retriever
    ],
    weights=[0.5,0.5]
)

# question = "比亚迪2024年营业收入是多少？同比增长多少？"
#
# # 1. BM25
# bm25_docs = bm25_retriever.invoke(question)
#
# # 2. Vector Search
# vector_docs = vector_retriever.invoke(question)
#
# # 3. Hybrid Search
# hybrid_docs = ensemble_retriever.invoke(question)
# # 4. Hybrid Search + Rerank
#
# reranked_docs = rerank_documents(question)
# print("BM25检索数量：",len(bm25_docs))
# print("vector检索数量：",len(vector_docs))
# print("hybrid检索数量：",len(hybrid_docs))
# print("hybrid+rerank检索数量：",len(reranked_docs))
#
# print_results(name="bm25",docs=bm25_docs )
# print_results(name = "vector",docs=vector_docs)
# print_results(name = "ensemble",docs = hybrid_docs)
# print_results(name = "ensemble + reranked",docs = reranked_docs)



from rag_project.core.config import settings
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough,RunnableLambda,RunnableParallel
from operator import itemgetter
load_dotenv(override=True)
#%%
model = init_chat_model(
    model = settings.model_name,
    api_key = settings.deepseek_api_key.get_secret_value(),
    base_url = settings.deepseek_base_url,
)


prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        你是一名专业的上市公司财务分析师，
        擅长分析企业年度报告、财务数据和经营情况。

        你的任务是根据提供的比亚迪2024年年度报告内容，
        准确回答用户提出的问题。

        请严格遵守以下要求：

        1. 以提供的年报内容作为主要事实依据，
           不得编造财务数据或经营信息。

        2. 如果当前检索到的资料中没有相关信息，
            请回答：
            "当前检索到的年报资料中未找到相关信息。"
            不得仅凭检索结果缺失，
            断言整份年度报告没有披露该事项。

        3. 涉及财务数据时，必须注明对应的年份、
           金额和计量单位。

        4. 注意区分营业收入、营业成本、净利润、
           归属于上市公司股东的净利润等不同指标，
           不得混淆。

        5. 如果涉及同比增长或下降，
           必须明确说明比较的年份和变化幅度。
           如果资料没有提供，不要自行编造。

        6. 回答应当逻辑清晰、重点突出，
           尽量使用分点或表格组织内容。

        7. 如果问题涉及分析或评价，
           应当先列出年报中的相关事实，
           再给出基于这些事实的分析，
           不要将推测当作年报披露的事实。

        8. 不要将模型自身的知识冒充年报内容。
        """
    ),
    MessagesPlaceholder("chat_history"),
    (
        "human",
        """
        以下是从比亚迪2024年年度报告中检索到的相关资料：

        {context}
        用户问题：
        {question}

        请根据上述资料回答问题。
        """
    )
])
parser = StrOutputParser()

rerank_retriever = RunnableLambda(rerank_documents)
parallel = RunnableParallel(
    {
        "context": (itemgetter("search_question") | rerank_retriever | RunnableLambda(format_docs)),
        "question": itemgetter("question"),
        "chat_history": itemgetter("chat_history")
    }
)
rag_chain = parallel | prompt | model | parser




rewrite_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """你负责将多轮对话中的当前问题改写成独立的检索问题。

要求：
1. 根据聊天历史补全代词、省略的主体和时间范围。
2. 保留用户原本的问题意图。
3. 不回答问题。
4. 不编造事实。
5. 如果问题已经完整，直接返回原问题。
6. 只输出改写后的问题。"""
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}")
])
rewrite_chain = (
    rewrite_prompt
    | model
    | StrOutputParser()
)
