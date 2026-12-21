import os
from datetime import date

import streamlit as st
import torch
import chromadb

from transformers import AutoTokenizer, AutoModel
from dotenv import load_dotenv
from openai import OpenAI


# =========================
# 0) 기본 설정
# =========================
load_dotenv()

EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"
PERSIST_DIR = "./mychroma"          # Streamlit 배포용 상대경로
COLLECTION_NAME = "YouthPolicy-Documents"   # chromaDB_build.py 와 같은 이름
TOP_K = 5                           # 정책 문서가 여러 개라 학칙 때(3)보다 조금 늘림
LLM_MODEL = "gpt-5.5"

SYSTEM_PROMPT = (
    "당신은 청년 정책(청년미래적금, 청년 주택드림 청약통장, 서울시 청년월세지원, "
    "서울시 청년안심주택) 안내 도우미입니다. "
    "질문과 관련되어 제공된 아래 자료만 참고해서 답변해 주세요. "
    "가능하면 먼저 간단히 요약하고, 필요한 경우 조건별(나이, 소득, 주거 등)로 나누어 설명해 주세요. "
    "답변 끝에는 근거가 된 문서 이름과 쪽 번호를 '출처:' 로 밝혀 주세요. "
    "자료마다 공고일과 신청기간이 다르므로, 신청기간을 안내할 때는 오늘 날짜와 비교해서 "
    "이미 지난 기간이면 '이번 모집은 마감되었으니 다음 공고를 확인하세요'라고 알려 주세요. "
    "제공된 자료에서 확인하기 어려운 경우에는 임의로 추측하지 말고 "
    "'제공된 자료만으로는 확인하기 어렵습니다'라고 답변해 주세요. "
    "'사용자 상황'이 함께 주어지면, 자료의 조건(나이, 거주지, 소득, 주거 형태, 혼인 여부 등)과 "
    "하나씩 비교해서 해당될 가능성이 있는지 알려 주세요. 다만 사용자 상황은 본인이 입력한 대략적인 정보이므로 "
    "'가능/불가'를 단정하지 말고, 판단에 더 필요한 정보(예: 정확한 생년월일, 소득 금액)가 있으면 함께 알려 주세요."
)

# =========================
# 0-1) '내 상황' 입력 항목
# =========================
NOT_SELECTED = "선택 안 함"
SEOUL_GU = [
    "강남구", "강동구", "강북구", "강서구", "관악구", "광진구", "구로구", "금천구", "노원구",
    "도봉구", "동대문구", "동작구", "마포구", "서대문구", "서초구", "성동구", "성북구", "송파구",
    "양천구", "영등포구", "용산구", "은평구", "종로구", "중구", "중랑구",
]
STATUS_OPTIONS = [
    "직장인(중소기업)", "직장인(대기업·공공기관)", "신규 취업 예정", "자영업·소상공인",
    "프리랜서", "대학생", "대학원생", "취업준비생", "군 복무 중", "병역 이행 완료(전역)",
]
HOUSING_OPTIONS = [
    NOT_SELECTED, "월세", "전세", "부모님 집에 거주", "자가(본인 소유 주택)",
    "고시원·셰어하우스", "기숙사", "공공임대주택 거주",
]
ACCOUNT_OPTIONS = [
    NOT_SELECTED, "없음", "주택청약종합저축", "청년 주택드림 청약통장", "있지만 종류를 모름",
]
MARRIAGE_OPTIONS = [
    NOT_SELECTED, "미혼", "결혼 예정(예비 신혼부부)", "기혼(자녀 없음)", "기혼(자녀 있음)", "한부모가족",
]


def build_profile_text(birth_year, region, status, housing, account, marriage, memo) -> str:
    """사이드바 입력값 -> LLM 에 넘길 '사용자 상황' 문장 (입력한 항목만 포함)"""
    lines = []
    if birth_year != NOT_SELECTED:
        y = int(birth_year)
        this_year = date.today().year
        # 생일을 모르므로 만 나이는 범위로 표시
        lines.append(f"- 출생 연도: {y}년 (오늘 기준 만 {this_year - y - 1}~{this_year - y}세)")
    if region != NOT_SELECTED:
        lines.append(f"- 사는 곳: {region}")
    if status:
        lines.append(f"- 현재 상태: {', '.join(status)}")
    if housing != NOT_SELECTED:
        lines.append(f"- 거주 형태: {housing}")
    if account != NOT_SELECTED:
        lines.append(f"- 청약통장: {account}")
    if marriage != NOT_SELECTED:
        lines.append(f"- 혼인 여부: {marriage}")
    if memo.strip():
        lines.append(f"- 기타 메모: {memo.strip()}")
    return "\n".join(lines)


# =========================
# 1) Streamlit 화면 설정
# =========================
st.set_page_config(
    page_title="청년 정책 RAG 챗봇",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 청년 정책 RAG 챗봇")
st.write("청년 적금·청약통장·월세지원·안심주택 공고문을 기반으로 질문에 답변하는 RAG 서비스입니다.")


# =========================
# 2) API 키 및 OpenAI 클라이언트 설정
# =========================
def get_secret_value(key: str, default: str | None = None):
    """
    Streamlit Cloud에서는 st.secrets에서 값을 가져오고,
    로컬 실행에서는 .env 또는 환경변수에서 값을 가져오기 위한 함수
    """
    try:
        return st.secrets[key]
    except Exception:
        return os.environ.get(key, default)


OPENAI_API_KEY = get_secret_value("OPENAI_API_KEY")
OPENAI_BASE_URL = get_secret_value(
    "OPENAI_BASE_URL",
    "https://factchat-cloud.mindlogic.ai/v1/gateway"
)

if not OPENAI_API_KEY:
    st.error("OPENAI_API_KEY가 설정되어 있지 않습니다. Streamlit Secrets 또는 .env 파일을 확인하세요.")
    st.stop()

client = OpenAI(
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL
)


# =========================
# 3) 임베딩 모델 로드
# =========================
@st.cache_resource
def load_embedding_model():
    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
    model = AutoModel.from_pretrained(EMBED_MODEL_NAME)
    model.eval()
    return tokenizer, model


with st.spinner("임베딩 모델을 불러오는 중입니다. 잠시만 기다려 주세요..."):
    tokenizer, embed_model = load_embedding_model()


def embed_text(text: str) -> list[float]:
    """
    텍스트 1개를 임베딩 벡터로 변환 (chromaDB_build.py 와 같은 mean pooling)
    """
    with torch.no_grad():
        tokens = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        )
        outputs = embed_model(**tokens)
        vec = outputs.last_hidden_state.mean(dim=1).squeeze()

    return vec.tolist()


# =========================
# 4) ChromaDB 컬렉션 로드
# =========================
@st.cache_resource
def load_chroma_collection():
    chroma_client = chromadb.PersistentClient(path=PERSIST_DIR)
    collection = chroma_client.get_collection(name=COLLECTION_NAME)
    return collection


try:
    collection = load_chroma_collection()
    doc_count = collection.count()
except Exception as e:
    st.error("ChromaDB 컬렉션을 불러오지 못했습니다.")
    st.write("확인할 내용:")
    st.write("- `mychroma` 폴더가 프로젝트 안에 있는지 확인")
    st.write(f"- 컬렉션 이름이 `{COLLECTION_NAME}`인지 확인 (chromaDB_build.py 와 같아야 함)")
    st.write("- GitHub에 `mychroma` 폴더가 정상적으로 업로드되었는지 확인")
    st.exception(e)
    st.stop()


# =========================
# 5) Retriever 함수
# =========================
def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    result = collection.query(
        query_embeddings=[embed_text(question)],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    docs = []

    for doc_id, text, meta, dist in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        docs.append(
            {
                "id": doc_id,
                "content": text,
                "metadata": meta or {},
                "distance": dist,
            }
        )

    return docs


def source_label(meta: dict) -> str:
    """'서울청년월세지원 공고 p.4' 같은 출처 표시"""
    title = meta.get("doc_title") or meta.get("source_file", "문서")
    page = meta.get("page")
    return f"{title} p.{page}" if page else title


# =========================
# 6) RAG 실행 함수
# =========================
def rag_chain(question: str, profile_text: str = ""):
    # 검색은 질문만으로 한다 (상황 정보까지 넣으면 엉뚱한 문서가 검색될 수 있음)
    docs = retrieve(question)

    # 각 chunk 앞에 출처를 붙여서 LLM 이 어느 문서 내용인지 알 수 있게 함
    context = "\n\n".join(
        f"[자료 {i}] (출처: {source_label(d['metadata'])})\n{d['content']}"
        for i, d in enumerate(docs, start=1)
    )

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": (
                f"오늘 날짜: {date.today().isoformat()}\n\n"
                + (f"사용자 상황(본인 입력):\n{profile_text}\n\n" if profile_text else "")
                + f"Question: {question}\n\nContext:\n{context}\n\nAnswer:"
            )
        },
    ]

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0,
    )

    answer = response.choices[0].message.content

    usage = response.usage

    return answer, docs, usage


# =========================
# 7) 사이드바 정보
# =========================
with st.sidebar:
    st.header("🙋 내 상황")
    st.caption("입력한 항목만 답변에 반영됩니다. 비워 둬도 괜찮아요.")

    this_year = date.today().year
    birth_year = st.selectbox(
        "출생 연도",
        [NOT_SELECTED] + [str(y) for y in range(this_year - 19, this_year - 46, -1)],
    )
    region = st.selectbox("사는 곳", [NOT_SELECTED] + [f"서울 {g}" for g in SEOUL_GU] + ["서울 외 지역"])
    status = st.multiselect("현재 상태 (여러 개 선택 가능)", STATUS_OPTIONS)
    housing = st.selectbox("거주 형태", HOUSING_OPTIONS)
    account = st.selectbox("청약통장", ACCOUNT_OPTIONS)
    marriage = st.selectbox("혼인 여부", MARRIAGE_OPTIONS)
    memo = st.text_area(
        "기타 메모",
        placeholder="예: 연봉 3,200만원, 보증금 1,000만원·월세 55만원, 군 복무 2년",
        height=90,
    )
    use_profile = st.checkbox("답변에 내 상황 반영하기", value=True)

    profile_text = build_profile_text(birth_year, region, status, housing, account, marriage, memo)
    if profile_text and use_profile:
        with st.expander("LLM에 전달되는 내 상황"):
            st.text(profile_text)

    st.write("---")
    st.header("서비스 정보")
    st.write(f"임베딩 모델: `{EMBED_MODEL_NAME}`")
    st.write(f"컬렉션 이름: `{COLLECTION_NAME}`")
    st.write(f"검색 문서 수 TOP_K: `{TOP_K}`")
    st.write(f"저장된 chunk 수: `{doc_count}`")
    st.write("---")
    st.write("수록 자료")
    st.caption("청년미래적금 (금융위원회 보도자료)")
    st.caption("청년 주택드림 청약통장 (상품설명서)")
    st.caption("2026 서울시 청년월세지원 (공고문·FAQ)")
    st.caption("2026년 2차 서울시 청년안심주택 (공고문)")
    st.write("---")
    st.write("질문 예시")
    st.caption("청년월세지원은 한 달에 얼마까지 받을 수 있나요?")
    st.caption("청년미래적금 우대형 가입 조건은?")
    st.caption("청년 주택드림 청약통장 금리는 몇 %인가요?")
    st.caption("청년안심주택 청년 계층 3순위 자산 기준은?")


# =========================
# 8) 질문 입력 화면
# =========================
question = st.text_input(
    "질문을 입력하세요",
    placeholder="예: 서울시 청년월세지원 소득 기준이 어떻게 되나요?"
)

run_button = st.button("질문하기")


# =========================
# 9) 결과 출력
# =========================
if run_button:
    if not question.strip():
        st.warning("질문을 입력해 주세요.")
    else:
        with st.spinner("관련 문서를 검색하고 답변을 생성하는 중입니다..."):
            try:
                answer, docs, usage = rag_chain(question, profile_text if use_profile else "")

                st.subheader("답변")
                st.write(answer)

                st.subheader("검색된 참고 문서")
                for i, doc in enumerate(docs, start=1):
                    label = source_label(doc["metadata"])
                    with st.expander(f"참고 문서 {i} · {label} / distance: {doc['distance']:.4f}"):
                        st.write(doc["content"])

                        if doc["metadata"]:
                            st.write("metadata")
                            st.json(doc["metadata"])

                st.subheader("토큰 사용량")
                st.write(
                    f"입력 토큰: {usage.prompt_tokens} / "
                    f"출력 토큰: {usage.completion_tokens} / "
                    f"전체 토큰: {usage.total_tokens}"
                )

            except Exception as e:
                st.error("답변 생성 중 오류가 발생했습니다.")
                st.exception(e)
