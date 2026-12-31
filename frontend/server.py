"""KAG-Pro API server — FastAPI backend powered by EducationOrchestrator.

Uses the new plugin architecture: PluginRegistry + EventBus + EducationOrchestrator.
Replaces the old RAGPipeline-based server with a cleaner, event-driven design.

Supports multimodal visual question answering (VQA) with image upload and analysis.
"""

import json
import re
import sys
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from kag_pro.core.bootstrap import create_default_registry
from kag_pro.core.event_bus import EventBus
from kag_pro.core.favorite_store import FavoriteStore
from kag_pro.core.generator import DEFAULT_TUTOR_MODE, normalize_tutor_mode
from kag_pro.core.intent_gate import classify_query_intent
from kag_pro.core.model_proxy import ModelProxyError, fetch_openai_compatible_models
from kag_pro.core.multimodal_pipeline import MultimodalRAGPipeline, create_multimodal_pipeline
from kag_pro.core.paper_generator import KnowledgeTreeExtractor
from kag_pro.core.paper_store import PaperStore, validate_paper_id
from kag_pro.core.source_metadata import (
    get_active_edition_profile,
    resolve_source_display_metadata,
)
from kag_pro.orchestration.orchestrator import EducationOrchestrator
from kag_pro.utils.config import get_config


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Fail fast on invalid TEXTBOOK_EDITION_PROFILE at server startup."""
    profile = get_active_edition_profile()
    print(
        f"Active textbook edition profile: {profile['profile_id']} ({profile['region']})"
    )
    yield


app = FastAPI(title="KAG-Pro Chat", version="2.0", lifespan=_lifespan)

# Static assets (KaTeX for LaTeX math rendering, etc.)
_frontend_dir = Path(__file__).resolve().parent
DIST_DIR = _frontend_dir / "dist"
UPLOADS_DIR = _frontend_dir / "uploads"

_ALLOWED_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
_IMAGE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_static_dir = _frontend_dir / "static"
if _static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")

# Built React SPA assets (mounted when frontend/dist/assets exists)
_dist_assets_dir = DIST_DIR / "assets"
if _dist_assets_dir.is_dir():
    app.mount("/assets", StaticFiles(directory=str(_dist_assets_dir)), name="frontend-assets")


# === Singleton accessors ===

_orchestrator: EducationOrchestrator | None = None
_orchestrator_lock = threading.Lock()
_knowledge_tree: KnowledgeTreeExtractor | None = None
_paper_store: PaperStore | None = None
_favorite_store: FavoriteStore | None = None
_multimodal_pipeline: MultimodalRAGPipeline | None = None
_vl_pipeline: MultimodalRAGPipeline | None = None


def get_orchestrator() -> EducationOrchestrator:
    global _orchestrator
    if _orchestrator is not None:
        return _orchestrator
    with _orchestrator_lock:
        if _orchestrator is None:
            registry = create_default_registry(use_kg=True)
            bus = EventBus()
            orch = EducationOrchestrator(registry, bus)
            # 持久化索引已存在时跳过全量重建（首次全量重建约需 3-13 分钟）；
            # 教材更新后可通过 POST /api/v2/reindex 手动重建。
            try:
                existing = orch.document_count
            except Exception:
                existing = 0
            if existing > 0:
                print(f"Existing index found ({existing} chunks), skip reindexing")
            else:
                data_dir = Path(__file__).resolve().parent.parent / "src" / "kag_pro" / "data" / "textbooks"
                orch.index_documents(str(data_dir))
            _orchestrator = orch
    return _orchestrator


def get_multimodal_pipeline():
    """获取或创建多模态 VQA 管线。"""
    global _multimodal_pipeline
    if _multimodal_pipeline is None:
        # 检查是否启用了多模态依赖
        try:
            _multimodal_pipeline = create_multimodal_pipeline(
                use_clip=True,
                clip_model="ViT-B/32",
                persist_dir=str(Path(__file__).resolve().parent.parent / "data/chroma_db"),
                orchestrator=get_orchestrator(),
            )
            print("Multimodal pipeline initialized with CLIP")
        except ImportError as e:
            print(f"Warning: Could not initialize multimodal pipeline: {e}")
            _multimodal_pipeline = None
    return _multimodal_pipeline


def get_vl_pipeline():
    """获取视觉理解管线（图像理解与拍题识别专用，走 DeepSeek 原生多模态 API）。"""
    global _vl_pipeline
    if _vl_pipeline is None:
        try:
            _vl_pipeline = create_multimodal_pipeline(
                use_clip=False,
                use_vision_api=True,
                persist_dir=str(Path(__file__).resolve().parent.parent / "data/chroma_db"),
                orchestrator=get_orchestrator(),
            )
            print("Vision pipeline initialized (DeepSeek native multimodal)")
        except Exception as e:
            print(f"Warning: Could not initialize vision pipeline: {e}")
            _vl_pipeline = None
    return _vl_pipeline


def get_knowledge_tree() -> KnowledgeTreeExtractor:
    global _knowledge_tree
    if _knowledge_tree is None:
        _knowledge_tree = KnowledgeTreeExtractor()
    return _knowledge_tree


def get_paper_store() -> PaperStore:
    global _paper_store
    if _paper_store is None:
        _paper_store = PaperStore()
    return _paper_store


def get_favorite_store() -> FavoriteStore:
    global _favorite_store
    if _favorite_store is None:
        _favorite_store = FavoriteStore()
    return _favorite_store


# === Pydantic models ===

class QueryRequest(BaseModel):
    question: str
    show_reasoning: bool = False
    verify: bool = False
    # 多轮对话历史 [{role: user|bot, content}]，编辑/重新生成时携带以便上下文连续
    history: list[dict] = []
    # 教学模式：direct（默认速答，带轻量角标）或 guided（启发式分步引导）
    mode: str | None = DEFAULT_TUTOR_MODE
    # 引导模式可选轻量状态参数（stuck_count / attempt_status / kp_id / include_quiz_card / mastery）
    guided_context: dict | None = None


class SourceItem(BaseModel):
    text: str = ""
    source: str = ""
    score: float = 0.0
    citation_index: int | None = None
    # Additive user-facing display metadata from centralized manifest
    stage: str | None = None
    subject: str | None = None
    edition: str | None = None
    knowledge_point: str | None = None
    display_name: str | None = None


def _build_source_item(raw: dict, idx: int) -> SourceItem:
    """Build backward-compatible SourceItem enriched with manifest display metadata."""
    raw_source = str(raw.get("source") or "")
    raw_text = str(raw.get("text") or "")
    has_display = bool(raw.get("display_name"))
    display = (
        {
            "stage": raw.get("stage"),
            "subject": raw.get("subject"),
            "edition": raw.get("edition"),
            "knowledge_point": raw.get("knowledge_point"),
            "display_name": raw.get("display_name"),
        }
        if has_display
        else resolve_source_display_metadata(raw_source, raw_text)
    )
    return SourceItem(
        text=raw_text,
        source=raw_source,
        score=raw.get("score", 0) or 0,
        citation_index=raw.get("citation_index", idx),
        stage=display.get("stage"),
        subject=display.get("subject"),
        edition=display.get("edition"),
        knowledge_point=display.get("knowledge_point"),
        display_name=display.get("display_name"),
    )


class QuizCard(BaseModel):
    """引导模式可选结构化自检卡片（前端按需渲染）。"""

    question: str
    options: list[str] = []
    answer: str = ""
    explanation: str = ""
    kp_id: str = ""


class VerificationInfo(BaseModel):
    faith_score: float = 1.0
    verdict: str = "HIGH"
    details: str = ""
    # 事实校验明细：可直接看到"哪几条被教材证据否掉"
    supported_count: int = 0
    contradicted_count: int = 0
    contradicted_claims: list[str] = []
    total_claims: int = 0


def build_verification_info(raw: dict | None) -> VerificationInfo | None:
    """把 verifier 的原始 dict 收敛成响应模型（含矛盾明细透传）。"""
    if not raw:
        return None
    supported = raw.get("supported") or []
    contradicted = raw.get("contradicted") or []
    return VerificationInfo(
        faith_score=raw.get("faith_score", 1.0),
        verdict=raw.get("verdict", "HIGH"),
        details=raw.get("details", ""),
        supported_count=raw.get("supported_count", len(supported)),
        contradicted_count=raw.get("contradicted_count", len(contradicted)),
        contradicted_claims=[
            str(item.get("claim", item)) if isinstance(item, dict) else str(item)
            for item in contradicted
        ],
        total_claims=raw.get("total_claims", len(supported) + len(raw.get("unsupported") or []) + len(contradicted)),
    )


# === Multimodal VQA models ===

class ImageUploadRequest(BaseModel):
    """图像上传请求模型。"""
    description: str = ""
    metadata: dict = {}


class ImageUploadResponse(BaseModel):
    """图像上传响应模型。"""
    success: bool
    image_id: str
    message: str
    analysis: dict | None = None


class VisualQueryRequest(BaseModel):
    """视觉查询请求模型。"""
    image_id: str  # 已上传图像的 ID
    question: str = ""  # 针对图像的问题（拍题识别场景可为空）
    top_k: int = 5
    student_answer: str = ""  # 学生手写作答；给出时自动串联错题诊断 + 知识追踪
    correct_answer: str = ""  # 参考答案；缺省用生成答案
    verify: bool = True  # 是否跑事实校验


class SimilarImageResponse(BaseModel):
    """相似图像搜索结果。"""
    images: list[dict] = []  # 包含 image_path, score, metadata


class SearchImagesByTextRequest(BaseModel):
    """按文本查询相似教材/上传配图的请求模型。"""
    query: str
    subject: str = ""
    top_k: int = 3
    min_score: float = 0.28


def _find_uploaded_image(image_id: str) -> Path | None:
    """Safely locate an uploaded image in UPLOADS_DIR by validated image_id."""
    if not _IMAGE_ID_PATTERN.fullmatch(image_id):
        return None
    if not UPLOADS_DIR.is_dir():
        return None
    uploads_root = UPLOADS_DIR.resolve()
    for ext in _ALLOWED_IMAGE_EXTENSIONS:
        candidate = (UPLOADS_DIR / f"{image_id}{ext}").resolve()
        try:
            candidate.relative_to(uploads_root)
        except ValueError:
            continue
        if candidate.is_file():
            return candidate
    return None


def _tokenize_search_text(text: str) -> set[str]:
    """Extract normalized alphanumeric tokens and CJK bigrams for lightweight scoring."""
    normalized = (text or "").lower().strip()
    if not normalized:
        return set()
    tokens: set[str] = set()
    for word in re.findall(r"[a-z0-9]+", normalized):
        if len(word) >= 2:
            tokens.add(word)
    for run in re.findall(r"[\u4e00-\u9fff]+", normalized):
        if len(run) == 1:
            tokens.add(run)
        else:
            for i in range(len(run) - 1):
                tokens.add(run[i : i + 2])
    return tokens


def _score_text_match(query: str, subject: str, doc_text: str, doc_subject: str = "") -> float:
    """Compute lightweight [0, 1] keyword overlap score between query and image metadata."""
    q_tokens = _tokenize_search_text(query)
    d_tokens = _tokenize_search_text(doc_text)
    if not q_tokens or not d_tokens:
        return 0.0
    overlap = len(q_tokens & d_tokens)
    if overlap == 0:
        return 0.0
    # Coverage of query concepts, mildly tempered by doc density
    recall = overlap / len(q_tokens)
    precision = overlap / len(d_tokens)
    score = 0.75 * recall + 0.25 * precision
    if subject and doc_subject and subject.strip() in doc_subject:
        score = min(1.0, score + 0.1)
    return round(min(1.0, score), 4)


class QueryResponse(BaseModel):
    question: str
    answer: str
    stage: str
    sources: list[SourceItem] = []
    verification: VerificationInfo | None = None
    analysis: dict = {}
    kg_enrichment: dict = {}
    is_diagnosis: bool = False
    diagnosis_info: dict | None = None
    timings: dict = {}
    mode: str = DEFAULT_TUTOR_MODE
    citations: list[dict] = []
    quiz_card: QuizCard | None = None
    guided_state: dict | None = None


class VisualQueryResponse(QueryResponse):
    """视觉查询响应模型（扩展 QueryResponse）。"""
    related_images: list[dict] = []
    image_analysis: dict = {}
    is_visual_query: bool = True


# ---- Paper models ----

class QuestionTypeItem(BaseModel):
    type: str
    count: int = 1


class GeneratePaperRequest(BaseModel):
    stage: str
    subject: str
    topics: list[str]
    count: int = 5
    difficulty: str = "中等"
    question_types: list[QuestionTypeItem] = []
    allocations: list[dict] = []


class SavePaperRequest(BaseModel):
    id: str | None = None
    title: str
    stage: str
    subject: str
    topics: list[str]
    difficulty: str
    question_types: list = []
    count: int
    questions: list
    created_at: str = ""


# ---- Favorite models ----

class RecordAnswerRequest(BaseModel):
    """一次作答记录（用于 BKT 知识追踪）。"""
    knowledge_point: str
    correct: bool


class FavoriteSaveRequest(BaseModel):
    type: str
    title: str = ""
    content: dict = {}
    subject: str = ""
    stage: str = ""
    knowledge_point: str = ""


# === Diagnosis auto-detection ===

_DIAGNOSIS_KEYWORDS = [
    '我选', '我的答案', '我填', '我写', '对不对', '对吗', '我答',
    '我觉得是', '我认为是', '答案是', '应该选',
    '我算的', '我得到的', '我做的', '我的解', '这样对',
    '这样做对', '错在哪', '哪里错了', '为什么错', '为什么不对',
    '我做错了', '我选错了', '我算错了',
]


def _try_diagnose(
    orch: EducationOrchestrator,
    question: str,
) -> QueryResponse | None:
    """Attempt to detect and process a diagnosis request from user input.

    Returns a QueryResponse with diagnosis results if the user's input
    contains a submitted wrong answer, otherwise returns None.
    """
    has_answer = any(kw in question for kw in _DIAGNOSIS_KEYWORDS)
    if not has_answer:
        return None

    try:
        gen = orch.registry.resolve("generator")
        prompt = (
            "请分析以下用户输入，判断是否包含一个错题诊断请求。\n"
            "诊断请求特征：用户提供了原题、自己做错的答案或选项，"
            "并询问对错或寻求帮助。\n"
            "如果只是普通提问、要求做题、或没有提供自己的答案，"
            "则不是诊断请求。\n\n"
            f"用户输入：\n{question}\n\n"
            '请以严格JSON格式回复：'
            '{"is_diagnosis": true/false, '
            '"question": "原题", '
            '"student_answer": "学生答案", '
            '"correct_answer": "正确答案（如用户未提供则留空字符串）"}'
        )
        resp = gen.call(
            system="你是一位输入分析助手。请严格按JSON格式回复。",
            user=prompt, temperature=0, max_tokens=get_config()["llm_max_tokens"],
        )
        json_match = re.search(r'\{[^}]*\}', resp, re.DOTALL)
        if not json_match:
            return None

        data = json.loads(json_match.group())
        if not data.get("is_diagnosis") or not data.get("student_answer"):
            return None

        extracted_question = data.get("question", question)
        student_answer = data["student_answer"]
        correct_answer = data.get("correct_answer", "")

        # If correct answer is missing, use RAG to obtain it
        rag_answer = ""
        if not correct_answer.strip():
            rag_result = orch.query(extracted_question, verify=False)
            rag_answer = rag_result.answer
            correct_answer = rag_answer

        # Run diagnosis
        diag_result = orch.diagnose(
            extracted_question, student_answer, correct_answer,
        )

        # Build answer text
        lines = []
        if diag_result.error_type:
            lines.append(f"【{diag_result.error_type}】")
        if diag_result.personalized_feedback:
            lines.append(diag_result.personalized_feedback)
        if diag_result.hint:
            lines.append("提示：" + diag_result.hint)
        answer = "\n\n".join(lines) if lines else diag_result.personalized_feedback

        return QueryResponse(
            question=question,
            answer=answer,
            stage=diag_result.stage or "未知",
            sources=[],
            is_diagnosis=True,
            diagnosis_info={
                "error_type": diag_result.error_type,
                "knowledge_point": diag_result.knowledge_point,
                "hint": diag_result.hint,
                "confidence": diag_result.confidence,
                "student_answer": student_answer,
                "correct_answer": correct_answer,
                "question": extracted_question,
                "feedback": diag_result.personalized_feedback,
            },
        )
    except Exception as e:
        # 诊断检测/执行失败不阻断普通问答，但记录原因便于排查
        print(f"[diagnose-detect] failed for input: {e}")
        return None


# === Multimodal VQA endpoints ===

@app.post("/api/upload-image")
async def upload_image(
    file: Annotated[UploadFile, File(description="要上传的图像文件（PNG/JPG/JPEG/WEBP）")],
    description: Annotated[str, Form(description="图像描述")] = "",
    metadata_json: Annotated[str | None, Form(description="元数据 JSON 字符串")] = None,
):
    """
    上传图像到知识库，支持后续的多模态检索和视觉问答。

    支持的格式：PNG, JPG, JPEG, WEBP
    最大文件大小：10MB

    当 CLIP 多模态管线不可用时，依然允许安全落盘并返回 image_id，
    确保 VQA 与拍题识别在纯视觉 API 环境下正常工作。
    """
    try:
        # 验证文件类型
        if not file.filename or not file.filename.lower().endswith(_ALLOWED_IMAGE_EXTENSIONS):
            raise HTTPException(
                status_code=400,
                detail="Invalid file type. Only PNG/JPG/JPEG/WEBP allowed",
            )

        # 检查文件大小（最大 10MB）——先读取内容再校验，兼容新版 Starlette
        content = await file.read()
        if len(content) > 10 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="File too large. Max size: 10MB")

        # 保存上传的图像（统一存至 UPLOADS_DIR，uuid 文件名避免冲突）
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

        suffix = Path(file.filename or "image").suffix.lower() or ".png"
        image_id = uuid.uuid4().hex
        image_path = UPLOADS_DIR / f"{image_id}{suffix}"
        with open(image_path, "wb") as f:
            f.write(content)

        # 解析元数据
        metadata: dict = {}
        if metadata_json:
            try:
                parsed_meta = json.loads(metadata_json)
                if isinstance(parsed_meta, dict):
                    metadata = parsed_meta
            except json.JSONDecodeError:
                pass

        # 写入轻量元数据 sidecar（供主动配图关键词检索与展示使用）
        sidecar = {
            "image_id": image_id,
            "filename": Path(file.filename).name,
            "stored_filename": image_path.name,
            "description": description,
            "metadata": metadata,
            "created_at": datetime.now(UTC).isoformat(),
        }
        sidecar_path = UPLOADS_DIR / f"{image_id}.meta.json"
        sidecar_path.write_text(
            json.dumps(sidecar, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # 可选：若 CLIP 多模态管线可用则同步索引与分析；不可用时不阻断上传
        analysis = None
        pipeline = get_multimodal_pipeline()
        if pipeline is not None:
            try:
                pipeline.upload_image(
                    image_path=str(image_path),
                    description=description,
                    metadata=metadata,
                )
            except Exception as e:
                print(f"Multimodal image indexing skipped: {e}")

            try:
                analysis_result = pipeline.analyze_image(str(image_path))
                if isinstance(analysis_result, dict) and "error" not in analysis_result:
                    analysis = analysis_result
            except Exception as e:
                print(f"Image analysis skipped: {e}")

        return ImageUploadResponse(
            success=True,
            image_id=image_id,
            message=f"Image uploaded: {image_path.name}",
            analysis=analysis,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/vqa", response_model=VisualQueryResponse)
def visual_question_answering(req: VisualQueryRequest):
    """
    视觉问答（VQA）：基于已上传图像进行问答。

    使用视觉管线（DeepSeek 原生多模态）读取图像内容——CLIP 管线只做图片向量、
    不产生图像描述，因此无法支撑答案生成。视觉模型不可用时回退到 CLIP 管线，
    此时回答会标注为"基于一般知识、未经教材验证"。

    Args:
        req: 包含图像 ID 和问题

    Returns:
        多模态查询结果，包括答案和相关图像
    """
    try:
        pipeline = get_vl_pipeline() or get_multimodal_pipeline()

        if pipeline is None:
            raise HTTPException(
                status_code=503,
                detail="Multimodal support not available",
            )

        # 查找图像路径（uuid 文件名，扩展名可能为 .png/.jpg/.jpeg/.webp）
        image_path = _find_uploaded_image(req.image_id)
        if image_path is None:
            raise HTTPException(status_code=404, detail=f"Image not found: {req.image_id}")

        # 拍题闭环：识别 → 教材检索 + KG → 生成 → 事实校验（→ 学生作答时再诊断）
        result = pipeline.solve_from_image(
            image_path=str(image_path),
            question=req.question,
            verify=req.verify,
            student_answer=req.student_answer or None,
            correct_answer=req.correct_answer or None,
            top_k=req.top_k,
        )

        # VLM 识别为空/超时等结构性失败：显式回退提示，不把空题干当正常答案返回
        if result.error:
            raise HTTPException(
                status_code=422,
                detail=f"VQA degraded: {result.error}",
            )

        sources = [
            _build_source_item(src, idx)
            for idx, src in enumerate((result.sources or [])[:5], 1)
        ]

        verification = build_verification_info(result.verification)

        diagnosis_info = None
        if result.diagnosis:
            diagnosis_info = result.diagnosis.get("diagnosis") or result.diagnosis

        return VisualQueryResponse(
            question=result.question,
            answer=result.answer,
            stage=result.stage,
            sources=sources,
            verification=verification,
            analysis=result.analysis,
            kg_enrichment=result.kg_enrichment,
            related_images=result.related_images,
            image_analysis=result.image_analysis,
            is_visual_query=True,
            is_diagnosis=diagnosis_info is not None,
            diagnosis_info=diagnosis_info,
            timings=result.timings,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/search-similar-images")
def search_similar_images(req: VisualQueryRequest):
    """
    搜索与指定图像相似的图像。

    使用 CLIP 模型的图像嵌入进行相似度匹配。
    """
    try:
        pipeline = get_multimodal_pipeline()

        if pipeline is None:
            raise HTTPException(
                status_code=503,
                detail="Multimodal support not available",
            )

        # 查找图像路径（uuid 文件名，扩展名可能为 .png/.jpg/.jpeg/.webp）
        image_path = _find_uploaded_image(req.image_id)
        if image_path is None:
            raise HTTPException(status_code=404, detail=f"Image not found: {req.image_id}")

        # 搜索相似图像
        similar = pipeline.search_similar_images(
            reference_image=str(image_path),
            top_k=req.top_k,
        )

        return SimilarImageResponse(images=similar)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/images")
def list_uploaded_images():
    """列出所有已上传的图像。"""
    try:
        if not UPLOADS_DIR.exists():
            return {"images": []}

        images = []
        for file in UPLOADS_DIR.iterdir():
            if file.suffix.lower() in _ALLOWED_IMAGE_EXTENSIONS:
                images.append({
                    "id": file.stem,
                    "filename": file.name,
                    "url": f"/api/images/{file.stem}/file",
                    "size": file.stat().st_size,
                    "created_at": file.stat().st_ctime,
                    "modified_at": file.stat().st_mtime,
                })

        return {"images": sorted(images, key=lambda x: x["modified_at"], reverse=True)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/images/{image_id}/file")
def get_uploaded_image_file(image_id: str):
    """安全返回已上传图片文件（严格校验 image_id 与 uploads 目录边界）。"""
    if not _IMAGE_ID_PATTERN.fullmatch(image_id):
        raise HTTPException(status_code=400, detail="Invalid image_id")
    image_path = _find_uploaded_image(image_id)
    if image_path is None:
        raise HTTPException(status_code=404, detail=f"Image not found: {image_id}")
    return FileResponse(str(image_path))


@app.post("/api/search-images-by-text")
def search_images_by_text(req: SearchImagesByTextRequest):
    """按文本查询高相关度配图（用于 AI 回答后的主动配图展示）。

    无匹配、未初始化或异常时均静默返回 {"images": []}（HTTP 200），
    绝不抛 500/503 或强行附加低相关度图片。
    """
    query = (req.query or "").strip()
    if not query:
        return {"images": []}

    top_k = max(1, min(req.top_k, 10))
    min_score = max(0.0, min(req.min_score, 1.0))

    try:
        results: list[dict] = []

        # 1. 优先尝试已初始化的多模态 CLIP 向量库（不触发冷启动下载）
        if _multimodal_pipeline is not None:
            try:
                vector_store = getattr(_multimodal_pipeline, "vector_store", None)
                embedder = getattr(_multimodal_pipeline, "embedder", None)
                if (
                    vector_store is not None
                    and embedder is not None
                    and hasattr(embedder, "embed_text")
                    and hasattr(vector_store, "search_images")
                ):
                    text_emb = embedder.embed_text(query)
                    raw_hits = vector_store.search_images(text_emb, top_k=top_k) or []
                    for hit in raw_hits:
                        score = float(hit.get("score", 0.0) or 0.0)
                        if score < min_score:
                            continue
                        meta = hit.get("metadata") or {}
                        img_path = str(hit.get("image_path") or meta.get("image_path") or "")
                        img_id = str(hit.get("id") or (Path(img_path).stem if img_path else ""))
                        if not img_id or _find_uploaded_image(img_id) is None:
                            continue
                        results.append({
                            "image_id": img_id,
                            "url": f"/api/images/{img_id}/file",
                            "caption": str(
                                meta.get("caption")
                                or meta.get("description")
                                or hit.get("description")
                                or Path(img_path).name
                            ),
                            "source": str(meta.get("source") or meta.get("subject") or "教材图库"),
                            "score": round(score, 4),
                        })
            except Exception:
                results = []

        # 2. 回退：扫描 UPLOADS_DIR/*.meta.json 做轻量中英文关键词打分
        if not results and UPLOADS_DIR.is_dir():
            for meta_file in UPLOADS_DIR.glob("*.meta.json"):
                try:
                    raw = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not isinstance(raw, dict):
                    continue
                img_id = str(raw.get("image_id") or meta_file.name.replace(".meta.json", ""))
                if not _IMAGE_ID_PATTERN.fullmatch(img_id):
                    continue
                if _find_uploaded_image(img_id) is None:
                    continue

                meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
                description = str(raw.get("description") or "")
                filename = str(raw.get("filename") or "")
                caption = str(meta.get("caption") or meta.get("title") or description or filename)
                source = str(meta.get("source") or meta.get("subject") or "已上传图库")
                keywords = meta.get("keywords") or meta.get("tags") or []
                kw_text = " ".join(str(k) for k in keywords) if isinstance(keywords, list) else str(keywords)

                doc_text = " ".join(
                    part for part in (description, caption, source, filename, kw_text) if part
                )
                score = _score_text_match(
                    query=query,
                    subject=req.subject,
                    doc_text=doc_text,
                    doc_subject=str(meta.get("subject") or ""),
                )
                if score >= min_score:
                    results.append({
                        "image_id": img_id,
                        "url": f"/api/images/{img_id}/file",
                        "caption": caption,
                        "source": source,
                        "score": score,
                    })

        results.sort(key=lambda item: item["score"], reverse=True)
        return {"images": results[:top_k]}
    except Exception:
        return {"images": []}


# === Query endpoints ===

@app.post("/api/query", response_model=QueryResponse)
def query(req: QueryRequest):
    """Smart query: auto-detects diagnosis requests and routes accordingly."""
    try:
        resolved_mode = normalize_tutor_mode(req.mode)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    try:
        orch = get_orchestrator()

        # Auto-detect diagnosis requests from user input (direct mode & study intent only;
        # guided mode handles student attempts interactively without spoiling)
        if resolved_mode == "direct" and classify_query_intent(req.question).is_study:
            diag_response = _try_diagnose(orch, req.question)
            if diag_response is not None:
                return diag_response

        # Regular RAG query via orchestrator (verify 可选，默认关闭以降低延迟)
        result = orch.query(
            req.question,
            verify=req.verify,
            history=req.history or None,
            mode=resolved_mode,
            guided_context=req.guided_context,
        )
        sources = [
            _build_source_item(s, idx)
            for idx, s in enumerate(result.sources, 1)
        ]
        verification = build_verification_info(result.verification)
        quiz_card = QuizCard(**result.quiz_card) if isinstance(result.quiz_card, dict) else None
        return QueryResponse(
            question=result.question,
            answer=result.answer,
            stage=result.stage,
            sources=sources,
            verification=verification,
            analysis=result.analysis,
            kg_enrichment=result.kg_enrichment,
            timings=getattr(result, "timings", {}) or {},
            mode=getattr(result, "mode", resolved_mode) or resolved_mode,
            citations=getattr(result, "citations", []) or [],
            quiz_card=quiz_card,
            guided_state=getattr(result, "guided_state", None),
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


# === Streaming query endpoint (SSE) ===

def sse_format(event_type: str, data: dict) -> str:
    """Format a single SSE event string."""
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/query/stream")
def query_stream(req: QueryRequest):
    """SSE streaming query endpoint.

    Events (in order):
      thought (analysis) → thought (retrieval) → thought (kg_enrichment)?
      → reasoning_delta* → thought (reasoning)?
      → answer_delta* → thought (verification)?
      → meta → done

    If the input is a diagnosis request, emits a single `diagnosis` event.
    """
    try:
        resolved_mode = normalize_tutor_mode(req.mode)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    def event_stream():
        try:
            orch = get_orchestrator()

            # Auto-detect diagnosis requests (non-streaming, direct mode & study intent only)
            if resolved_mode == "direct" and classify_query_intent(req.question).is_study:
                diag_response = _try_diagnose(orch, req.question)
                if diag_response is not None:
                    yield sse_format("diagnosis", diag_response.model_dump())
                    yield sse_format("done", {})
                    return

            # Stream pipeline events from orchestrator
            for event in orch.query_stream(
                req.question,
                verify=True,
                show_reasoning=req.show_reasoning,
                history=req.history or None,
                mode=resolved_mode,
                guided_context=req.guided_context,
            ):
                yield sse_format(event["type"], event["data"])
        except Exception as e:
            yield sse_format("error", {"message": str(e)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# === Paper endpoints ===

@app.get("/api/knowledge-tree")
def knowledge_tree():
    try:
        tree = get_knowledge_tree()
        return tree.get_tree()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/generate-paper")
def generate_paper(req: GeneratePaperRequest):
    try:
        orch = get_orchestrator()
        qtypes = [qt.model_dump() for qt in req.question_types] if req.question_types else None
        paper = orch.generate_paper(
            stage=req.stage,
            subject=req.subject,
            topics=req.topics,
            count=req.count,
            difficulty=req.difficulty,
            question_types=qtypes,
            allocations=req.allocations or None,
        )
        return paper
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/papers")
def save_paper(req: SavePaperRequest):
    try:
        if req.id is not None and req.id != "":
            validate_paper_id(req.id)
        store = get_paper_store()
        paper = store.save(req.model_dump())
        return paper
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/papers")
def list_papers():
    try:
        store = get_paper_store()
        return store.list_all()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/papers/{paper_id}")
def get_paper(paper_id: str):
    try:
        validate_paper_id(paper_id)
        store = get_paper_store()
        paper = store.get(paper_id)
        if paper is None:
            raise HTTPException(status_code=404, detail="Paper not found")
        return paper
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.delete("/api/papers/{paper_id}")
def delete_paper(paper_id: str):
    try:
        validate_paper_id(paper_id)
        store = get_paper_store()
        ok = store.delete(paper_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Paper not found")
        return {"status": "deleted"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


# === Favorite endpoints ===

@app.post("/api/favorites")
def save_favorite(req: FavoriteSaveRequest):
    try:
        store = get_favorite_store()
        item = store.save(req.model_dump())
        return item
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/favorites")
def list_favorites(
    type: str | None = None,
    subject: str | None = None,
    knowledge_point: str | None = None,
):
    try:
        store = get_favorite_store()
        return store.list_all(
            fav_type=type, subject=subject, knowledge_point=knowledge_point,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/favorites/{item_id}")
def get_favorite(item_id: str):
    try:
        store = get_favorite_store()
        item = store.get(item_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Favorite not found")
        return item
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.delete("/api/favorites/{item_id}")
def delete_favorite(item_id: str):
    try:
        store = get_favorite_store()
        ok = store.delete(item_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Favorite not found")
        return {"status": "deleted"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


# === New v2 endpoints ===

@app.post("/api/v2/reindex")
def reindex():
    """手动触发全量重建索引（教材库更新后使用，耗时约 3-13 分钟）。"""
    try:
        orch = get_orchestrator()
        data_dir = Path(__file__).resolve().parent.parent / "src" / "kag_pro" / "data" / "textbooks"
        orch.clear_index()
        count = orch.index_documents(str(data_dir))
        return {"status": "ok", "indexed": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/v2/photo-problem")
def photo_problem(req: VisualQueryRequest):
    """拍题识别：识别已上传题目图片，返回结构化题目（DeepSeek 原生多模态）。"""
    try:
        pipeline = get_vl_pipeline()
        if pipeline is None:
            raise HTTPException(
                status_code=503,
                detail="视觉理解不可用，请检查视觉模型配置（VISION_MODEL / OPENAI_API_KEY）",
            )

        image_path = _find_uploaded_image(req.image_id)
        if image_path is None:
            raise HTTPException(status_code=404, detail=f"Image not found: {req.image_id}")

        problem = pipeline.extract_problem(str(image_path))
        return {"success": True, "problem": problem}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/v2/record-answer")
def record_answer(req: RecordAnswerRequest):
    """记录一次作答（对/错），更新 BKT 掌握度。

    诊断链路（/api/query 的错题诊断分支）只会写入 correct=False，掌握度因此只降不升；
    这个接口补上"答对"这一路信号，使知识追踪形成完整闭环。
    """
    try:
        orch = get_orchestrator()
        record = orch.record_answer(req.knowledge_point, req.correct)
        return {"success": True, "knowledge_point": req.knowledge_point, "record": record}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/v2/mastery")
def mastery():
    """BKT 知识掌握度状态（学习报告用）。"""
    try:
        orch = get_orchestrator()
        return {
            "knowledge": orch.mastery,
            "history": orch._tracer._history[-100:],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/v2/error-history")
def error_history():
    """持久化的错题历史（错题本用）。"""
    try:
        orch = get_orchestrator()
        return {"errors": orch.error_history}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/v2/health")
def health_v2():
    """Health check with orchestrator status."""
    try:
        orch = get_orchestrator()
        profile = get_active_edition_profile()
        cfg = get_config()
        return {
            "status": "ok",
            "document_count": orch.document_count,
            "error_history_count": len(orch.error_history),
            "services": orch.registry.list_services(),
            "edition_profile": profile["profile_id"],
            "edition_region": profile["region"],
            "api_configured": bool(str(cfg.get("openai_api_key") or "").strip()),
        }
    except Exception as e:
        return {"status": "error", "detail": str(e)}


@app.get("/api/v2/kg/search")
def kg_search(q: str):
    """Search the knowledge graph."""
    try:
        orch = get_orchestrator()
        if not orch.registry.has("knowledge-graph"):
            raise HTTPException(status_code=404, detail="KG not initialized")
        kg = orch.registry.resolve("knowledge-graph")
        entities = kg.search_entities(q)
        results = []
        for e in entities[:10]:
            prereqs = kg.get_prerequisites(e["id"])
            mistakes = kg.get_common_mistakes(e["id"])
            results.append({
                "entity": e,
                "prerequisites": [p["name"] for p in prereqs],
                "common_mistakes": [m["name"] for m in mistakes],
            })
        return {"results": results}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


class FetchModelsRequest(BaseModel):
    """代理拉取 OpenAI 兼容 /models 列表请求体（API Key 仅通过请求头转发）。"""

    base_url: str = ""


@app.post("/api/models")
def proxy_list_models(
    req: FetchModelsRequest,
    x_llm_api_key: Annotated[str | None, Header(alias="X-LLM-API-Key")] = None,
):
    """Stateless proxy for GET {base_url}/models.

    Forwards the per-request API key via Authorization header only — never logs,
    never writes to disk, and never mutates server configuration.
    """
    cfg = get_config()
    effective_key = (x_llm_api_key or "").strip() or str(cfg.get("openai_api_key") or "").strip()
    effective_base = (
        (req.base_url or "").strip()
        or str(cfg.get("openai_base_url") or "").strip()
    )
    try:
        models = fetch_openai_compatible_models(
            base_url=effective_base,
            api_key=effective_key,
        )
        return {"models": models}
    except ModelProxyError as err:
        raise HTTPException(status_code=err.status_code, detail=err.detail) from None


# === Health and static ===

@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/health")
def health_probe():
    """容器 healthcheck 专用探针（liveness，不触发模型加载）。"""
    return {"status": "ok"}


def _resolve_index_file() -> Path:
    """Return built React SPA index.html when present, else legacy frontend/index.html."""
    dist_index = DIST_DIR / "index.html"
    if dist_index.is_file():
        return dist_index
    return _frontend_dir / "index.html"


@app.get("/")
def index():
    return FileResponse(str(_resolve_index_file()))


@app.get("/{full_path:path}")
def spa_fallback(full_path: str):
    """Serve built SPA files and client-side routes when frontend/dist exists."""
    if (
        full_path == "api"
        or full_path.startswith("api/")
        or full_path == "static"
        or full_path.startswith("static/")
        or full_path == "health"
    ):
        raise HTTPException(status_code=404, detail="Not Found")

    dist_index = DIST_DIR / "index.html"
    if not dist_index.is_file():
        raise HTTPException(status_code=404, detail="Not Found")

    dist_root = DIST_DIR.resolve()
    candidate = (DIST_DIR / full_path).resolve()
    try:
        candidate.relative_to(dist_root)
    except ValueError as err:
        raise HTTPException(status_code=404, detail="Not Found") from err

    if candidate.is_file():
        return FileResponse(str(candidate))

    return FileResponse(str(dist_index))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=7860)
