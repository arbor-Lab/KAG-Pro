"""Multimodal RAG pipeline for image-based educational queries.

支持：
1. 图像上传和预处理
2. 图像内容理解（DeepSeek 原生多模态视觉模型）
3. 图像特征提取和向量化存储
4. 基于图像的相似性问题检索
5. 图文混合问答
6. 教育场景优化（数学图表、科学实验、公式识别等）
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

from kag_pro.core.types import QueryResult
from kag_pro.core.vector_store import VectorStore
from kag_pro.embedding.multimodal import MultimodalImageEmbedder, MultimodalRetriever


@dataclass
class MultimodalQueryResult(QueryResult):
    """包含图像相关信息的多模态查询结果。"""

    related_images: list[dict] = field(default_factory=list)  # 相关图像列表
    image_analysis: dict = field(default_factory=dict)  # 图像分析结果
    is_visual_query: bool = False  # 是否为图像查询
    diagnosis: dict | None = None  # 学生作答时的错题诊断 + 掌握度
    error: str | None = None  # 结构化失败原因（空识别/超时等），供上层提示


class MultimodalRAGPipeline:
    """多模态 RAG 管线，支持图像 - 文本混合处理。"""

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: MultimodalImageEmbedder,
        retriever: MultimodalRetriever | None = None,
        orchestrator=None,
    ):
        """
        Args:
            vector_store: 向量存储实例
            embedder: 多模态嵌入器（CLIP 或 deepseek-vl）
            retriever: 多模态检索器（可选，自动生成）
            orchestrator: 可选的教育编排器（用于 VQA 答案生成）
        """
        self.vector_store = vector_store
        self.embedder = embedder
        self.retriever = retriever or MultimodalRetriever(embedder, vector_store)
        self._orchestrator = orchestrator

    def upload_image(
        self,
        image_path: str,
        description: str = "",
        metadata: dict | None = None,
    ) -> str:
        """
        上传图像到知识库。

        Args:
            image_path: 图像文件路径
            description: 图像描述
            metadata: 额外元数据（学科、学段、知识点等）

        Returns:
            图像 ID
        """
        if not PIL_AVAILABLE:
            raise ImportError("PIL is required for image processing")

        # 验证图像文件
        img = Image.open(image_path)
        img.verify()  # 验证图片完整性

        # 添加到向量数据库
        self.retriever.add_image(
            image_path=image_path,
            metadata=metadata,
            description=description,
        )

        return Path(image_path).stem

    def analyze_image(self, image_path: str, prompt: str | None = None) -> dict:
        """
        分析图像内容。

        Args:
            image_path: 图像路径
            prompt: 自定义分析提示词

        Returns:
            分析结果，包括图像描述、关键元素、OCR 文本等
        """
        result = {
            "image_path": image_path,
            "description": "",
            "analysis": {},
            "extracted_text": "",
            "objects": [],
        }

        try:
            # 使用 DeepSeek 原生多模态生成图像描述
            if self.embedder.model_type == "deepseek-vl":
                # 提示词刻意保持简短：视觉模型是推理型，思维链也计入输出预算，
                # 要求"5 问 + 结构化 JSON"会把预算耗在推理上；而下游只需要
                # 题目原文与学科知识点作为答案生成的上下文。
                default_prompt = (
                    "请阅读这张教育图片，简明给出两点：\n"
                    "1. 题目原文（完整保留文字与公式，公式用 LaTeX 的 $...$ 表示）；\n"
                    "2. 涉及的学科与知识点。\n"
                    "直接给出结论，不要展开分析过程。"
                )

                analysis = self.embedder.get_description(
                    image_path,
                    prompt or default_prompt,
                )
                result["analysis"]["llm_output"] = analysis

            # 如果支持 CLIP，可以获取图像分类概率
            elif self.embedder.model_type == "clip":
                img = Image.open(image_path).convert("RGB")
                embeddings = self.embedder._clip_embed_image(img)
                result["embedding_dim"] = len(embeddings)

            result["description"] = "图像已分析完成"

        except Exception as e:
            result["error"] = f"图像分析失败：{str(e)}"

        return result

    def query_with_image(
        self,
        image_path: str,
        question: str | None = None,
        top_k: int = 5,
    ) -> MultimodalQueryResult:
        """
        基于图像进行问答。

        Args:
            image_path: 查询图像路径
            question: 附加问题（可选）
            top_k: 返回最多匹配数

        Returns:
            多模态查询结果
        """
        # 步骤 1：分析图像
        analysis = self.analyze_image(image_path)

        # 步骤 2：搜索相似知识块
        # 这里可以先提取图像的关键文本描述，然后用文本检索
        text_for_retrieval = analysis.get("analysis", {}).get("llm_output", "")

        if not text_for_retrieval and question:
            text_for_retrieval = f"图片内容：{question}"
        elif question:
            text_for_retrieval = question
        else:
            text_for_retrieval = "分析图片内容并回答问题"

        # 步骤 3：执行混合查询
        # TODO: 整合现有 RAG 管线，调用 generator 生成答案
        result = MultimodalQueryResult(
            question=text_for_retrieval,
            answer="",  # 待 LLM 生成
            sources=[],
            stage="unknown",
            related_images=[],
            image_analysis=analysis,
            is_visual_query=True,
        )

        # 同时搜索相似的视觉资源
        visual_results = self.search_similar_images(
            image_path,
            top_k=3,
        )
        result.related_images = visual_results

        return result

    def search_similar_images(
        self,
        reference_image: str | Image.Image,
        top_k: int = 5,
    ) -> list[dict]:
        """
        搜索与参考图像相似的图像。

        Args:
            reference_image: 参考图像路径或 PIL Image
            top_k: 返回数量

        Returns:
            相似图像列表
        """
        if isinstance(reference_image, str):
            embedding = self.embedder.embed_image(reference_image)
        elif PIL_AVAILABLE and isinstance(reference_image, Image.Image):
            embedding = self.embedder._clip_embed_image(reference_image)
        else:
            raise ValueError("reference_image must be a string path or PIL Image")

        return self.vector_store.search_images(
            query_embedding=embedding,
            top_k=top_k,
            threshold=0.3,
        )

    def batch_upload_images(
        self,
        image_paths: list[str],
        descriptions: list[str] | None = None,
        metadata_list: list[dict] | None = None,
    ) -> list[str]:
        """
        批量上传图像。

        Args:
            image_paths: 图像路径列表
            descriptions: 描述列表（可选）
            metadata_list: 元数据列表（可选）

        Returns:
            上传成功的图像 ID 列表
        """
        uploaded_ids = []

        for i, img_path in enumerate(image_paths):
            try:
                desc = descriptions[i] if descriptions and i < len(descriptions) else ""
                meta = metadata_list[i] if metadata_list and i < len(metadata_list) else None

                self.upload_image(img_path, description=desc, metadata=meta)
                uploaded_ids.append(Path(img_path).stem)

            except Exception as e:
                print(f"Failed to upload {img_path}: {e}", file=sys.stderr)

        return uploaded_ids

    def visual_question_answering(
        self,
        image_path: str,
        question: str,
        generate_answer: bool = True,
    ) -> MultimodalQueryResult:
        """
        视觉问答（VQA）：针对图像中的具体内容回答问题。

        典型应用：
        - 数学题：根据函数图像求最值
        - 物理题：分析受力示意图
        - 化学题：识别分子结构图
        - 生物题：解析细胞结构图

        Args:
            image_path: 问题涉及的图像路径
            question: 具体问题
            generate_answer: 是否调用 LLM 生成答案

        Returns:
            VQA 结果
        """
        # 分析图像内容（供 image_analysis 字段与相关图检索使用）
        analysis = self.analyze_image(image_path)

        # 视觉模型不可用时（欠费/配额/网络）不要拿错误信息去生成答案
        if analysis.get("error"):
            reason = str(analysis.get("error") or "视觉模型未返回图像描述")
            result = MultimodalQueryResult(
                question=question,
                answer=f"图像识别未成功，暂时无法基于这张图片作答（{reason}）。"
                       "请稍后重试，或先把题目文字发给我。",
                sources=[],
                stage="unknown",
                related_images=[],
                image_analysis=analysis,
                is_visual_query=True,
            )
            return result

        result = MultimodalQueryResult(
            question=question,
            answer="",
            sources=[],
            stage="unknown",
            related_images=[],
            image_analysis=analysis,
            is_visual_query=True,
        )

        if generate_answer:
            result.answer = self._generate_vqa_answer(image_path, question)

        return result

    def _generate_vqa_answer(self, image_path: str, question: str) -> str:
        """视觉模型直接看图作答；无视觉后端时回退到编排器生成模型。"""
        try:
            if self.embedder.model_type == "deepseek-vl":
                return self.embedder.vqa(image_path, question)
        except Exception as e:
            print(f"VQA via vision model failed: {e}", file=sys.stderr)

        if self._orchestrator is not None:
            try:
                gen = self._orchestrator.registry.resolve("generator")
                return gen.generate(
                    question=f"【图片问题】\n{question}", context_chunks=[]
                )
            except Exception as e:
                print(f"VQA fallback generation failed: {e}", file=sys.stderr)
        return ""

    def extract_problem(self, image_path: str) -> dict:
        """拍题识别：从题目图片中提取结构化题目（DeepSeek 原生多模态）。

        Returns:
            dict with question / options / subject / type / raw
        """
        prompt = (
            "你是教育题目识别助手。请识别图片中的题目，并严格按JSON格式输出：\n"
            '{"question": "题目完整文本", "options": ["A. ...", "B. ..."], '
            '"subject": "学科（数学/物理/化学等，无法判断则为空字符串）", '
            '"type": "choice/fill/calculation/unknown"}\n'
            "要求：\n"
            "1. question 必须完整保留题目原文（含公式，用 LaTeX 行内 $...$ 表示）\n"
            "2. options 是选项列表，没有选项则为空数组\n"
            "3. 只输出JSON，不要输出任何其他内容"
        )
        raw = self.embedder.get_description(image_path, prompt=prompt)

        import json as _json
        import re as _re

        match = _re.search(r"\{[\s\S]*\}", raw)
        if not match:
            return {"question": raw, "options": [], "subject": "", "type": "unknown", "raw": raw}
        try:
            data = _json.loads(match.group())
            return {
                "question": str(data.get("question", "")).strip(),
                "options": data.get("options", []) or [],
                "subject": str(data.get("subject", "")).strip(),
                "type": str(data.get("type", "unknown")).strip(),
                "raw": raw,
            }
        except _json.JSONDecodeError:
            return {"question": raw, "options": [], "subject": "", "type": "unknown", "raw": raw}

    def solve_from_image(
        self,
        image_path: str,
        question: str = "",
        verify: bool = True,
        student_answer: str | None = None,
        correct_answer: str | None = None,
        top_k: int = 3,
    ) -> MultimodalQueryResult:
        """拍题闭环：识别 → 教材检索 + KG → 生成 → 事实校验 →（可选）错题诊断。

        与 `visual_question_answering` 的区别：不再让视觉模型裸答，而是把识别出的标准
        题干送进主链路 Orchestrator（`dense_lexical` + `kg_ppr_lexical` + LLM + Verifier），
        答案因此带教材来源、图谱上下文与校验结果，并记录 `vlm_extract_ms`。

        Args:
            image_path: 题目图片路径
            question: 附加提问（可选，会拼接在题干后）
            verify: 是否跑事实校验（默认 True）
            student_answer: 学生手写作答；给出时自动串联诊断 + 知识追踪
            correct_answer: 参考答案；缺省用生成答案
            top_k: 返回的相关图片数量

        Returns:
            MultimodalQueryResult（sources / kg_enrichment / verification / timings / diagnosis）
        """
        t_start = time.perf_counter()
        extracted = self.extract_problem(image_path)
        vlm_ms = round((time.perf_counter() - t_start) * 1000, 1)

        problem = str(extracted.get("question") or "").strip()
        if not problem:
            # 识别失败绝不能把空串喂进检索器（会命中随机片段并生成看似有理的答案）
            return MultimodalQueryResult(
                question=question or "",
                answer=(
                    "未能从这张图片中识别出题目文字。请换一张更清晰、正对题目的照片，"
                    "或直接输入题目文字。"
                ),
                stage="unknown",
                sources=[],
                image_analysis=extracted,
                is_visual_query=True,
                error="vlm_extract_empty",
                timings={"vlm_extract_ms": vlm_ms, "total_ms": vlm_ms},
            )

        query_text = problem
        options = extracted.get("options") or []
        if isinstance(options, list) and options:
            query_text += "\n" + "\n".join(str(o) for o in options)
        if question and question.strip():
            query_text += f"\n补充问题：{question.strip()}"

        if self._orchestrator is None:
            return MultimodalQueryResult(
                question=query_text,
                answer="已识别题目，但教材检索链路未初始化，暂时无法给出带出处的解答。",
                stage=extracted.get("subject") or "unknown",
                sources=[],
                image_analysis=extracted,
                is_visual_query=True,
                error="orchestrator_unavailable",
                timings={"vlm_extract_ms": vlm_ms, "total_ms": vlm_ms},
            )

        result = self._orchestrator.query(query_text, verify=verify)
        timings = dict(result.timings or {})
        timings["vlm_extract_ms"] = vlm_ms
        timings["total_ms"] = round(sum(
            timings.get(k, 0.0) for k in
            ("vlm_extract_ms", "analysis_ms", "retrieval_ms", "kg_ms", "llm_ms", "verifier_ms")
        ), 1)

        try:
            related = self.search_similar_images(image_path, top_k=top_k)
        except Exception as e:  # CLIP 未安装 / 图像库为空都不该毁掉整个拍题链路
            print(f"Similar image search skipped: {e}", file=sys.stderr)
            related = []

        out = MultimodalQueryResult(
            question=query_text,
            answer=result.answer,
            stage=result.stage,
            sources=result.sources,
            analysis=result.analysis,
            kg_enrichment=result.kg_enrichment,
            verification=result.verification,
            clarification=result.clarification,
            cache_hit=result.cache_hit,
            timings=timings,
            related_images=related,
            image_analysis=extracted,
            is_visual_query=True,
        )

        if student_answer is not None and str(student_answer).strip():
            out.diagnosis = self._diagnose_answer(
                problem, str(student_answer), correct_answer or result.answer,
            )
        return out

    def _diagnose_answer(
        self, question: str, student_answer: str, correct_answer: str,
    ) -> dict:
        """诊断学生作答并更新掌握度；失败时返回错误字典而不是抛异常。"""
        try:
            result = self._orchestrator.diagnose(question, student_answer, correct_answer)
            raw = result.to_dict() if hasattr(result, "to_dict") else result
            mastery = None
            try:
                mastery = self._orchestrator.mastery
            except Exception:
                pass
            kp = raw.get("knowledge_point") if isinstance(raw, dict) else None
            return {
                "diagnosis": raw,
                "knowledge_point": kp,
                "mastery": (mastery or {}).get(kp) if kp and mastery else None,
            }
        except Exception as e:
            print(f"Diagnosis after VQA failed: {e}", file=sys.stderr)
            return {"error": str(e)}

    def create_visual_dataset(
        self,
        images_dir: str,
        output_path: str,
        auto_describe: bool = True,
    ) -> int:
        """
        从目录创建视觉数据集（用于训练/测试）。

        Args:
            images_dir: 图像目录
            output_path: 输出 JSON 文件路径
            auto_describe: 是否自动生成描述

        Returns:
            处理的图像数量
        """
        import json
        from pathlib import Path

        dataset = []
        image_files = list(Path(images_dir).glob("*.{png,jpg,jpeg,gif}"))

        for img_path in image_files:
            entry = {
                "path": str(img_path),
                "id": img_path.stem,
            }

            if auto_describe:
                analysis = self.analyze_image(str(img_path))
                entry["description"] = analysis.get("description", "")
                entry["analysis"] = analysis.get("analysis", {})

            dataset.append(entry)

        # 保存数据集
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)

        return len(dataset)


def create_multimodal_pipeline(
    use_clip: bool = True,
    clip_model: str = "ViT-B/32",
    use_vision_api: bool = False,
    persist_dir: str | None = None,
    orchestrator=None,
) -> MultimodalRAGPipeline:
    """工厂函数：创建多模态 RAG 管线。

    Args:
        use_clip: 使用本地 CLIP 模型
        clip_model: CLIP 模型名称
        use_vision_api: 使用 DeepSeek 原生多模态做图像理解（走 API）
        persist_dir: ChromaDB 持久化目录
        orchestrator: 可选的共享 EducationOrchestrator 单例（传入时复用其 VectorStore 与状态）

    Returns:
        配置好的多模态管线实例
    """
    from kag_pro.utils.config import get_config

    if orchestrator is None:
        from kag_pro.core.bootstrap import create_default_registry
        from kag_pro.core.event_bus import EventBus
        from kag_pro.orchestration.orchestrator import EducationOrchestrator

        registry = create_default_registry(use_kg=True, persist_dir=persist_dir)
        orchestrator = EducationOrchestrator(registry, EventBus())
        vector_store = registry.resolve("vector-store")
    else:
        vector_store = orchestrator.registry.resolve("vector-store")

    # 创建多模态嵌入器
    if use_vision_api:
        embedder = MultimodalImageEmbedder(
            model_type="deepseek-vl",
            device="cpu",
            api_key=get_config()["openai_api_key"],
            base_url=get_config()["openai_base_url"],
            model_name=get_config()["vision_model"],
        )
    else:
        embedder = MultimodalImageEmbedder(
            model_type="clip",
            model_name=clip_model,
        )

    return MultimodalRAGPipeline(
        vector_store=vector_store,
        embedder=embedder,
        orchestrator=orchestrator,
    )
