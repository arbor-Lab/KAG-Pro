"""Default bootstrap — assembles the PluginRegistry with standard modules.

This replaces the manual wiring that was previously done in RAGPipeline.__init__.
All modules are registered as lazy factories (singletons) so they are only
created when first resolved.
"""

import os

from kag_pro.core.registry import PluginRegistry


def _build_error_classifier():
    """Structured LLM classifier when an API key is configured, offline rule classifier otherwise.

    The classifier itself degrades to the rule path on any API/schema failure, so this factory
    only decides which *primary* path to use.
    """
    from kag_pro.diagnosis.classifier import ErrorClassifier
    from kag_pro.utils.config import get_config

    if not get_config().get("openai_api_key"):
        return ErrorClassifier()
    from kag_pro.diagnosis.classifier import StructuredErrorClassifier

    return StructuredErrorClassifier()


def create_default_registry(
    use_kg: bool = False,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    persist_dir: str | None = None,
) -> PluginRegistry:
    """Create and populate a registry with default module instances.

    Args:
        use_kg: if True, register KG-related services (knowledge-graph, kg-retriever, recommender)
        chunk_size: text splitter chunk size
        chunk_overlap: text splitter chunk overlap
        persist_dir: ChromaDB persistence directory (None = config default)

    Returns:
        A fully populated PluginRegistry.
    """
    from kag_pro.core.embedder import Embedder
    from kag_pro.core.generator import Generator, StubGenerator
    from kag_pro.core.loader import DocumentLoader
    from kag_pro.core.paper_generator import PaperGenerator
    from kag_pro.core.retriever import Retriever
    from kag_pro.core.splitter import ChineseTextSplitter
    from kag_pro.core.vector_store import VectorStore
    from kag_pro.core.verifier import FactualVerifier
    from kag_pro.diagnosis.diagnoser import ErrorDiagnoser
    from kag_pro.evaluation.metrics import RAGEvaluator
    from kag_pro.stage.detector import StageDetector
    from kag_pro.utils.config import get_config

    config = get_config()
    registry = PluginRegistry()

    # === Shared singletons (created lazily on first resolve) ===

    def _build_generator():
        """KAG_LLM_STUB=1 时用离线桩替换真实 LLM，用于本地分层压测 Tier 1。"""
        if os.getenv("KAG_LLM_STUB") == "1":
            return StubGenerator()
        return Generator()

    registry.register("generator", _build_generator)

    registry.register("embedder", lambda: Embedder())

    registry.register(
        "vector-store",
        lambda: VectorStore(persist_dir=persist_dir),
    )

    registry.register(
        "text-splitter",
        lambda: ChineseTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap),
    )

    registry.register(
        "document-loader",
        lambda: DocumentLoader("."),  # directory set at call time
    )

    def _build_retriever():
        from kag_pro.core.hybrid_retriever import HybridRetriever
        from kag_pro.utils.config import get_config

        mode = get_config().get("retrieval_mode", "hybrid_rerank")
        store = registry.resolve("vector-store")
        if mode == "dense_lexical":
            return Retriever(vector_store=store)
        return HybridRetriever(vector_store=store, mode=mode)

    registry.register("retriever", _build_retriever)

    registry.register(
        "verifier",
        lambda: FactualVerifier(
            vector_store=registry.resolve("vector-store"),
            # 主生成器作为兜底判官；VERIFIER_MODEL 设置时优先用它（快速判官）。
            # 不显式传 judge_model 的话，注入的 generator 会顶掉 VERIFIER_MODEL，
            # 生产上实际用 deepseek-v4-pro 逐条判定，实测 verifier_ms 7.7s（应为 ~0.5s）。
            generator=registry.resolve("generator"),
            judge_model=config.get("verifier_model") or None,
        ),
    )

    registry.register("stage-detector", lambda: StageDetector())

    registry.register("error-classifier", _build_error_classifier)

    registry.register(
        "diagnoser",
        lambda: ErrorDiagnoser(
            vector_store=registry.resolve("vector-store"),
            generator=registry.resolve("generator"),
            classifier=registry.resolve("error-classifier"),
        ),
    )

    registry.register(
        "paper-generator",
        lambda: PaperGenerator(generator=registry.resolve("generator")),
    )

    registry.register("evaluator", lambda: RAGEvaluator())

    # === KG-dependent services (optional) ===

    if use_kg:
        from kag_pro.diagnosis.recommender import ExerciseRecommender
        from kag_pro.kg.extractor import EntityExtractor
        from kag_pro.kg.kg_retriever import KGRetriever

        registry.register(
            "knowledge-graph",
            lambda: EntityExtractor.build_default_kg(),
        )

        registry.register(
            "kg-retriever",
            lambda: KGRetriever(
                kg=registry.resolve("knowledge-graph"),
                vector_store=registry.resolve("vector-store"),
                use_ppr=True,
                base_retriever=registry.resolve("retriever"),
            ),
        )

        registry.register(
            "recommender",
            lambda: ExerciseRecommender(
                kg=registry.resolve("knowledge-graph"),
                vector_store=registry.resolve("vector-store"),
                generator=registry.resolve("generator"),
            ),
        )

    return registry
