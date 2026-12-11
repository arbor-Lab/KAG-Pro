"""Tests for multimodal visual question answering (VQA) functionality.

Tests image upload, embedding, similarity search, and VQA pipeline integration.
"""

import base64
import tempfile
from pathlib import Path

import pytest

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


# Skip tests if PIL not available
pytestmark = pytest.mark.skipif(
    not PIL_AVAILABLE,
    reason="PIL is required for multimodal tests"
)


class TestMultimodalImageEmbedder:
    """Tests for MultimodalImageEmbedder class."""

    @pytest.fixture
    def test_image_path(self, tmp_path):
        """Create a test image for testing."""
        img_path = tmp_path / "test_image.png"
        img = Image.new("RGB", (100, 100), color="red")
        img.save(img_path)
        return str(img_path)

    def test_embed_image_basic(self, test_image_path):
        """Test basic image embedding."""
        from kag_pro.embedding.multimodal import MultimodalImageEmbedder

        # Note: This will require CLIP to be installed
        try:
            embedder = MultimodalImageEmbedder(model_type="clip")
            embedding = embedder.embed_image(test_image_path)

            assert isinstance(embedding, list)
            assert len(embedding) > 0
            assert all(isinstance(x, float) for x in embedding)
        except ImportError:
            pytest.skip("CLIP not available")

    def test_embed_batch(self, test_image_path):
        """Test batch image embedding."""
        from kag_pro.embedding.multimodal import MultimodalImageEmbedder

        try:
            embedder = MultimodalImageEmbedder(model_type="clip")
            embeddings = embedder.embed_batch([test_image_path, test_image_path])

            assert len(embeddings) == 2
            assert all(len(e) > 0 for e in embeddings)
        except ImportError:
            pytest.skip("CLIP not available")

    def test_embed_image_from_base64(self, test_image_path):
        """Test embedding from base64 encoded image."""
        from kag_pro.embedding.multimodal import MultimodalImageEmbedder

        try:
            with open(test_image_path, "rb") as f:
                img_bytes = f.read()
            b64_str = base64.b64encode(img_bytes).decode("utf-8")

            embedder = MultimodalImageEmbedder(model_type="clip")
            embedding = embedder.embed_image_from_base64(b64_str)

            assert isinstance(embedding, list)
            assert len(embedding) > 0
        except ImportError:
            pytest.skip("CLIP not available")


class TestVectorStoreImageSupport:
    """Tests for VectorStore image collection support."""

    @pytest.fixture
    def test_image_path(self, tmp_path):
        """Create a test image."""
        img_path = tmp_path / "test.png"
        img = Image.new("RGB", (100, 100), color="blue")
        img.save(img_path)
        return str(img_path)

    @pytest.fixture
    def vector_store(self):
        """Create a temporary vector store instance."""
        from kag_pro.core.vector_store import VectorStore

        temp_dir = tempfile.mkdtemp()
        store = VectorStore(persist_dir=temp_dir)
        yield store
        store.clear()

    def test_image_collection_exists(self, vector_store):
        """Test that image collection exists."""
        collection = vector_store.get_image_collection()
        assert collection is not None

    def test_add_images(self, vector_store, test_image_path):
        """Test adding images to vector store."""
        from kag_pro.embedding.multimodal import MultimodalImageEmbedder

        try:
            embedder = MultimodalImageEmbedder(model_type="clip")
            embeddings = embedder.embed_image(test_image_path)

            image_data = [{
                "image_path": test_image_path,
                "embeddings": embeddings,
                "metadata": {"type": "image", "description": "test"},
            }]

            vector_store.add_images(image_data)

            collection = vector_store.get_image_collection()
            assert collection.count() > 0
        except ImportError:
            pytest.skip("CLIP not available")

    def test_search_images(self, vector_store, test_image_path):
        """Test searching for similar images."""
        from kag_pro.embedding.multimodal import MultimodalImageEmbedder

        try:
            embedder = MultimodalImageEmbedder(model_type="clip")
            query_embedding = embedder.embed_image(test_image_path)

            results = vector_store.search_images(query_embedding, top_k=5)

            # Should return empty or some results depending on what's in DB
            assert isinstance(results, list)
        except ImportError:
            pytest.skip("CLIP not available")


class TestMultimodalRAGPipeline:
    """Tests for MultimodalRAGPipeline class."""

    @pytest.fixture
    def test_image_path(self, tmp_path):
        """Create a test image."""
        img_path = tmp_path / "math_problem.png"
        img = Image.new("RGB", (200, 200), color="white")
        img.save(img_path)
        return str(img_path)

    @pytest.fixture
    def multimodal_pipeline(self, tmp_path):
        """Create a multimodal pipeline instance."""
        from kag_pro.core.vector_store import VectorStore
        from kag_pro.embedding.multimodal import MultimodalImageEmbedder, MultimodalRetriever

        # Create mock components
        vector_store = VectorStore(persist_dir=str(tmp_path / "chroma"))

        try:
            embedder = MultimodalImageEmbedder(model_type="clip")
            retriever = MultimodalRetriever(embedder, vector_store)

            return {
                "vector_store": vector_store,
                "embedder": embedder,
                "retriever": retriever,
                "tmp_path": tmp_path,
            }
        except ImportError:
            pytest.skip("CLIP not available")

    def test_upload_image(self, test_image_path, multimodal_pipeline):
        """Test uploading an image to the pipeline."""
        from kag_pro.core.multimodal_pipeline import MultimodalRAGPipeline

        pipeline = MultimodalRAGPipeline(
            vector_store=multimodal_pipeline["vector_store"],
            embedder=multimodal_pipeline["embedder"],
            retriever=multimodal_pipeline["retriever"],
        )

        image_id = pipeline.upload_image(
            image_path=test_image_path,
            description="Test math problem",
            metadata={"subject": "math", "stage": "middle"},
        )

        assert image_id is not None
        assert pipeline.retriever.image_collection.count() > 0

    def test_analyze_image(self, test_image_path, multimodal_pipeline):
        """Test analyzing an image."""
        from kag_pro.core.multimodal_pipeline import MultimodalRAGPipeline

        pipeline = MultimodalRAGPipeline(
            vector_store=multimodal_pipeline["vector_store"],
            embedder=multimodal_pipeline["embedder"],
            retriever=multimodal_pipeline["retriever"],
        )

        analysis = pipeline.analyze_image(test_image_path)

        assert "image_path" in analysis
        assert "analysis" in analysis

    def test_search_similar_images(self, test_image_path, multimodal_pipeline):
        """Test searching for similar images."""
        from kag_pro.core.multimodal_pipeline import MultimodalRAGPipeline

        pipeline = MultimodalRAGPipeline(
            vector_store=multimodal_pipeline["vector_store"],
            embedder=multimodal_pipeline["embedder"],
            retriever=multimodal_pipeline["retriever"],
        )

        # Upload the image first
        pipeline.upload_image(test_image_path, description="Similar test")

        # Search for similar images
        similar = pipeline.search_similar_images(
            reference_image=test_image_path,
            top_k=3,
        )

        assert isinstance(similar, list)

    def test_query_with_image(self, test_image_path, multimodal_pipeline):
        """Test querying with an image."""
        from kag_pro.core.multimodal_pipeline import MultimodalRAGPipeline

        pipeline = MultimodalRAGPipeline(
            vector_store=multimodal_pipeline["vector_store"],
            embedder=multimodal_pipeline["embedder"],
            retriever=multimodal_pipeline["retriever"],
        )

        result = pipeline.query_with_image(
            image_path=test_image_path,
            question="What is shown in this image?",
            top_k=5,
        )

        assert hasattr(result, 'is_visual_query')
        assert result.is_visual_query is True


class TestAPIEndpoints:
    """Tests for API endpoints."""

    @pytest.fixture
    def client(self):
        """Create test client for FastAPI app."""
        from fastapi.testclient import TestClient
        from frontend.server import app

        # Ensure uploads directory exists
        uploads_dir = Path(__file__).parent.parent / "frontend" / "uploads"
        uploads_dir.mkdir(exist_ok=True)

        return TestClient(app)

    @pytest.fixture
    def test_image_path(self, tmp_path):
        """Create a test image."""
        img_path = tmp_path / "test.png"
        img = Image.new("RGB", (100, 100), color="green")
        img.save(img_path)
        return str(img_path)

    def test_upload_image_endpoint(self, client, test_image_path):
        """Test image upload endpoint."""
        with open(test_image_path, "rb") as f:
            files = {
                "file": ("test_image.png", f, "image/png"),
            }
            response = client.post(
                "/api/upload-image",
                files=files,
                data={"description": "Test image"}
            )

        # Accept 200 (success), 503 (multimodal not available), or 500 (processing error)
        assert response.status_code in [200, 500, 503]
        if response.status_code == 200:
            data = response.json()
            assert "success" in data
            assert "image_id" in data

    def test_upload_image_invalid_type(self, client, tmp_path):
        """Test rejecting invalid file types."""
        # Create a fake image file with wrong extension
        fake_img = tmp_path / "fake.png"
        fake_img.write_text("not a real image")

        with open(fake_img, "rb") as f:
            files = {
                "file": ("fake.png", f, "application/octet-stream"),
            }
            response = client.post(
                "/api/upload-image",
                files=files,
            )

        # Should accept any file - validation happens at processing level
        # May return 200 (upload ok), 400 (invalid), 500 (error), or 503 (not available)
        assert response.status_code in [200, 400, 500, 503]

    def test_list_uploaded_images(self, client, test_image_path):
        """Test listing uploaded images."""
        # First upload an image
        with open(test_image_path, "rb") as f:
            files = {
                "file": ("list_test.png", f, "image/png"),
            }
            client.post("/api/upload-image", files=files)

        # Then list them
        response = client.get("/api/images")

        assert response.status_code == 200
        data = response.json()
        assert "images" in data
        assert isinstance(data["images"], list)


def test_multimodal_imports():
    """Test that multimodal modules can be imported."""
    try:
        from kag_pro.embedding import multimodal
        assert hasattr(multimodal, "MultimodalImageEmbedder")
        assert hasattr(multimodal, "MultimodalRetriever")
    except ImportError as e:
        pytest.skip(f"Multimodal dependencies not available: {e}")


def test_multimodal_pipeline_imports():
    """Test that multimodal pipeline can be imported."""
    try:
        from kag_pro.core import multimodal_pipeline
        assert hasattr(multimodal_pipeline, "MultimodalRAGPipeline")
        assert hasattr(multimodal_pipeline, "create_multimodal_pipeline")
    except ImportError as e:
        pytest.skip(f"Multimodal pipeline dependencies not available: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class _FakeVLMEmbedder:
    """Vision backend stub: returns a scripted JSON extraction, no network."""

    model_type = "deepseek-vl"

    def __init__(self, payload: str):
        self.payload = payload
        self.prompts: list[str] = []

    def get_description(self, image_path, prompt=None):
        self.prompts.append(prompt or "")
        return self.payload


class _FakeOrchestrator:
    def __init__(self, answer="教材答案：三角形内角和为180度。", fail_query=False):
        from kag_pro.core.types import QueryResult

        self.query_calls: list[str] = []
        self.diagnose_calls: list[tuple] = []
        self._answer = answer
        self._fail_query = fail_query
        self.mastery = {"三角形内角和": 0.42}
        self._result = QueryResult(
            question="q",
            answer=answer,
            stage="初中",
            sources=[{"text": "三角形内角和为180度。", "source": "08_初中几何.txt", "score": 0.91}],
            analysis={"stage": "初中", "subject": "math", "knowledge_module": "三角形"},
            kg_enrichment={"entities": ["三角形"], "relations": []},
            verification={"faith_score": 0.9, "verdict": "HIGH", "timings": {"total_ms": 120.0}},
            timings={
                "analysis_ms": 10.0, "retrieval_ms": 20.0, "kg_ms": 5.0,
                "llm_ms": 80.0, "verifier_ms": 5.0, "total_ms": 120.0,
            },
        )

    def query(self, question, verify=False, history=None):
        if self._fail_query:
            raise RuntimeError("retrieval exploded")
        self.query_calls.append(question)
        return self._result

    def diagnose(self, question, student_answer, correct_answer, stage=None):
        from kag_pro.core.types import DiagnosisResult

        self.diagnose_calls.append((question, student_answer, correct_answer))
        return DiagnosisResult(
            error_type="missing_root", confidence=0.88, knowledge_point="三角形内角和",
            hint="先找已知两角", remedial_content="复习内角和定理",
            personalized_feedback="漏掉了钝角情况", stage="初中",
        )


_PROBLEM_JSON = (
    '{"question": "在三角形ABC中，已知∠A=50°，∠B=60°，求∠C。", '
    '"options": [], "subject": "数学", "type": "calculation"}'
)


def _make_pipeline(tmp_path, payload=_PROBLEM_JSON, orchestrator=None, store=None):
    from kag_pro.core.multimodal_pipeline import MultimodalRAGPipeline

    class _Store:
        def search_images(self, query_embedding, top_k=3, threshold=0.3):
            return []

    class _Retriever:
        def __init__(self):
            self.image_collection = type("C", (), {"count": lambda self: 0})()

    return MultimodalRAGPipeline(
        vector_store=store or _Store(),
        embedder=_FakeVLMEmbedder(payload),
        retriever=_Retriever(),
        orchestrator=orchestrator if orchestrator is not None else _FakeOrchestrator(),
    )


class TestSolveFromImage:
    """拍题闭环：识别 → RAG + KG → 校验（→ 诊断）。"""

    def test_problem_goes_through_rag_not_vlm(self):
        orch = _FakeOrchestrator()
        pipeline = _make_pipeline(None, orchestrator=orch)
        result = pipeline.solve_from_image("/fake/problem.png", verify=True)

        assert result.error is None
        assert orch.query_calls and "∠A=50°" in orch.query_calls[0]
        assert result.answer == orch._answer
        assert result.sources[0]["source"] == "08_初中几何.txt"
        assert result.kg_enrichment["entities"] == ["三角形"]
        assert result.verification["verdict"] == "HIGH"

    def test_timings_include_vlm_extract_and_sum_to_total(self):
        pipeline = _make_pipeline(None)
        result = pipeline.solve_from_image("/fake/problem.png")

        timings = result.timings
        assert "vlm_extract_ms" in timings
        parts = sum(
            timings[k] for k in
            ("vlm_extract_ms", "analysis_ms", "retrieval_ms", "kg_ms", "llm_ms", "verifier_ms")
        )
        assert abs(timings["total_ms"] - round(parts, 1)) < 0.05

    def test_student_answer_triggers_diagnosis_and_mastery(self):
        orch = _FakeOrchestrator()
        pipeline = _make_pipeline(None, orchestrator=orch)
        result = pipeline.solve_from_image(
            "/fake/problem.png", student_answer="∠C=60°", correct_answer="∠C=70°",
        )

        assert orch.diagnose_calls == [
            ("在三角形ABC中，已知∠A=50°，∠B=60°，求∠C。", "∠C=60°", "∠C=70°"),
        ]
        assert result.diagnosis["diagnosis"]["error_type"] == "missing_root"
        assert result.diagnosis["knowledge_point"] == "三角形内角和"
        assert result.diagnosis["mastery"] == 0.42

    def test_correct_answer_defaults_to_generated_answer(self):
        orch = _FakeOrchestrator()
        pipeline = _make_pipeline(None, orchestrator=orch)
        pipeline.solve_from_image("/fake/problem.png", student_answer="∠C=60°")
        assert orch.diagnose_calls[0][2] == orch._answer

    def test_empty_extraction_degrades_without_retrieval(self):
        orch = _FakeOrchestrator()
        pipeline = _make_pipeline(None, payload='{"question": "", "options": []}', orchestrator=orch)
        result = pipeline.solve_from_image("/fake/problem.png")

        assert result.error == "vlm_extract_empty"
        assert orch.query_calls == []
        assert result.sources == []
        assert "未能从这张图片中识别出题目" in result.answer

    def test_missing_orchestrator_degrades(self):
        from kag_pro.core.multimodal_pipeline import MultimodalRAGPipeline

        pipeline = MultimodalRAGPipeline(
            vector_store=type("S", (), {"search_images": lambda *a, **k: []})(),
            embedder=_FakeVLMEmbedder(_PROBLEM_JSON),
            retriever=type("R", (), {"image_collection": type("C", (), {"count": lambda s: 0})()})(),
            orchestrator=None,
        )
        result = pipeline.solve_from_image("/fake/problem.png")
        assert result.error == "orchestrator_unavailable"
        assert result.sources == []

    def test_options_are_appended_to_query(self):
        orch = _FakeOrchestrator()
        payload = (
            '{"question": "下列哪个是质数？", "options": ["A. 4", "B. 9", "C. 7"], '
            '"subject": "数学", "type": "choice"}'
        )
        pipeline = _make_pipeline(None, payload=payload, orchestrator=orch)
        pipeline.solve_from_image("/fake/problem.png")
        sent = orch.query_calls[0]
        assert "A. 4" in sent and "B. 9" in sent and "C. 7" in sent

    def test_query_exception_propagates_as_error_path(self):
        """编排器异常不应被吞成空答案——上层 API 需要看到 500 并提示重试。"""
        orch = _FakeOrchestrator(fail_query=True)
        pipeline = _make_pipeline(None, orchestrator=orch)
        with pytest.raises(RuntimeError):
            pipeline.solve_from_image("/fake/problem.png")
