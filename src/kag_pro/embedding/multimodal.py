"""Multimodal visual embedding and image understanding for KAG-Pro.

两类能力分别由不同模型承担：
- CLIP（本地）：图像特征提取与向量化，服务相似题检索
- DeepSeek 原生多模态（API）：图像理解、视觉问答与拍题识别

主要功能：
1. 图像特征提取与向量化
2. 图像描述生成
3. 图文混合检索
4. 教育场景图像理解（数学图表、科学实验等）
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Protocol

from openai import OpenAI

from kag_pro.utils.config import get_config

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    Image = None  # type: ignore[assignment]
    PIL_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import clip
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False


_VQA_PROMPT_TEMPLATE = (
    "你是面向K-12学生的AI学习助手。请仔细观察图片，只基于图片可见信息直接作答，不要编造图片中没有的内容。\n"
    "要求：\n"
    "1. 先给明确结论，再给必要的推导过程或步骤，语言清晰简洁\n"
    "2. 不要以来源声明或“根据图片/资料/教材”等套话开头，不要逐份罗列无关内容\n"
    "3. 若图片信息不足以确认，简短说明无法确认；需要用一般知识补充时，仅在回答末尾简短标注一次“（注：教材未覆盖，以上为一般知识补充）”\n"
    "4. 严禁使用Markdown格式符号（不要用**加粗**、-列表、`代码`）；数学公式一律用LaTeX（行内用 $...$，独立公式用 $$...$$）\n\n"
    "学生问题：{question}"
)


class VisionAPIError(RuntimeError):
    """视觉模型调用失败（欠费、配额、网络等）。

    错误信息绝不能作为"图像描述"回流到提示词，否则生成模型会把服务端错误
    当成图片内容讲解，产出与图片无关的答案。
    """


class ImageEmbedderPort(Protocol):
    """图像嵌入器的协议接口。"""

    def embed_image(self, image_path: str) -> list[float]:
        """将图像转换为向量表示。"""
        ...

    def embed_text(self, text: str) -> list[float]:
        """将文本转换为向量表示（用于跨模态检索）。"""
        ...

    def embed_batch(self, images: list[str]) -> list[list[float]]:
        """批量处理图像嵌入。"""
        ...


class MultimodalImageEmbedder:
    """多模态图像嵌入器：CLIP 做本地图片向量，DeepSeek 原生多模态做图像理解。"""

    def __init__(
        self,
        model_type: str = "clip",
        device: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model_name: str | None = None,
        **kwargs,
    ):
        """
        Args:
            model_type: 模型类型，可选 "clip"（本地图片向量）、"deepseek-vl"（图像理解）
            device: 计算设备，"cpu" 或 "cuda"
            api_key: OpenAI 兼容 API key（deepseek-vl 使用）
            base_url: OpenAI 兼容 base_url（deepseek-vl 使用）
            model_name: 视觉模型名（deepseek-vl 使用，默认取配置 vision_model）
            **kwargs: 其他参数
        """
        if not TORCH_AVAILABLE:
            raise ImportError("torch is required for multimodal embedding")

        self.model_type = model_type
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.api_key = api_key
        self.base_url = base_url
        self.vision_model = model_name
        self.model = None
        self.preprocessor = None

        if model_type == "clip":
            self._init_clip(**kwargs)
        elif model_type == "deepseek-vl":
            # 走 OpenAI 兼容接口，无需本地模型加载
            config = get_config()
            self.api_key = self.api_key or config["openai_api_key"]
            self.base_url = self.base_url or config["openai_base_url"]
            self.vision_model = self.vision_model or config["vision_model"]
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

    def _init_clip(self, model_name: str = "ViT-B/32"):
        """初始化 CLIP 模型。"""
        if not CLIP_AVAILABLE:
            raise ImportError("clip is required. Install with: pip install kag-pro[clip-embed]")

        # 日志写 stderr：避免污染 stdio MCP 协议的 stdout 流
        import sys as _sys
        print(f"Loading CLIP model: {model_name}...", file=_sys.stderr)
        self.model, self.preprocessor = clip.load(model_name, device=self.device, jit=False)
        self.model.eval()
        print(f"CLIP model loaded on {self.device}", file=_sys.stderr)

    def embed_image(self, image_path: str) -> list[float]:
        """将图像转换为向量表示。"""
        image = Image.open(image_path).convert("RGB")
        return self._embed_image_pil(image)

    def embed_image_from_base64(self, base64_str: str) -> list[float]:
        """从 base64 字符串加载并嵌入图像。"""
        image_data = base64.b64decode(base64_str)
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        return self._embed_image_pil(image)

    def _embed_image_pil(self, image: Image.Image) -> list[float]:
        """从 PIL Image 对象嵌入图像。

        只有 CLIP 产生真正的图像向量；DeepSeek 原生多模态用于图像理解，
        图片向量仍由本地 CLIP 承担（相似题检索依赖同一向量空间）。
        """
        if self.model_type == "clip":
            return self._clip_embed_image(image)
        raise ValueError(
            f"model_type={self.model_type} 不产生图像向量；图片向量请使用 clip"
        )

    def _clip_embed_image(self, image: Image.Image) -> list[float]:
        """使用 CLIP 嵌入图像。"""
        with torch.no_grad():
            image_features = self.model.encode_image(self.preprocessor(image).unsqueeze(0).to(self.device))
            features = image_features.squeeze().cpu().numpy().tolist()
            return features

    def embed_text(self, text: str) -> list[float]:
        """嵌入文本（仅 CLIP 支持）。"""
        if self.model_type != "clip":
            raise NotImplementedError("Text embedding only supported for CLIP")

        if not CLIP_AVAILABLE:
            raise ImportError("clip is required for text embedding")

        with torch.no_grad():
            text_tokens = clip.tokenize([text]).to(self.device)
            text_features = self.model.encode_text(text_tokens)
            features = text_features.squeeze().cpu().numpy().tolist()
            return features

    def embed_batch(self, images: list[str]) -> list[list[float]]:
        """批量嵌入图像。"""
        return [self.embed_image(img) for img in images]

    def get_description(self, image_path: str, prompt: str = "请详细描述这张图片的内容，包括其中的文字、公式、图表等信息。") -> str:
        """为图像生成描述（DeepSeek 原生多模态）。"""
        if self.model_type != "deepseek-vl":
            raise NotImplementedError("Description generation requires the deepseek-vl backend")

        return self._deepseek_vl_generate_description(image_path, prompt)

    def vqa(self, image_path: str, question: str) -> str:
        """基于图像直接回答问题（视觉模型一步作答）。

        比"先描述、再交给文本模型"更可靠：文本模型是推理型，无上下文生成会
        间歇性把 token 预算耗在思维链上、返回空正文（前端表现为"无回答"）。
        """
        if self.model_type != "deepseek-vl":
            raise NotImplementedError("VQA requires the deepseek-vl backend")

        prompt = _VQA_PROMPT_TEMPLATE.format(question=question)
        return self._deepseek_vl_generate_description(image_path, prompt)

    def _deepseek_vl_generate_description(self, image_path: str, prompt: str) -> str:
        """调用 DeepSeek 原生多模态生成图像描述（OpenAI 兼容 image_url 消息）。"""
        try:
            if not self.api_key:
                raise ValueError("视觉模型 API key 未配置")
            data = base64.b64encode(Path(image_path).read_bytes()).decode()
            suffix = Path(image_path).suffix.lower().lstrip(".") or "png"
            mime = "image/jpeg" if suffix in ("jpg", "jpeg") else f"image/{suffix}"

            client = OpenAI(api_key=self.api_key, base_url=self.base_url)
            resp = client.chat.completions.create(
                model=self.vision_model,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url",
                         "image_url": {"url": f"data:{mime};base64,{data}"}},
                    ],
                }],
                max_tokens=get_config()["vision_max_tokens"],
            )
            text = (resp.choices[0].message.content or "").strip()
            if not text:
                raise VisionAPIError("视觉模型返回空内容（token 预算可能被推理过程耗尽）")
            return text

        except VisionAPIError:
            raise
        except Exception as e:
            # 错误信息绝不回流入提示词——见 VisionAPIError 的说明
            raise VisionAPIError(f"视觉模型调用失败：{e}") from e


class MultimodalRetriever:
    """多模态检索器，支持图像 - 文本混合查询。"""

    def __init__(self, embedder: MultimodalImageEmbedder, vector_store):
        """
        Args:
            embedder: 多模态嵌入器实例
            vector_store: ChromaDB 向量存储实例
        """
        self.embedder = embedder
        self.vector_store = vector_store
        self._image_collection = None

    @property
    def image_collection(self):
        """获取或创建图像向量集合。"""
        if self._image_collection is None:
            self._image_collection = self.vector_store.get_image_collection()
        return self._image_collection

    def add_image(
        self,
        image_path: str,
        metadata: dict | None = None,
        description: str = "",
    ):
        """添加图像到向量数据库。"""
        embeddings = self.embedder.embed_image(image_path)

        doc_metadata = metadata or {}
        doc_metadata["type"] = "image"
        doc_metadata["description"] = description
        doc_metadata["image_path"] = image_path

        self.image_collection.add(
            ids=[Path(image_path).stem],
            embeddings=[embeddings],
            metadatas=[doc_metadata],
        )
        return Path(image_path).stem

    def search(
        self,
        query: str | Image.Image,
        top_k: int = 5,
        threshold: float = 0.3,
    ) -> list[dict]:
        """
        搜索相似图像。query 可以是文本或图像。

        Args:
            query: 文本查询或 PIL Image 对象
            top_k: 返回结果数量
            threshold: 相似度阈值

        Returns:
            搜索结果列表，包含图像路径、元数据和相似度分数
        """
        # Import PIL at runtime for isinstance check
        from PIL import Image as PILImage

        if isinstance(query, str):
            # 文本查询 -> 文本嵌入
            query_vector = self.embedder.embed_text(query)
        elif isinstance(query, PILImage.Image):
            # 图像查询 -> 图像嵌入
            query_vector = self.embedder._clip_embed_image(query)
        else:
            raise ValueError("Query must be a string (text) or PIL Image")

        results = self.image_collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            where={"type": {"$eq": "image"}},
        )

        if not results["metadatas"] or not results["metadatas"][0]:
            return []

        formatted = []
        for i, meta in enumerate(results["metadatas"][0]):
            formatted.append({
                "image_path": meta.get("image_path", ""),
                "description": meta.get("description", ""),
                "score": results["distances"][0][i] if results["distances"] else 0.0,
                "metadata": meta,
            })

        return formatted


# ========== 辅助函数 ==========

def encode_image_to_base64(image_path: str) -> str:
    """将图像编码为 base64 字符串。"""
    image = Image.open(image_path).convert("RGB")
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG", quality=85)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def create_multimodal_embedder(
    model_type: str = "clip",
    model_name: str = "ViT-B/32",
    use_api: bool = False,
    vision_model: str | None = None,
) -> MultimodalImageEmbedder:
    """工厂函数：创建多模态嵌入器。

    Args:
        model_type: "clip"（本地图片向量）或 "deepseek-vl"（原生多模态图像理解）
        model_name: CLIP 模型名称
        use_api: "deepseek-vl" 必须为 True（走 API）
        vision_model: 视觉模型名，默认取配置项 vision_model

    Returns:
        配置好的嵌入器实例
    """
    if model_type == "deepseek-vl":
        if not use_api:
            raise ValueError("deepseek-vl requires API mode")
        return MultimodalImageEmbedder(
            model_type="deepseek-vl",
            device="cpu",  # 走 API 调用，不使用本地设备
            model_name=vision_model,
        )
    else:
        return MultimodalImageEmbedder(
            model_type="clip",
            model_name=model_name,
        )
