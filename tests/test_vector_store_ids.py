"""Chunk id 生成必须确定、可重入：重索引同一批教材不能产生重复行。"""

from __future__ import annotations

import hashlib

from kag_pro.core.vector_store import VectorStore


def _hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def test_ids_are_order_independent():
    a = ["一元二次方程", "判别式", "牛顿第二定律"]
    b = ["牛顿第二定律", "一元二次方程", "判别式"]

    ids_a = set(VectorStore.build_chunk_ids(a, _hash))
    ids_b = set(VectorStore.build_chunk_ids(b, _hash))

    assert ids_a == ids_b
    assert len(ids_a) == 3


def test_reindexing_same_corpus_is_idempotent():
    texts = ["光合作用", "光反应", "暗反应"]
    first = VectorStore.build_chunk_ids(texts, _hash)
    second = VectorStore.build_chunk_ids(list(texts), _hash)

    assert first == second


def test_duplicate_texts_in_one_batch_get_unique_ids():
    texts = ["欧姆定律", "欧姆定律", "欧姆定律"]
    ids = VectorStore.build_chunk_ids(texts, _hash)

    assert len(set(ids)) == 3
    assert ids[0] == _hash("欧姆定律")
    assert ids[1] == f"{_hash('欧姆定律')}_1"
