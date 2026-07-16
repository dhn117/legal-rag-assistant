from legal_rag.embeddings.documents import (
    ChunkDocumentError,
    chunk_to_document,
    document_to_row_mapping,
)


def build_chunk() -> dict[str, object]:
    return {
        "chunk_id": "chk_test_001",
        "document_id": "doc_test_001",
        "title": "中华人民共和国测试法",
        "document_type": "法律",
        "dataset_partition": ("current_core"),
        "article_number": "第一条",
        "content_hash": "content_hash_001",
        "retrieval_text": ("《中华人民共和国测试法》\n第一条 测试正文。"),
        "source_url": ("https://example.test/law"),
    }


def test_chunk_to_langchain_document() -> None:
    document = chunk_to_document(build_chunk())

    assert document.page_content == ("《中华人民共和国测试法》\n第一条 测试正文。")

    assert document.metadata["chunk_id"] == "chk_test_001"

    assert document.metadata["retrieval_text_hash"]


def test_document_row_mapping() -> None:
    document = chunk_to_document(build_chunk())

    mapping = document_to_row_mapping(
        document,
        7,
    )

    assert mapping["row_index"] == 7

    assert mapping["chunk_id"] == "chk_test_001"

    assert mapping["document_id"] == "doc_test_001"


def test_missing_retrieval_text() -> None:
    chunk = build_chunk()
    chunk["retrieval_text"] = ""

    try:
        chunk_to_document(chunk)
    except ChunkDocumentError as exc:
        assert "retrieval_text" in str(exc)
    else:
        raise AssertionError("应当拒绝空 retrieval_text")
