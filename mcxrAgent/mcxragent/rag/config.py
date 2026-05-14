"""Configuration for RAG system."""

from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path


@dataclass
class RAGConfig:
    """Configuration for the RAG (Retrieval-Augmented Generation) system.

    Attributes:
        clip_model_name: HuggingFace model identifier for CLIP
        embedding_dim: Dimension of embedding vectors
        index_type: Type of FAISS index ("Flat", "IVFFlat", "IVFPQ")
        nlist: Number of clusters for IVF indices
        nprobe: Number of clusters to search during retrieval
        index_path: Path to save/load FAISS index
        metadata_path: Path to save/load metadata JSON
        images_path: Path to store uploaded images
        default_top_k: Default number of results to retrieve
        similarity_threshold: Minimum similarity score for results
        device: Device for model inference ("cuda" or "cpu")
        cache_dir: Optional cache directory for model weights
    """

    # Embedding settings
    clip_model_name: str = "openai/clip-vit-base-patch32"
    embedding_dim: int = 512  # CLIP ViT-B/32 embedding dimension

    # FAISS settings
    index_type: str = "Flat"  # "Flat" for smaller datasets, "IVFFlat" for larger
    nlist: int = 100  # Number of clusters for IVF index
    nprobe: int = 10  # Number of clusters to search
    # Storage paths
    # index_path: Path = field(default_factory=lambda: Path( "/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/scripts/data/rag_mia/faiss_index"))
    # metadata_path: Path = field(default_factory=lambda: Path( "/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/scripts/data/rag_mia/metadata.json"))
    # images_path: Path = field(default_factory=lambda: Path( "/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/scripts/data/rag_mia/images"))
    index_path: Path = field(default_factory=lambda: Path( "/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/scripts/data/rag_iu/faiss_index"))
    metadata_path: Path = field(default_factory=lambda: Path( "/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/scripts/data/rag_iu/metadata.json"))
    images_path: Path = field(default_factory=lambda: Path( "/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/scripts/data/rag_iu/images"))
    # index_path: Path = field(default_factory=lambda: Path( "/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/scripts/data/mimic_cxr/faiss_index"))
    # metadata_path: Path = field(default_factory=lambda: Path( "/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/scripts/data/mimic_cxr/metadata.json"))
    # images_path: Path = field(default_factory=lambda: Path( "/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/scripts/data/mimic_cxr/images"))


    # Retrieval settings
    default_top_k: int = 1
    similarity_threshold: float = 0.0  # 0 means no threshold

    # Device settings
    device: str = "cuda"
    cache_dir: Optional[str] = None

    def __post_init__(self):
        """Convert string paths to Path objects if necessary."""
        if isinstance(self.index_path, str):
            self.index_path = Path(self.index_path)
        if isinstance(self.metadata_path, str):
            self.metadata_path = Path(self.metadata_path)
        if isinstance(self.images_path, str):
            self.images_path = Path(self.images_path)
