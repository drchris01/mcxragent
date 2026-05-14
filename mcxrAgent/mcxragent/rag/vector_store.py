"""FAISS vector store management for RAG system."""

from typing import List, Tuple, Optional
import numpy as np
from pathlib import Path

try:
    import faiss
except ImportError:
    raise ImportError(
        "FAISS is required for vector storage. "
        "Install with: pip install faiss-cpu (or faiss-gpu for GPU support)"
    )


class FAISSVectorStore:
    """Manages FAISS index for similarity search.

    Supports both text and image embeddings in a unified index.
    Provides methods for building, updating, searching, and persisting the index.

    Attributes:
        embedding_dim: Dimension of embedding vectors
        index_type: Type of FAISS index ("Flat", "IVFFlat", "IVFPQ")
        nlist: Number of clusters for IVF indices
        device: Device for GPU-accelerated search
        index: The FAISS index instance
    """

    def __init__(
        self,
        embedding_dim: int = 512,
        index_type: str = "Flat",
        nlist: int = 100,
        device: str = "cuda"
    ):
        """Initialize FAISS vector store.

        Args:
            embedding_dim: Dimension of embedding vectors
            index_type: Type of FAISS index
                - "Flat": Exact search, good for small datasets (<100K)
                - "IVFFlat": Approximate search, better for larger datasets
                - "IVFPQ": Compressed index, lowest memory usage
            nlist: Number of clusters for IVF indices
            device: Device for GPU-accelerated search ("cuda" or "cpu")
        """
        self.embedding_dim = embedding_dim
        self.index_type = index_type
        self.nlist = nlist
        self.device = device
        self.index: Optional[faiss.Index] = None
        self._is_trained = False

        # Try to use GPU if available and requested
        self._use_gpu = device == "cuda" and hasattr(faiss, "StandardGpuResources")
        if self._use_gpu:
            self._gpu_resources = faiss.StandardGpuResources()

    def _create_index(self) -> faiss.Index:
        """Create a new FAISS index based on configuration.

        Returns:
            New FAISS index instance
        """
        if self.index_type == "Flat":
            # Simple flat index for exact search
            index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product for cosine similarity

        elif self.index_type == "IVFFlat":
            # IVF index with flat quantizer
            quantizer = faiss.IndexFlatIP(self.embedding_dim)
            index = faiss.IndexIVFFlat(
                quantizer,
                self.embedding_dim,
                self.nlist,
                faiss.METRIC_INNER_PRODUCT
            )

        elif self.index_type == "IVFPQ":
            # IVF index with product quantization
            quantizer = faiss.IndexFlatIP(self.embedding_dim)
            # m: number of subquantizers, nbits: bits per subquantizer
            m = 8  # Must divide embedding_dim evenly
            nbits = 8
            index = faiss.IndexIVFPQ(
                quantizer,
                self.embedding_dim,
                self.nlist,
                m,
                nbits
            )

        else:
            raise ValueError(f"Unknown index type: {self.index_type}")

        return index

    def build_index(self, embeddings: np.ndarray) -> None:
        """Build FAISS index from embeddings.

        Args:
            embeddings: Array of shape (n_samples, embedding_dim)
        """
        if embeddings.shape[0] == 0:
            # Create empty index
            self.index = self._create_index()
            self._is_trained = True
            return

        # Ensure float32 type
        embeddings = embeddings.astype(np.float32)

        # Create index
        self.index = self._create_index()

        # Train if necessary (for IVF indices)
        if self.index_type in ["IVFFlat", "IVFPQ"]:
            # Need enough samples for training
            n_samples = embeddings.shape[0]
            if n_samples < self.nlist:
                # Fall back to Flat index if not enough samples
                print(f"Not enough samples ({n_samples}) for IVF index with nlist={self.nlist}. "
                      f"Using Flat index instead.")
                self.index_type = "Flat"
                self.index = self._create_index()
            else:
                print(f"Training FAISS index with {n_samples} samples...")
                self.index.train(embeddings)

        # Add embeddings to index
        self.index.add(embeddings)
        self._is_trained = True

        print(f"Index built with {self.index.ntotal} vectors")

    def add_embeddings(
        self,
        embeddings: np.ndarray,
        ids: Optional[List[int]] = None
    ) -> List[int]:
        """Add new embeddings to the index.

        Args:
            embeddings: Array of shape (n_samples, embedding_dim)
            ids: Optional specific IDs to assign (not used in simple index)

        Returns:
            List of assigned IDs (sequential starting from current index size)
        """
        if self.index is None:
            # Create and train index if not exists
            self.build_index(embeddings)
            return list(range(embeddings.shape[0]))

        embeddings = embeddings.astype(np.float32)
        start_id = self.index.ntotal

        # For IVF indices, we might need to retrain if adding many new vectors
        # For simplicity, we just add (works best with Flat index)
        self.index.add(embeddings)

        return list(range(start_id, start_id + embeddings.shape[0]))

    def remove_embeddings(self, ids: List[int]) -> bool:
        """Remove embeddings by ID.

        Note: FAISS doesn't support efficient removal. This requires index rebuild.
        For better performance, consider marking as deleted and rebuilding periodically.

        Args:
            ids: IDs to remove

        Returns:
            True if successful (always True for this implementation)
        """
        # FAISS doesn't support direct removal for most index types
        # This is a placeholder - actual removal requires index rebuild
        print("Warning: FAISS doesn't support efficient removal. "
              "Consider rebuilding the index for proper removal.")
        return True

    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        nprobe: int = 10
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Search for similar embeddings.

        Args:
            query_embedding: Query vector of shape (embedding_dim,)
            k: Number of results to return
            nprobe: Number of clusters to search (for IVF indices)

        Returns:
            Tuple of (distances, indices) both of shape (k,)
        """
        if self.index is None or self.index.ntotal == 0:
            return np.array([]), np.array([])

        # Ensure proper shape and type
        query = query_embedding.reshape(1, -1).astype(np.float32)

        # Set nprobe for IVF indices
        if hasattr(self.index, 'nprobe'):
            self.index.nprobe = min(nprobe, self.nlist)

        # Search
        k = min(k, self.index.ntotal)  # Can't return more than we have
        distances, indices = self.index.search(query, k)

        return distances[0], indices[0]

    def search_batch(
        self,
        query_embeddings: np.ndarray,
        k: int = 5,
        nprobe: int = 10
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batch search for similar embeddings.

        Args:
            query_embeddings: Query vectors of shape (n_queries, embedding_dim)
            k: Number of results per query
            nprobe: Number of clusters to search

        Returns:
            Tuple of (distances, indices) both of shape (n_queries, k)
        """
        if self.index is None or self.index.ntotal == 0:
            n_queries = query_embeddings.shape[0]
            return np.array([]).reshape(n_queries, 0), np.array([]).reshape(n_queries, 0)

        query_embeddings = query_embeddings.astype(np.float32)

        # Set nprobe for IVF indices
        if hasattr(self.index, 'nprobe'):
            self.index.nprobe = min(nprobe, self.nlist)

        k = min(k, self.index.ntotal)
        distances, indices = self.index.search(query_embeddings, k)

        return distances, indices

    def save(self, path: Path) -> None:
        """Save index to disk.

        Args:
            path: Path to save index file (without extension)
        """
        if self.index is None:
            raise ValueError("No index to save")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Move to CPU before saving if using GPU
        index_to_save = self.index
        if self._use_gpu:
            index_to_save = faiss.index_gpu_to_cpu(self.index)

        faiss.write_index(index_to_save, str(path) + ".faiss")
        print(f"Index saved to {path}.faiss")

    def load(self, path: Path) -> bool:
        """Load index from disk.

        Args:
            path: Path to index file (without extension)

        Returns:
            True if loaded successfully
        """
        path = Path(path)
        index_file = str(path) + ".faiss"

        if not Path(index_file).exists():
            return False

        try:
            self.index = faiss.read_index(index_file)

            # Move to GPU if available
            if self._use_gpu:
                self.index = faiss.index_cpu_to_gpu(
                    self._gpu_resources,
                    0,  # GPU device ID
                    self.index
                )

            self._is_trained = True
            print(f"Index loaded with {self.index.ntotal} vectors")
            return True

        except Exception as e:
            print(f"Error loading index: {e}")
            return False

    def get_index_size(self) -> int:
        """Return number of vectors in index.

        Returns:
            Number of vectors stored in the index
        """
        if self.index is None:
            return 0
        return self.index.ntotal

    def is_trained(self) -> bool:
        """Check if index is trained (for IVF indices).

        Returns:
            True if index is ready for use
        """
        if self.index is None:
            return False
        if hasattr(self.index, 'is_trained'):
            return self.index.is_trained
        return True  # Flat index doesn't need training

    def rebuild_index(self, embeddings: np.ndarray) -> None:
        """Rebuild the entire index from scratch.

        Useful after deletions or when reconfiguring index parameters.

        Args:
            embeddings: Array of shape (n_samples, embedding_dim)
        """
        self.index = None
        self._is_trained = False
        self.build_index(embeddings)
