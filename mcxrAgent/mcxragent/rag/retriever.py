"""High-level RAG retrieval interface."""

from typing import List, Tuple, Optional, Union
from dataclasses import dataclass
from pathlib import Path
import shutil
import numpy as np

from .embeddings import CLIPEmbeddingGenerator
from .vector_store import FAISSVectorStore
from .document_processor import MetadataStore, MedicalCase
from .config import RAGConfig


@dataclass
class RetrievalResult:
    """Result from a RAG retrieval operation.

    Attributes:
        case: The retrieved medical case
        similarity_score: Similarity score (higher is more similar)
        rank: Rank in the retrieval results (1 is most similar)
    """

    case: MedicalCase
    similarity_score: float
    rank: int


class RAGRetriever:
    """High-level interface for RAG retrieval.

    Coordinates embedding generation, vector search, and metadata lookup
    to provide a unified interface for medical case retrieval.

    Attributes:
        config: RAG configuration
        embedding_generator: CLIP embedding generator
        vector_store: FAISS vector store
        metadata_store: Case metadata store
    """

    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        embedding_generator: Optional[CLIPEmbeddingGenerator] = None,
        vector_store: Optional[FAISSVectorStore] = None,
        metadata_store: Optional[MetadataStore] = None
    ):
        """Initialize RAG retriever.

        Args:
            config: RAG configuration (creates default if None)
            embedding_generator: Optional pre-initialized embedding generator
            vector_store: Optional pre-initialized vector store
            metadata_store: Optional pre-initialized metadata store
        """
        self.config = config or RAGConfig()

        # Initialize components
        self.embedding_generator = embedding_generator or CLIPEmbeddingGenerator(
            model_name=self.config.clip_model_name,
            device=self.config.device,
            cache_dir=self.config.cache_dir
        )

        self.vector_store = vector_store or FAISSVectorStore(
            embedding_dim=self.config.embedding_dim,
            index_type=self.config.index_type,
            nlist=self.config.nlist,
            device=self.config.device
        )

        self.metadata_store = metadata_store or MetadataStore(
            metadata_path=self.config.metadata_path
        )

        # Ensure image storage directory exists
        self.config.images_path.mkdir(parents=True, exist_ok=True)

    def _store_image(self, source_path: str, case_id: str) -> str:
        """Copy image to persistent storage.

        Args:
            source_path: Path to source image
            case_id: Case ID for naming

        Returns:
            Path to stored image
        """
        source = Path(source_path)
        if not source.exists():
            raise FileNotFoundError(f"Image not found: {source_path}")

        # Determine target path
        suffix = source.suffix or ".png"
        target_path = self.config.images_path / f"{case_id}{suffix}"

        # Copy file
        shutil.copy2(source, target_path)

        return str(target_path)

    def index_case(
        self,
        report_text: str,
        image_path: str,
        diagnosis: Optional[str] = None,
        findings: Optional[dict] = None,
        patient_age: Optional[int] = None,
        patient_gender: Optional[str] = None,
        study_date: Optional[str] = None,
        tags: Optional[List[str]] = None
    ) -> str:
        """Index a new medical case.

        Args:
            report_text: Medical report text
            image_path: Path to X-ray image
            diagnosis: Primary diagnosis
            findings: Classification findings dictionary
            patient_age: Patient age
            patient_gender: Patient gender
            study_date: Date of study
            tags: List of tags for categorization

        Returns:
            case_id of the indexed case
        """
        # Generate embeddings for both text and image
        text_embedding = self.embedding_generator.encode_text(report_text)
        image_embedding = self.embedding_generator.encode_image(image_path)

        # Combine embeddings (average) for multimodal representation
        combined_embedding = (text_embedding + image_embedding) / 2
        combined_embedding = combined_embedding / np.linalg.norm(combined_embedding)

        # Add to vector store
        embedding_ids = self.vector_store.add_embeddings(combined_embedding.reshape(1, -1))
        embedding_id = embedding_ids[0]

        # Create case metadata
        case = self.metadata_store.add_case(
            report_text=report_text,
            image_path=image_path,  # Will be updated with stored path
            diagnosis=diagnosis,
            findings=findings,
            patient_age=patient_age,
            patient_gender=patient_gender,
            study_date=study_date,
            tags=tags,
            embedding_id=embedding_id
        )

        # Store image and update path
        stored_image_path = self._store_image(image_path, case.case_id)
        self.metadata_store.update_case(case.case_id, {"image_path": stored_image_path})
        case.image_path = stored_image_path

        # Save metadata
        self.metadata_store.save()

        print(f"Indexed case: {case.case_id}")
        return case.case_id

    def index_batch(
        self,
        reports: List[str],
        image_paths: List[str],
        metadata_list: Optional[List[dict]] = None
    ) -> List[str]:
        """Index multiple cases in batch.

        Args:
            reports: List of medical reports
            image_paths: List of image paths
            metadata_list: Optional list of metadata dicts

        Returns:
            List of case_ids
        """
        if len(reports) != len(image_paths):
            raise ValueError("Number of reports must match number of images")

        metadata_list = metadata_list or [{}] * len(reports)

        # Generate embeddings in batch
        text_embeddings = self.embedding_generator.encode_batch_texts(reports)
        image_embeddings = self.embedding_generator.encode_batch_images(image_paths)

        # Combine embeddings
        combined_embeddings = (text_embeddings + image_embeddings) / 2
        # Normalize
        combined_embeddings = combined_embeddings / np.linalg.norm(
            combined_embeddings, axis=1, keepdims=True
        )

        # Add to vector store
        embedding_ids = self.vector_store.add_embeddings(combined_embeddings)

        case_ids = []
        for i, (report, image_path, metadata, emb_id) in enumerate(
            zip(reports, image_paths, metadata_list, embedding_ids)
        ):
            # Create case
            case = self.metadata_store.add_case(
                report_text=report,
                image_path=image_path,
                embedding_id=emb_id,
                **metadata
            )

            # Store image
            stored_path = self._store_image(image_path, case.case_id)
            self.metadata_store.update_case(case.case_id, {"image_path": stored_path})

            case_ids.append(case.case_id)

        self.metadata_store.save()
        print(f"Indexed {len(case_ids)} cases")
        return case_ids

    def retrieve_by_text(
        self,
        query_text: str,
        top_k: int = 5,
        threshold: Optional[float] = None
    ) -> List[RetrievalResult]:
        """Retrieve similar cases using text query.

        Args:
            query_text: Text query (e.g., symptoms, partial report)
            top_k: Number of results to return
            threshold: Minimum similarity threshold (uses config default if None)

        Returns:
            List of RetrievalResult objects sorted by similarity
        """
        threshold = threshold if threshold is not None else self.config.similarity_threshold

        # Generate query embedding
        query_embedding = self.embedding_generator.encode_text(query_text)

        # Search vector store
        distances, indices = self.vector_store.search(
            query_embedding,
            k=top_k,
            nprobe=self.config.nprobe
        )

        # Build results
        results = []
        for rank, (distance, idx) in enumerate(zip(distances, indices), 1):
            if idx < 0:  # FAISS returns -1 for empty slots
                continue

            if threshold and distance < threshold:
                continue

            case = self.metadata_store.get_case_by_embedding_id(int(idx))
            if case:
                results.append(RetrievalResult(
                    case=case,
                    similarity_score=float(distance),
                    rank=rank
                ))

        return results

    def retrieve_by_image(
        self,
        image_path: str,
        top_k: int = 5,
        threshold: Optional[float] = None
    ) -> List[RetrievalResult]:
        """Retrieve similar cases using image query.

        Args:
            image_path: Path to query image
            top_k: Number of results to return
            threshold: Minimum similarity threshold

        Returns:
            List of RetrievalResult objects sorted by similarity
        """
        threshold = threshold if threshold is not None else self.config.similarity_threshold

        # Generate query embedding
        query_embedding = self.embedding_generator.encode_image(image_path)

        # Search vector store
        distances, indices = self.vector_store.search(
            query_embedding,
            k=top_k,
            nprobe=self.config.nprobe
        )

        # Build results
        results = []
        for rank, (distance, idx) in enumerate(zip(distances, indices), 1):
            if idx < 0:
                continue

            if threshold and distance < threshold:
                continue

            case = self.metadata_store.get_case_by_embedding_id(int(idx))
            if case:
                results.append(RetrievalResult(
                    case=case,
                    similarity_score=float(distance),
                    rank=rank
                ))

        return results

    def retrieve_by_multimodal(
        self,
        query_text: str,
        image_path: str,
        text_weight: float = 0.5,
        top_k: int = 5,
        threshold: Optional[float] = None
    ) -> List[RetrievalResult]:
        """Retrieve similar cases using both text and image.

        Args:
            query_text: Text query
            image_path: Path to query image
            text_weight: Weight for text embedding (image_weight = 1 - text_weight)
            top_k: Number of results to return
            threshold: Minimum similarity threshold

        Returns:
            List of RetrievalResult objects sorted by similarity
        """
        threshold = threshold if threshold is not None else self.config.similarity_threshold

        # Generate embeddings
        text_embedding = self.embedding_generator.encode_text(query_text)
        image_embedding = self.embedding_generator.encode_image(image_path)

        # Combine with weights
        combined_embedding = (
            text_weight * text_embedding + (1 - text_weight) * image_embedding
        )
        combined_embedding = combined_embedding / np.linalg.norm(combined_embedding)

        # Search vector store
        distances, indices = self.vector_store.search(
            combined_embedding,
            k=top_k,
            nprobe=self.config.nprobe
        )

        # Build results
        results = []
        for rank, (distance, idx) in enumerate(zip(distances, indices), 1):
            if idx < 0:
                continue

            if threshold and distance < threshold:
                continue

            case = self.metadata_store.get_case_by_embedding_id(int(idx))
            if case:
                results.append(RetrievalResult(
                    case=case,
                    similarity_score=float(distance),
                    rank=rank
                ))

        return results

    def delete_case(self, case_id: str) -> bool:
        """Delete a case from the index and metadata store.

        Note: This removes from metadata but doesn't remove from FAISS index
        (which doesn't support efficient removal). Consider rebuilding the index
        periodically.

        Args:
            case_id: Case to delete

        Returns:
            True if successful
        """
        case = self.metadata_store.get_case(case_id)
        if not case:
            return False

        # Delete image file
        try:
            Path(case.image_path).unlink(missing_ok=True)
        except Exception as e:
            print(f"Warning: Could not delete image file: {e}")

        # Remove from metadata
        self.metadata_store.delete_case(case_id)
        self.metadata_store.save()

        return True

    def update_case(self, case_id: str, updates: dict) -> bool:
        """Update case metadata.

        If report_text or image_path is updated, the embedding will be regenerated.

        Args:
            case_id: Case to update
            updates: Fields to update

        Returns:
            True if successful
        """
        case = self.metadata_store.get_case(case_id)
        if not case:
            return False

        # Check if we need to regenerate embedding
        needs_reindex = "report_text" in updates or "image_path" in updates

        # Update metadata
        self.metadata_store.update_case(case_id, updates)

        if needs_reindex:
            # Get updated case
            updated_case = self.metadata_store.get_case(case_id)

            # Generate new embedding
            text_embedding = self.embedding_generator.encode_text(updated_case.report_text)
            image_embedding = self.embedding_generator.encode_image(updated_case.image_path)

            combined_embedding = (text_embedding + image_embedding) / 2
            combined_embedding = combined_embedding / np.linalg.norm(combined_embedding)

            # Note: FAISS doesn't support efficient update, so we just mark it
            # A full rebuild would be needed for proper update
            print(f"Warning: Embedding update requires index rebuild for full effect")

        self.metadata_store.save()
        return True

    def get_context_for_llm(
        self,
        query_text: Optional[str] = None,
        image_path: Optional[str] = None,
        top_k: int = 3
    ) -> str:
        """Generate formatted context string for LLM from retrieved cases.

        Args:
            query_text: Optional text query
            image_path: Optional image path
            top_k: Number of cases to include

        Returns:
            Formatted context string for LLM prompt
        """
        # Determine retrieval method
        if query_text and image_path:
            results = self.retrieve_by_multimodal(query_text, image_path, top_k=top_k)
        elif query_text:
            results = self.retrieve_by_text(query_text, top_k=top_k)
        elif image_path:
            results = self.retrieve_by_image(image_path, top_k=top_k)
        else:
            return ""

        if not results:
            return "No similar historical cases found in the knowledge base."

        # Format context
        context_parts = [
            f"Found {len(results)} similar historical case(s) from the knowledge base:\n"
        ]
        
        for result in results:
            case = result.case
            context_parts.append(f"\n--- Case {result.rank} (Similarity: {result.similarity_score:.3f}) ---")
            context_parts.append(f"Case ID: {case.case_id}")

            if case.diagnosis:
                context_parts.append(f"Diagnosis: {case.diagnosis}")

            if case.findings:
                findings_str = ", ".join(
                    f"{k}: {v:.2f}" for k, v in list(case.findings.items())[:5]
                )
                context_parts.append(f"Key Findings: {findings_str}")

            # Include report excerpt
            report_excerpt = case.report_text[:500]
            if len(case.report_text) > 500:
                report_excerpt += "..."
            context_parts.append(f"Report Excerpt: {report_excerpt}")

            if case.tags:
                context_parts.append(f"Tags: {', '.join(case.tags)}")

        context_parts.append(
            "\n---\nPlease use these historical cases as reference, "
            "but base your final diagnosis on the current patient's specific findings."
        )

        return "\n".join(context_parts)

    def save(self) -> None:
        """Save all components to disk."""
        self.vector_store.save(self.config.index_path)
        self.metadata_store.save()
        print("RAG system saved successfully")

    def load(self) -> bool:
        """Load all components from disk.

        Returns:
            True if successful, False if no existing index found
        """
        index_loaded = self.vector_store.load(self.config.index_path)
        metadata_loaded = self.metadata_store.load()

        if index_loaded and metadata_loaded:
            print(f"RAG system loaded with {self.vector_store.get_index_size()} cases")
            return True
        elif metadata_loaded:
            print("Metadata loaded but no vector index found. Rebuild may be needed.")
            return True
        else:
            return False

    def get_stats(self) -> dict:
        """Get statistics about the knowledge base.

        Returns:
            Dictionary with statistics
        """
        stats = self.metadata_store.get_stats()
        stats["vector_index_size"] = self.vector_store.get_index_size()
        stats["index_type"] = self.config.index_type
        stats["embedding_dim"] = self.config.embedding_dim
        return stats

    def rebuild_index(self) -> bool:
        """Rebuild the FAISS index from existing metadata.

        Useful after deletions or when index needs to be regenerated.

        Returns:
            True if successful
        """
        cases = self.metadata_store.get_all_cases()

        if not cases:
            print("No cases to index")
            return False

        print(f"Rebuilding index with {len(cases)} cases...")

        # Generate embeddings for all cases
        reports = [case.report_text for case in cases]
        image_paths = [case.image_path for case in cases]

        text_embeddings = self.embedding_generator.encode_batch_texts(reports)
        image_embeddings = self.embedding_generator.encode_batch_images(image_paths)

        # Combine and normalize
        combined_embeddings = (text_embeddings + image_embeddings) / 2
        combined_embeddings = combined_embeddings / np.linalg.norm(
            combined_embeddings, axis=1, keepdims=True
        )

        # Rebuild index
        self.vector_store.rebuild_index(combined_embeddings)

        # Update embedding IDs in metadata
        for i, case in enumerate(cases):
            self.metadata_store.update_case(case.case_id, {"embedding_id": i})

        self.metadata_store.save()
        self.save()

        print("Index rebuild complete")
        return True
