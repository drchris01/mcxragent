"""CLIP-based multimodal embedding generator for RAG system."""

from typing import List, Optional, Union
import torch
import numpy as np
from PIL import Image
from pathlib import Path

from transformers import CLIPProcessor, CLIPModel


class CLIPEmbeddingGenerator:
    """Generates multimodal embeddings using CLIP model.

    Handles both text (medical reports) and images (X-rays) embedding generation.
    Uses the CLIP (Contrastive Language-Image Pre-training) model to create
    unified embeddings in the same vector space for both modalities.

    Attributes:
        model: The CLIP model for embedding generation
        processor: The CLIP processor for preprocessing inputs
        device: Device to run model on ("cuda" or "cpu")
        embedding_dim: Dimension of output embeddings
    """

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: str = "cuda",
        cache_dir: Optional[str] = None
    ):
        """Initialize CLIP model for embedding generation.

        Args:
            model_name: HuggingFace model identifier for CLIP model
            device: Device to run model on ("cuda" or "cpu")
            cache_dir: Optional cache directory for model weights
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.cache_dir = cache_dir

        print(f"Loading CLIP model: {model_name}")
        print(f"Using device: {self.device}")

        self.model = CLIPModel.from_pretrained(
            model_name,
            cache_dir=cache_dir
        )
        self.processor = CLIPProcessor.from_pretrained(
            model_name,
            cache_dir=cache_dir
        )

        self.model = self.model.to(self.device)
        self.model.eval()

        # Get embedding dimension from model config
        self.embedding_dim = self.model.config.projection_dim

        print(f"CLIP model loaded. Embedding dimension: {self.embedding_dim}")

    def encode_text(self, text: str) -> np.ndarray:
        """Generate embedding for text (medical report).

        Args:
            text: Medical report or clinical text to encode

        Returns:
            Normalized embedding vector of shape (embedding_dim,)
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        with torch.inference_mode():
            inputs = self.processor(
                text=[text],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77  # CLIP's max sequence length
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            text_features = self.model.get_text_features(**inputs)

            # Normalize to unit length for cosine similarity
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            return text_features.cpu().numpy()[0]

    def encode_image(self, image_path: str) -> np.ndarray:
        """Generate embedding for X-ray image.

        Args:
            image_path: Path to X-ray image file

        Returns:
            Normalized embedding vector of shape (embedding_dim,)
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            raise ValueError(f"Failed to load image {image_path}: {e}")

        with torch.inference_mode():
            inputs = self.processor(
                images=image,
                return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            image_features = self.model.get_image_features(**inputs)

            # Normalize to unit length for cosine similarity
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            return image_features.cpu().numpy()[0]

    def encode_batch_images(self, image_paths: List[str], batch_size: int = 8) -> np.ndarray:
        """Generate embeddings for multiple images efficiently.

        Args:
            image_paths: List of image file paths
            batch_size: Number of images to process at once

        Returns:
            Array of embeddings of shape (n_images, embedding_dim)
        """
        if not image_paths:
            return np.array([]).reshape(0, self.embedding_dim)

        all_embeddings = []

        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i + batch_size]
            batch_images = []

            for path in batch_paths:
                try:
                    img = Image.open(path).convert("RGB")
                    batch_images.append(img)
                except Exception as e:
                    print(f"Warning: Failed to load image {path}: {e}")
                    # Use a zero vector as placeholder for failed images
                    batch_images.append(Image.new("RGB", (224, 224)))

            with torch.inference_mode():
                inputs = self.processor(
                    images=batch_images,
                    return_tensors="pt",
                    padding=True
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                image_features = self.model.get_image_features(**inputs)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

                all_embeddings.append(image_features.cpu().numpy())

        return np.vstack(all_embeddings)

    def encode_batch_texts(self, texts: List[str], batch_size: int = 8) -> np.ndarray:
        """Generate embeddings for multiple texts efficiently.

        Args:
            texts: List of medical reports or text descriptions
            batch_size: Number of texts to process at once

        Returns:
            Array of embeddings of shape (n_texts, embedding_dim)
        """
        if not texts:
            return np.array([]).reshape(0, self.embedding_dim)

        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]

            with torch.inference_mode():
                inputs = self.processor(
                    text=batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=77
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                text_features = self.model.get_text_features(**inputs)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)

                all_embeddings.append(text_features.cpu().numpy())

        return np.vstack(all_embeddings)

    def compute_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """Compute cosine similarity between two embeddings.

        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector

        Returns:
            Cosine similarity score (between -1 and 1, typically 0 to 1 for normalized embeddings)
        """
        # Assuming embeddings are already normalized
        similarity = np.dot(embedding1, embedding2)
        return float(similarity)
