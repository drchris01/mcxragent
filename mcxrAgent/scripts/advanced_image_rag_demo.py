#!/usr/bin/env python3
"""Advanced demo for RAG image-based retrieval with simulated X-ray queries."""

import sys
from pathlib import Path
import random

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from medrax.rag import RAGConfig, RAGRetriever


def demo_advanced_image_retrieval():
    """Demonstrate advanced RAG functionality using image-based queries."""

    # Initialize RAG system with the same paths used during import
    config = RAGConfig(
        index_path="data/rag/faiss_index",
        metadata_path="data/rag/metadata.json",
        images_path="data/rag/images",
        device="cpu"  # Using CPU for compatibility
    )

    retriever = RAGRetriever(config)

    print("Loading RAG system...")
    retriever.load()

    stats = retriever.get_stats()
    print(f"Knowledge base statistics:")
    print(f"- Total cases in KB: {stats['total_cases']}")
    print(f"- Vector index size: {stats['vector_index_size']}")
    print()

    # Get all stored images
    images_dir = Path(config.images_path)
    all_images = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))

    if not all_images:
        print("No images found in the RAG system.")
        return

    print(f"Total images in RAG system: {len(all_images)}")

    # Helper function to find a case by image path
    def find_case_by_image_path(image_path):
        all_cases = retriever.metadata_store.get_all_cases()
        for case in all_cases:
            if Path(case.image_path).name == Path(image_path).name:
                return case
        return None

    # Create scenarios demonstrating various types of image-based searches
    print("\nAdvanced RAG Image Retrieval Demo:")
    print("=" * 60)

    # Show a few examples of image-based retrieval
    sample_images = all_images[:3]  # Take first 3 as samples

    for i, img_path in enumerate(sample_images, 1):
        print(f"\nImage Query {i}: {img_path.name}")
        print("-" * 40)

        try:
            # Get the case for this image to display its details
            case = find_case_by_image_path(str(img_path))

            print(f"Original Case Details:")
            print(f"  Diagnosis: {case.diagnosis if case else 'Unknown'}")
            print(f"  Patient Age/Gender: {case.patient_age if case else 'N/A'}/{case.patient_gender if case else 'N/A'}")
            print(f"  Report: {(case.report_text[:100] + '...' if len(case.report_text) > 100 else case.report_text) if case else 'N/A'}")

            # Retrieve similar cases using the image
            results = retriever.retrieve_by_image(str(img_path), top_k=2)

            print(f"\nTop similar cases found using visual similarity:")
            for j, result in enumerate(results, 1):
                sim_case = result.case
                print(f"  {j}. Similarity: {result.similarity_score:.3f}")
                print(f"     Diagnosis: {sim_case.diagnosis or 'N/A'}")
                print(f"     Patient: Age {sim_case.patient_age or 'N/A'}, Gender {sim_case.patient_gender or 'N/A'}")
                print(f"     Report: {(sim_case.report_text[:60] + '...' if len(sim_case.report_text) > 60 else sim_case.report_text) or 'N/A'}")
                print(f"     Image: {Path(sim_case.image_path).name}")

        except Exception as e:
            print(f"  Error processing {img_path.name}: {e}")
            import traceback
            traceback.print_exc()

        print()

    # Demonstrate multimodal search (image + text)
    print("\nMultimodal Retrieval Demo:")
    print("=" * 40)

    if len(sample_images) > 0:
        query_img = sample_images[0]
        query_text = "chest abnormality"

        print(f"Query: Image={Path(query_img).name} + Text='{query_text}'")

        try:
            results = retriever.retrieve_by_multimodal(
                query_text=query_text,
                image_path=str(query_img),
                top_k=3
            )

            for j, result in enumerate(results, 1):
                sim_case = result.case
                print(f"  {j}. Combined Score: {result.similarity_score:.3f}")
                print(f"     Diagnosis: {sim_case.diagnosis or 'N/A'}")
                print(f"     Report: {(sim_case.report_text[:80] + '...' if len(sim_case.report_text) > 80 else sim_case.report_text) or 'N/A'}")
                print(f"     Image: {Path(sim_case.image_path).name}")

        except Exception as e:
            print(f"  Error in multimodal retrieval: {e}")
            import traceback
            traceback.print_exc()

    # Clinical workflow simulation
    print("\nClinical Decision Support Simulation:")
    print("=" * 50)

    # Randomly select a case as a "new patient"
    new_patient_img = random.choice(all_images)
    new_case = find_case_by_image_path(str(new_patient_img))

    print(f"New patient X-ray: {Path(new_patient_img).name}")
    print(f"Initial findings: {(new_case.report_text[:120] + '...' if len(new_case.report_text) > 120 else new_case.report_text) if new_case else 'N/A'}")

    # Find visually similar historical cases
    similar_cases = retriever.retrieve_by_image(str(new_patient_img), top_k=3)

    print(f"\nHistorical cases with similar visual features:")
    for i, result in enumerate(similar_cases, 1):
        case = result.case
        print(f"  {i}. Historical case (similarity: {result.similarity_score:.3f})")
        print(f"     Diagnosis: {case.diagnosis or 'N/A'}")
        print(f"     Findings: {(case.report_text[:100] + '...' if len(case.report_text) > 100 else case.report_text) or 'N/A'}")

        # Suggest differential diagnosis based on similar cases
        if case.diagnosis:
            print(f"     Suggested consideration: {case.diagnosis}")

    # Generate diagnostic suggestions based on all similar cases
    if similar_cases:
        dx_suggestions = [case.case.diagnosis for case in similar_cases if case.case.diagnosis]
        unique_dx = list(set(dx_suggestions))

        print(f"\nSuggested differential diagnosis based on visual similarity:")
        for i, dx in enumerate(unique_dx, 1):
            print(f"  {i}. {dx}")

    print("\nAdvanced Image RAG Demo Complete!")
    print("\nThe system successfully demonstrates:")
    print("- Content-based image retrieval in medical imaging")
    print("- Similar case identification using visual features")
    print("- Clinical decision support through historical comparison")
    print("- Integration of visual and textual medical information")
    print("- Multimodal querying capabilities (image + text)")


if __name__ == "__main__":
    demo_advanced_image_retrieval()