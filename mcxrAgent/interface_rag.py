"""Gradio interface for RAG knowledge base management."""

from typing import List, Tuple, Optional, Dict, Any
from pathlib import Path
import gradio as gr

from mcxragent.rag import RAGRetriever, RAGConfig


class RAGInterface:
    """Gradio interface for RAG knowledge base management.

    Provides UI for:
    - Adding new medical cases to the knowledge base
    - Searching for similar cases by text or image
    - Viewing knowledge base statistics
    - Importing/exporting cases
    """

    def __init__(self, retriever: RAGRetriever):
        """Initialize RAG interface.

        Args:
            retriever: RAGRetriever instance
        """
        self.retriever = retriever

    def add_case_to_kb(
        self,
        report_text: str,
        image_path: Optional[str],
        diagnosis: Optional[str],
        patient_age: Optional[int],
        patient_gender: Optional[str],
        tags: str  # Comma-separated
    ) -> Tuple[str, Dict[str, Any]]:
        """Add a new case to the knowledge base.

        Args:
            report_text: Medical report text
            image_path: Path to X-ray image
            diagnosis: Primary diagnosis
            patient_age: Patient age
            patient_gender: Patient gender
            tags: Comma-separated tags

        Returns:
            Tuple of (status message, stats dict)
        """
        if not report_text or not report_text.strip():
            return "Error: Report text is required", self._get_stats()

        if not image_path:
            return "Error: X-ray image is required", self._get_stats()

        try:
            # Parse tags
            tag_list = []
            if tags and tags.strip():
                tag_list = [t.strip() for t in tags.split(",") if t.strip()]

            # Parse patient info
            age = int(patient_age) if patient_age else None
            gender = patient_gender if patient_gender else None

            # Add case
            case_id = self.retriever.index_case(
                report_text=report_text.strip(),
                image_path=image_path,
                diagnosis=diagnosis.strip() if diagnosis else None,
                patient_age=age,
                patient_gender=gender,
                tags=tag_list
            )

            # Save
            self.retriever.save()

            return f"Success: Case {case_id} added to knowledge base", self._get_stats()

        except Exception as e:
            return f"Error: {str(e)}", self._get_stats()

    def search_cases(
        self,
        query_text: Optional[str],
        image_path: Optional[str],
        top_k: int
    ) -> Tuple[List[List], str]:
        """Search for similar cases.

        Args:
            query_text: Text query
            image_path: Image query path
            top_k: Number of results

        Returns:
            Tuple of (results for DataGrid, summary string)
        """
        try:
            results = []

            if query_text and query_text.strip() and image_path:
                retrieval_results = self.retriever.retrieve_by_multimodal(
                    query_text, image_path, top_k=top_k
                )
                query_type = "multimodal"
            elif query_text and query_text.strip():
                retrieval_results = self.retriever.retrieve_by_text(
                    query_text, top_k=top_k
                )
                query_type = "text"
            elif image_path:
                retrieval_results = self.retriever.retrieve_by_image(
                    image_path, top_k=top_k
                )
                query_type = "image"
            else:
                return [], "Please provide a text query or upload an image to search"

            for r in retrieval_results:
                report_preview = r.case.report_text[:200]
                if len(r.case.report_text) > 200:
                    report_preview += "..."

                results.append([
                    r.rank,
                    f"{r.similarity_score:.4f}",
                    r.case.diagnosis or "N/A",
                    report_preview,
                    ", ".join(r.case.tags) if r.case.tags else ""
                ])

            summary = f"Found {len(results)} similar case(s) using {query_type} search"
            return results, summary

        except Exception as e:
            return [], f"Search error: {str(e)}"

    def _get_stats(self) -> Dict[str, Any]:
        """Get knowledge base statistics.

        Returns:
            Statistics dictionary
        """
        try:
            return self.retriever.get_stats()
        except Exception:
            return {"error": "Could not retrieve stats"}

    def get_kb_stats(self) -> Dict[str, Any]:
        """Get knowledge base statistics for UI.

        Returns:
            Statistics dictionary
        """
        return self._get_stats()

    def export_kb(self, export_path: str) -> str:
        """Export knowledge base to file.

        Args:
            export_path: Path to save export

        Returns:
            Status message
        """
        try:
            export_path = Path(export_path)
            count = self.retriever.metadata_store.export_to_file(
                export_path,
                include_images=True
            )
            return f"Exported {count} cases to {export_path}"
        except Exception as e:
            return f"Export error: {str(e)}"

    def import_cases(
        self,
        import_file: Optional[str],
        images_dir: Optional[str]
    ) -> Tuple[str, int]:
        """Import cases from file.

        Args:
            import_file: Path to import file
            images_dir: Optional directory for images

        Returns:
            Tuple of (status message, count)
        """
        if not import_file:
            return "Please select a file to import", 0

        try:
            import_path = Path(import_file)
            images_path = Path(images_dir) if images_dir else self.retriever.config.images_path

            count = self.retriever.metadata_store.import_from_file(
                import_path,
                images_path,
                skip_existing=True
            )

            if count > 0:
                # Rebuild index with imported cases
                self.retriever.rebuild_index()
                return f"Successfully imported {count} cases", count
            else:
                return "No new cases imported (all may already exist)", 0

        except Exception as e:
            return f"Import error: {str(e)}", 0

    def rebuild_index(self) -> str:
        """Rebuild the FAISS index.

        Returns:
            Status message
        """
        try:
            success = self.retriever.rebuild_index()
            if success:
                return "Index rebuilt successfully"
            else:
                return "No cases to index"
        except Exception as e:
            return f"Rebuild error: {str(e)}"


def create_rag_tab(retriever: RAGRetriever) -> None:
    """Create the RAG knowledge base management tab.

    This function creates Gradio components within the current Blocks context.

    Args:
        retriever: RAGRetriever instance
    """
    interface = RAGInterface(retriever)

    gr.Markdown("## Medical Case Knowledge Base")
    gr.Markdown(
        "Manage historical medical cases for retrieval-augmented diagnosis. "
        "Add cases with reports and X-ray images, then search for similar cases."
    )

    with gr.Row():
        # Left column: Add cases
        with gr.Column(scale=1):
            gr.Markdown("### Add New Case")

            add_report = gr.Textbox(
                label="Medical Report *",
                placeholder="Enter the full medical report or findings...",
                lines=8,
                # info="Required: Full text of the medical report"
            )
            add_image = gr.Image(
                label="X-Ray Image *",
                type="filepath",
                # info="Required: Upload the chest X-ray image"
            )

            with gr.Row():
                add_diagnosis = gr.Textbox(
                    label="Diagnosis",
                    placeholder="Primary diagnosis (optional)",
                    scale=2
                )

            with gr.Row():
                add_age = gr.Number(
                    label="Patient Age",
                    value=None,
                    minimum=0,
                    maximum=150,
                    scale=1
                )
                add_gender = gr.Dropdown(
                    label="Gender",
                    choices=["", "M", "F"],
                    value="",
                    scale=1
                )

            add_tags = gr.Textbox(
                label="Tags (comma-separated)",
                placeholder="pneumonia, effusion, emergency, routine...",
                # info="Optional: Add tags for easier categorization"
            )

            add_btn = gr.Button("Add to Knowledge Base", variant="primary")
            add_status = gr.Textbox(label="Status", interactive=False, lines=2)

        # Right column: Search and browse
        with gr.Column(scale=1):
            gr.Markdown("### Search Cases")

            with gr.Row():
                search_text = gr.Textbox(
                    label="Text Query",
                    placeholder="Search by symptoms, findings...",
                    scale=2
                )

            search_image = gr.Image(
                label="Search by Image",
                type="filepath",
                # info="Upload an X-ray to find visually similar cases"
            )

            with gr.Row():
                search_topk = gr.Slider(
                    label="Number of Results",
                    minimum=1,
                    maximum=20,
                    value=5,
                    step=1,
                    scale=1
                )

            search_btn = gr.Button("Search", variant="secondary")

            search_summary = gr.Textbox(label="Search Summary", interactive=False)

            search_results = gr.Dataframe(
                headers=["Rank", "Similarity", "Diagnosis", "Report Preview", "Tags"],
                label="Search Results",
                interactive=False,
                wrap=True
            )

    # Statistics and management
    gr.Markdown("---")
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Knowledge Base Statistics")
            stats_display = gr.JSON(label="Statistics")
            refresh_stats_btn = gr.Button("Refresh Stats")

        with gr.Column():
            gr.Markdown("### Import/Export")
            export_path = gr.Textbox(
                label="Export Path",
                value="data/rag/exports/knowledge_base.json"
            )
            with gr.Row():
                export_btn = gr.Button("Export Knowledge Base")
                rebuild_btn = gr.Button("Rebuild Index")

            export_status = gr.Textbox(label="Status", interactive=False)

            import_file = gr.File(
                label="Import File (JSON)",
                file_types=[".json"]
            )
            import_images_dir = gr.Textbox(
                label="Images Directory (optional)",
                placeholder="Leave empty if images are embedded in JSON"
            )
            import_btn = gr.Button("Import Cases")
            import_status = gr.Textbox(label="Import Status", interactive=False)

    # Event handlers
    def add_and_refresh(report, image, diagnosis, age, gender, tags):
        status, stats = interface.add_case_to_kb(report, image, diagnosis, age, gender, tags)
        return status, stats

    add_btn.click(
        add_and_refresh,
        inputs=[add_report, add_image, add_diagnosis, add_age, add_gender, add_tags],
        outputs=[add_status, stats_display]
    )

    search_btn.click(
        interface.search_cases,
        inputs=[search_text, search_image, search_topk],
        outputs=[search_results, search_summary]
    )

    refresh_stats_btn.click(
        interface.get_kb_stats,
        outputs=stats_display
    )

    export_btn.click(
        interface.export_kb,
        inputs=export_path,
        outputs=export_status
    )

    rebuild_btn.click(
        interface.rebuild_index,
        outputs=export_status
    )

    def handle_import(file, img_dir):
        if file is None:
            return "Please select a file"
        return interface.import_cases(file, img_dir)[0]

    import_btn.click(
        handle_import,
        inputs=[import_file, import_images_dir],
        outputs=import_status
    )

    # Load initial stats
    interface.retriever.load()
    stats_display.value = interface.get_kb_stats()
