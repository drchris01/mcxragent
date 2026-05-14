"""RAG retrieval tool for LangChain agent integration."""

from typing import Optional, Type, Dict, List, Tuple, Any

from pydantic import BaseModel, Field

from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool

from mcxragent.rag import RAGRetriever, RAGConfig


class RAGRetrievalInput(BaseModel):
    """Input for RAG retrieval tool."""

    query_text: Optional[str] = Field(
        None,
        description="Text query describing symptoms, findings, or clinical presentation to search for"
    )
    image_path: Optional[str] = Field(
        None,
        description="Path to X-ray image for visual similarity search"
    )
    top_k: int = Field(
        1,
        description="Number of similar cases to retrieve (default: 5)"
    )


class RAGRetrievalTool(BaseTool):
    """Tool for retrieving similar historical medical cases.

    This tool searches a knowledge base of past X-ray cases with diagnosis
    reports to find similar cases. It can search by text (symptoms, findings),
    by image (visual similarity), or both combined.

    Use this tool when:
    - You need to reference similar historical cases
    - You want historical context for a diagnosis
    - The current case resembles past documented cases
    - You need supporting evidence from similar presentations

    Attributes:
        retriever: The RAG retriever instance
    """

    name: str = "rag_case_retrieval"
    description: str = (
        "Retrieves similar historical medical cases from the knowledge base. "
        "Can search by text description of symptoms/findings, by X-ray image "
        "similarity, or by both combined. Returns relevant past cases with their "
        "diagnosis reports to help inform current diagnosis. "
        "Use this tool when you need to reference similar cases or want historical "
        "context for a diagnosis."
    )
    args_schema: Type[BaseModel] = RAGRetrievalInput
    retriever: Optional[RAGRetriever] = None

    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        retriever: Optional[RAGRetriever] = None
    ):
        """Initialize RAG retrieval tool.

        Args:
            config: RAG configuration (used if retriever not provided)
            retriever: Pre-initialized RAG retriever
        """
        super().__init__()
        if retriever:
            self.retriever = retriever
        else:
            config = config or RAGConfig()
            self.retriever = RAGRetriever(config)
            # Try to load existing index
            self.retriever.load()

    def _run(
        self,
        query_text: Optional[str] = None,
        image_path: Optional[str] = None,
        top_k: int = 1,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Retrieve similar medical cases.

        Args:
            query_text: Text query describing symptoms or findings
            image_path: Path to query X-ray image
            top_k: Number of results to return
            run_manager: Callback manager

        Returns:
            Tuple of (results dict, metadata dict)
        """
        try:
            # Check if retriever is initialized
            if self.retriever is None:
                return (
                    {"error": "RAG retriever not initialized"},
                    {"retrieval_status": "failed", "error": "Retriever not initialized"}
                )

            # Check if knowledge base has cases
            stats = self.retriever.get_stats()
            if stats.get("total_cases", 0) == 0:
                return (
                    {
                        "message": "Knowledge base is empty. Please add cases first.",
                        "similar_cases": [],
                        "total_found": 0
                    },
                    {"retrieval_status": "empty_knowledge_base"}
                )

            # Determine query type and retrieve
            results = []
            query_type = "none"


            if image_path:
                query_type = "image"
                retrieval_results = self.retriever.retrieve_by_image(
                    image_path, top_k=top_k
                )
            # if query_text and image_path:
            #     query_type = "multimodal"
            #     retrieval_results = self.retriever.retrieve_by_multimodal(
            #         query_text, image_path, top_k=top_k
            #     )
            # elif query_text:
            #     query_type = "text"
            #     retrieval_results = self.retriever.retrieve_by_text(
            #         query_text, top_k=top_k
            #     )
            # elif image_path:
            #     query_type = "image"
            #     retrieval_results = self.retriever.retrieve_by_image(
            #         image_path, top_k=top_k
            #     )
            else:
                return (
                    {"error": "Must provide either query_text or image_path (or both)"},
                    {"retrieval_status": "failed", "error": "No query provided"}
                )
            print(retrieval_results)
            # Format results
            for r in retrieval_results:
                case_data = {
                    "case_id": r.case.case_id,
                    "similarity_score": round(r.similarity_score, 4),
                    "rank": r.rank,
                    "diagnosis": r.case.diagnosis,
                    "findings": r.case.findings,
                    "patient_age": r.case.patient_age,
                    "patient_gender": r.case.patient_gender,
                    "tags": r.case.tags,
                }

                # Include report excerpt (first 5000 chars)
                report_text = r.case.report_text
                if len(report_text) > 5000:
                    report_text = report_text[:5000] + "..."
                case_data["report_excerpt"] = report_text

                results.append(case_data)

            output = {
                "similar_cases": results,
                "total_found": len(results),
                "query_type": query_type,
                "message": f"Found {len(results)} similar case(s)" if results else "No similar cases found"
            }

            metadata = {
                "retrieval_status": "completed",
                "top_k": top_k,
                "query_type": query_type,
                "has_text_query": query_text is not None,
                "has_image_query": image_path is not None,
                "total_cases_in_kb": stats.get("total_cases", 0)
            }

            return output, metadata

        except FileNotFoundError as e:
            return (
                {"error": f"File not found: {str(e)}"},
                {"retrieval_status": "failed", "error": str(e)}
            )
        except Exception as e:
            return (
                {"error": f"Retrieval failed: {str(e)}"},
                {"retrieval_status": "failed", "error": str(e)}
            )

    async def _arun(
        self,
        query_text: Optional[str] = None,
        image_path: Optional[str] = None,
        top_k: int = 5,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Async version of _run.

        Currently calls the synchronous version. For true async behavior,
        consider running in a thread pool.

        Args:
            query_text: Text query
            image_path: Path to query image
            top_k: Number of results
            run_manager: Async callback manager

        Returns:
            Tuple of (results dict, metadata dict)
        """
        return self._run(query_text, image_path, top_k)
