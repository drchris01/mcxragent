import os
import warnings
from typing import *
from dotenv import load_dotenv
from transformers import logging
from pathlib import Path
import torch

from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI

from interface import create_demo
from medrax.agent import *
from medrax.tools import *
from medrax.utils import *
from medrax.rag import RAGRetriever, RAGConfig

warnings.filterwarnings("ignore")
logging.set_verbosity_error()
_ = load_dotenv()


def resolve_device(requested_device: Optional[str] = "cuda") -> str:
    """Resolve the requested device to a safe runtime device."""
    if requested_device and requested_device.startswith("cuda") and torch.cuda.is_available():
        return requested_device
    return "cpu"


def initialize_rag(
    index_path: str = "data/rag/faiss_index",
    metadata_path: str = "data/rag/metadata.json",
    device: str = "cuda",
    clip_model: str = "openai/clip-vit-base-patch32",
    cache_dir: Optional[str] = None
) -> RAGRetriever:
    """Initialize the RAG system.

    Args:
        index_path: Path to FAISS index directory
        metadata_path: Path to metadata JSON file
        device: Device for embedding model
        clip_model: CLIP model to use
        cache_dir: Optional cache directory for model weights

    Returns:
        Initialized RAGRetriever
    """
    config = RAGConfig(
        index_path=Path(index_path),
        metadata_path=Path(metadata_path),
        device=device,
        clip_model_name=clip_model,
        cache_dir=cache_dir
    )

    retriever = RAGRetriever(config)

    # Try to load existing index
    if not retriever.load():
        print("No existing RAG index found. Starting with empty knowledge base.")
    else:
        print(f"RAG index loaded with {retriever.vector_store.get_index_size()} cases.")

    return retriever


def initialize_agent(
    prompt_file,
    tools_to_use=None,
    model_dir="/model-weights",
    temp_dir="temp",
    device="cuda",
    model="chatgpt-4o-latest",
    temperature=0.7,
    top_p=0.95,
    openai_kwargs={},
    rag_retriever=None
):
    """Initialize the MedRAX agent with specified tools and configuration.

    Args:
        prompt_file (str): Path to file containing system prompts
        tools_to_use (List[str], optional): List of tool names to initialize. If None, all tools are initialized.
        model_dir (str, optional): Directory containing model weights. Defaults to "/model-weights".
        temp_dir (str, optional): Directory for temporary files. Defaults to "temp".
        device (str, optional): Device to run models on. Defaults to "cuda".
        model (str, optional): Model to use. Defaults to "chatgpt-4o-latest".
        temperature (float, optional): Temperature for the model. Defaults to 0.7.
        top_p (float, optional): Top P for the model. Defaults to 0.95.
        openai_kwargs (dict, optional): Additional keyword arguments for OpenAI API, such as API key and base URL.

    Returns:
        Tuple[Agent, Dict[str, BaseTool]]: Initialized agent and dictionary of tool instances
    """
    device = resolve_device(device)
    prompts = load_prompts_from_file(prompt_file)
    prompt = prompts["MEDICAL_ASSISTANT"]

    all_tools = {
        "CaMCheXClassifierTool":lambda: CaMCheXClassifierTool(model_path="/media/desk16/zhiwei/paper_code/ahgnn_project/CaMCheX/CaMCheX/save/camchex/last.ckpt",config_path = "/media/desk16/zhiwei/paper_code/ahgnn_project/CaMCheX/CaMCheX/config.yaml"),
        "ChestXRayClassifierTool": lambda: ChestXRayClassifierTool(device=device),
        "ChestXRaySegmentationTool": lambda: ChestXRaySegmentationTool(device=device),
        "LlavaMedTool": lambda: LlavaMedTool(cache_dir=model_dir, device=device, load_in_8bit=True),
        "XRayVQATool": lambda: XRayVQATool(cache_dir=model_dir, device=device),
        "ChestXRayReportGeneratorTool": lambda: ChestXRayReportGeneratorTool(
            cache_dir=model_dir, device=device
        ),
        "XRayPhraseGroundingTool": lambda: XRayPhraseGroundingTool(
            cache_dir=model_dir, temp_dir=temp_dir, load_in_8bit=True, device=device
        ),
        "ChestXRayGeneratorTool": lambda: ChestXRayGeneratorTool(
            model_path=f"{model_dir}/roentgen", temp_dir=temp_dir, device=device),
        "ImageVisualizerTool": lambda: ImageVisualizerTool(),
        "DicomProcessorTool": lambda: DicomProcessorTool(temp_dir=temp_dir),
        "RAGRetrievalTool": lambda: RAGRetrievalTool(retriever=rag_retriever) if rag_retriever else None }

    # Initialize only selected tools or all if none specified
    tools_dict = {}
    tools_to_use = tools_to_use or all_tools.keys()
    for tool_name in tools_to_use:
        if tool_name in all_tools:
            try:
                tool = all_tools[tool_name]()
                if tool is not None:
                    tools_dict[tool_name] = tool
            except Exception as exc:
                print(f"Skipping tool {tool_name}: {exc}")

    checkpointer = MemorySaver()
    model = ChatOpenAI(model=model, temperature=temperature, top_p=top_p, **openai_kwargs)
    agent = Agent(
        model,
        tools=list(tools_dict.values()),
        log_tools=True,
        log_dir="logs",
        system_prompt=prompt,
        checkpointer=checkpointer,
    )

    print("Agent initialized")
    return agent, tools_dict


if __name__ == "__main__":
    """
    This is the main entry point for the MedRAX application.
    It initializes the agent with the selected tools and creates the demo.
    """
    print("Starting server...")
    device = resolve_device("cuda")
    print(f"Using device: {device}")

    # Example: initialize with only specific tools
    # Here three tools are commented out, you can uncomment them to use them
    selected_tools = [
        "ImageVisualizerTool",
        "DicomProcessorTool",
        "CaMCheXClassifierTool",
        # "ChestXRayClassifierTool",
        "ChestXRaySegmentationTool",
        "ChestXRayReportGeneratorTool",
        "XRayVQATool",
        "RAGRetrievalTool",  # Enable RAG retrieval tool
        # "LlavaMedTool",
        "XRayPhraseGroundingTool",
        # "ChestXRayGeneratorTool",
    ]

    # Collect the ENV variables
    openai_kwargs = {}
    if api_key := os.getenv("OPENAI_API_KEY"):
        openai_kwargs["api_key"] = api_key

    if base_url := os.getenv("OPENAI_BASE_URL"):
        openai_kwargs["base_url"] = base_url

    # Initialize RAG system
    print("Initializing RAG system...")
    rag_retriever = initialize_rag(
        index_path="data/rag/faiss_index",
        metadata_path="data/rag/metadata.json",
        device=device,
        clip_model="openai/clip-vit-base-patch32",
        cache_dir="/media/desk16/zhiwei/.cache/huggingface"
    )
    agent, tools_dict = initialize_agent(
        "medrax/docs/system_prompts.txt",
        tools_to_use=selected_tools,
        model_dir="/media/desk16/zhiwei/.cache/huggingface/cxragent",  # Change this to the path of the model weights
        temp_dir="temp",  # Change this to the path of the temporary directory
        device=device,
        model="gpt-4o",  # Change this to the model you want to use, e.g. gpt-4o-mini
        temperature=0.7,
        top_p=0.95,
        openai_kwargs=openai_kwargs,
        rag_retriever=rag_retriever
    )
    demo = create_demo(agent, tools_dict, rag_retriever=rag_retriever)

    demo.launch(server_name="0.0.0.0", server_port=8585, share=False)
