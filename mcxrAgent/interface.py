import re
import base64
import gradio as gr
from pathlib import Path
import time
import shutil
from typing import AsyncGenerator, List, Optional, Tuple
from gradio import ChatMessage

from medrax.rag import RAGRetriever

CUSTOM_CSS = """
.gradio-container {
    background:
        radial-gradient(circle at top, #1f2937 0%, #0f172a 32%, #020617 100%) !important;
}

#medrax-shell {
    max-width: 1440px;
    margin: 0 auto;
    padding: 20px 12px 28px;
}

#medrax-shell .block,
#medrax-shell .gr-panel,
#medrax-shell .gr-box,
#medrax-shell .gr-form,
#medrax-shell .gr-group {
    border: 1px solid rgba(148, 163, 184, 0.16) !important;
    box-shadow: 0 18px 60px rgba(2, 6, 23, 0.22) !important;
}

.medrax-hero,
.medrax-card {
    background: rgba(15, 23, 42, 0.72);
    backdrop-filter: blur(16px);
    border-radius: 24px;
    color: #e5eefb;
}

.medrax-hero {
    padding: 26px 28px 18px;
}

.medrax-hero h1 {
    margin: 0 0 10px;
    font-size: 2rem;
    font-weight: 700;
}

.medrax-hero p {
    margin: 0;
    color: #cbd5e1;
    line-height: 1.6;
}

.medrax-card {
    padding: 18px;
}

.medrax-section-title {
    margin: 0 0 10px;
    font-size: 1rem;
    font-weight: 600;
    color: #f8fafc;
}

.medrax-muted {
    color: #94a3b8;
    font-size: 0.95rem;
    line-height: 1.6;
}

.medrax-chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 14px;
}

.medrax-chip {
    padding: 7px 12px;
    border-radius: 999px;
    background: rgba(59, 130, 246, 0.14);
    border: 1px solid rgba(96, 165, 250, 0.18);
    color: #dbeafe;
    font-size: 0.88rem;
}

.medrax-chatbot {
    border-radius: 22px !important;
    overflow: hidden !important;
}

.medrax-chatbot .message {
    border-radius: 20px !important;
    padding: 14px 16px !important;
}

.medrax-input textarea {
    font-size: 15px !important;
    line-height: 1.6 !important;
}

.medrax-image-panel {
    min-height: 420px;
}

.medrax-toolbar button,
.medrax-uploader button,
.medrax-send button {
    border-radius: 14px !important;
    font-weight: 600 !important;
}
"""


class ChatInterface:
    """
    A chat interface for interacting with a medical AI agent through Gradio.

    Handles file uploads, message processing, and chat history management.
    Supports both regular image files and DICOM medical imaging files.
    """

    def __init__(self, agent, tools_dict):
        """
        Initialize the chat interface.

        Args:
            agent: The medical AI agent to handle requests
            tools_dict (dict): Dictionary of available tools for image processing
        """
        self.agent = agent
        self.tools_dict = tools_dict
        self.upload_dir = Path("temp")
        self.upload_dir.mkdir(exist_ok=True)
        self.current_thread_id = None
        # Separate storage for original and display paths
        self.original_file_path = None  # For LLM (.dcm or other)
        self.display_file_path = None  # For UI (always viewable format)

    def handle_upload(self, file_path: str) -> str:
        """
        Handle new file upload and set appropriate paths.

        Args:
            file_path (str): Path to the uploaded file

        Returns:
            str: Display path for UI, or None if no file uploaded
        """
        if not file_path:
            return None

        source = Path(file_path)
        timestamp = int(time.time())

        # Save original file with proper suffix
        suffix = source.suffix.lower()
        saved_path = self.upload_dir / f"upload_{timestamp}{suffix}"
        shutil.copy2(file_path, saved_path)  # Use file_path directly instead of source
        self.original_file_path = str(saved_path)

        # Handle DICOM conversion for display only
        if suffix == ".dcm":
            output, _ = self.tools_dict["DicomProcessorTool"]._run(str(saved_path))
            self.display_file_path = output["image_path"]
        else:
            self.display_file_path = str(saved_path)

        return self.display_file_path

    def add_message(
        self, message: str, display_image: str, history: List[dict]
    ) -> Tuple[List[dict], gr.Textbox]:
        """
        Add a new message to the chat history.

        Args:
            message (str): Text message to add
            display_image (str): Path to image being displayed
            history (List[dict]): Current chat history

        Returns:
            Tuple[List[dict], gr.Textbox]: Updated history and textbox component
        """
        image_path = self.original_file_path or display_image
        if image_path is not None:
            history.append({"role": "user", "content": {"path": image_path}})
        if message is not None:
            history.append({"role": "user", "content": message})
        return history, gr.Textbox(value=message, interactive=False)

    async def process_message(
        self, message: str, display_image: Optional[str], chat_history: List[ChatMessage]
    ) -> AsyncGenerator[Tuple[List[ChatMessage], Optional[str], str], None]:
        """
        Process a message and generate responses.

        Args:
            message (str): User message to process
            display_image (Optional[str]): Path to currently displayed image
            chat_history (List[ChatMessage]): Current chat history

        Yields:
            Tuple[List[ChatMessage], Optional[str], str]: Updated chat history, display path, and empty string
        """
        chat_history = chat_history or []

        # Initialize thread if needed
        if not self.current_thread_id:
            self.current_thread_id = str(time.time())

        messages = []
        image_path = self.original_file_path or display_image

        if image_path is not None:
            # Send path for tools
            messages.append({"role": "user", "content": f"image_path: {image_path}"})

            # Load and encode image for multimodal
            with open(image_path, "rb") as img_file:
                img_base64 = base64.b64encode(img_file.read()).decode("utf-8")

            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"},
                        }
                    ],
                }
            )

        if message is not None:
            messages.append({"role": "user", "content": [{"type": "text", "text": message}]})

        try:
            for event in self.agent.workflow.stream(
                {"messages": messages}, {"configurable": {"thread_id": self.current_thread_id}}
            ):
                if isinstance(event, dict):
                    if "process" in event:
                        content = event["process"]["messages"][-1].content
                        if content:
                            content = re.sub(r"temp/[^\s]*", "", content)
                            chat_history.append(ChatMessage(role="assistant", content=content))
                            yield chat_history, self.display_file_path, ""

                    elif "execute" in event:
                        for message in event["execute"]["messages"]:
                            tool_name = message.name
                            tool_result = eval(message.content)[0]

                            if tool_result:
                                metadata = {"title": f"🖼️ Image from tool: {tool_name}"}
                                formatted_result = " ".join(
                                    line.strip() for line in str(tool_result).splitlines()
                                ).strip()
                                metadata["description"] = formatted_result
                                chat_history.append(
                                    ChatMessage(
                                        role="assistant",
                                        content=formatted_result,
                                        metadata=metadata,
                                    )
                                )

                            # For image_visualizer, use display path
                            if tool_name == "image_visualizer":
                                self.display_file_path = tool_result["image_path"]
                                chat_history.append(
                                    ChatMessage(
                                        role="assistant",
                                        # content=gr.Image(value=self.display_file_path),
                                        content={"path": self.display_file_path},
                                    )
                                )

                            yield chat_history, self.display_file_path, ""

        except Exception as e:
            chat_history.append(
                ChatMessage(
                    role="assistant", content=f"❌ Error: {str(e)}", metadata={"title": "Error"}
                )
            )
            yield chat_history, self.display_file_path


def create_demo(agent, tools_dict, rag_retriever: Optional[RAGRetriever] = None):
    """
    Create a Gradio demo interface for the medical AI agent.

    Args:
        agent: The medical AI agent to handle requests
        tools_dict (dict): Dictionary of available tools for image processing
        rag_retriever: Optional RAG retriever for knowledge base management

    Returns:
        gr.Blocks: Gradio Blocks interface
    """
    interface = ChatInterface(agent, tools_dict)

    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate",
        radius_size="lg",
    )

    with gr.Blocks(theme=theme, css=CUSTOM_CSS) as demo:
        with gr.Tabs():
            # Medical Analysis Tab
            with gr.TabItem("Medical Analysis"):
                with gr.Column(elem_id="medrax-shell"):
                    gr.HTML(
                        """
                        <div class="medrax-hero">
                            <h1>🏥 MedRAX</h1>
                            <p>A ChatGPT-style chest X-ray workspace: upload X-ray images or DICOM files and perform multi-turn medical analysis with report generation, classification, segmentation, VQA, and RAG retrieval.</p>
                            <div class="medrax-chip-row">
                                <span class="medrax-chip">Multi-turn Chat</span>
                                <span class="medrax-chip">RAG Retrieval</span>
                                <span class="medrax-chip">Tool-Augmented</span>
                                <span class="medrax-chip">DICOM Ready</span>
                            </div>
                        </div>
                        """
                    )

                    with gr.Row(equal_height=True):
                        with gr.Column(scale=4, min_width=320):
                            with gr.Group(elem_classes="medrax-card"):
                                gr.HTML('<div class="medrax-section-title">Workspace</div>')
                                gr.Markdown(
                                    """
                                    <div class="medrax-muted">
                                    - Upload a chest X-ray or DICOM file before asking questions<br>
                                    - Supports classification, segmentation, report generation, VQA, and knowledge base retrieval<br>
                                    - Be specific when possible, for example: "Please summarize the imaging findings and likely diagnosis"
                                    </div>
                                    """
                                )
                            with gr.Group(elem_classes="medrax-card medrax-uploader"):
                                gr.HTML('<div class="medrax-section-title">Image Input</div>')
                                image_display = gr.Image(
                                    label="Current Image",
                                    type="filepath",
                                    height=420,
                                    container=True,
                                    elem_classes="medrax-image-panel",
                                )
                                with gr.Row():
                                    upload_button = gr.UploadButton("📎 Upload X-Ray", file_types=["image"])
                                    dicom_upload = gr.UploadButton("🧾 Upload DICOM", file_types=["file"])
                            with gr.Group(elem_classes="medrax-card medrax-toolbar"):
                                gr.HTML('<div class="medrax-section-title">Session Controls</div>')
                                with gr.Row():
                                    clear_btn = gr.Button("Clear Chat", variant="secondary")
                                    new_thread_btn = gr.Button("New Session", variant="primary")

                        with gr.Column(scale=7, min_width=640):
                            with gr.Group(elem_classes="medrax-card"):
                                gr.HTML('<div class="medrax-section-title">Assistant Chat</div>')
                                chatbot = gr.Chatbot(
                                    [],
                                    height=720,
                                    container=True,
                                    show_label=False,
                                    elem_classes="medrax-chatbot",
                                    avatar_images=(None, "assets/medrax_logo.jpg"),
                                    layout="bubble",
                                )
                                with gr.Row():
                                    txt = gr.Textbox(
                                        show_label=False,
                                        placeholder="Enter your question, for example: Please determine whether the image suggests pneumonia, pleural effusion, or pneumothorax.",
                                        container=False,
                                        scale=8,
                                        elem_classes="medrax-input",
                                    )
                                    send_btn = gr.Button("Send", variant="primary", scale=1, elem_classes="medrax-send")

            # Knowledge Base Tab (if retriever provided)
            if rag_retriever:
                with gr.TabItem("Knowledge Base"):
                    from interface_rag import create_rag_tab
                    create_rag_tab(rag_retriever)

        # Event handlers for Medical Analysis tab
        def clear_chat():
            interface.original_file_path = None
            interface.display_file_path = None
            return [], None

        def new_thread():
            interface.current_thread_id = str(time.time())
            return [], interface.display_file_path

        def handle_file_upload(file):
            return interface.handle_upload(file.name)

        chat_msg = txt.submit(
            interface.add_message, inputs=[txt, image_display, chatbot], outputs=[chatbot, txt]
        )
        bot_msg = chat_msg.then(
            interface.process_message,
            inputs=[txt, image_display, chatbot],
            outputs=[chatbot, image_display, txt],
        )
        bot_msg.then(lambda: gr.Textbox(interactive=True), None, [txt])

        click_msg = send_btn.click(
            interface.add_message, inputs=[txt, image_display, chatbot], outputs=[chatbot, txt]
        )
        click_bot_msg = click_msg.then(
            interface.process_message,
            inputs=[txt, image_display, chatbot],
            outputs=[chatbot, image_display, txt],
        )
        click_bot_msg.then(lambda: gr.Textbox(interactive=True), None, [txt])

        upload_button.upload(handle_file_upload, inputs=upload_button, outputs=image_display)

        dicom_upload.upload(handle_file_upload, inputs=dicom_upload, outputs=image_display)

        clear_btn.click(clear_chat, outputs=[chatbot, image_display])
        new_thread_btn.click(new_thread, outputs=[chatbot, image_display])

    return demo
