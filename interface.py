import logging
import os

import gradio as gr

from generate_response import set_llm, generate_ir_response, set_ir_chat_engine
from vectorize import load_write_index_nodes

logger = logging.getLogger("agent_logger")


# idk who is passing two arguments to chat when I am not using the history anywhere and i don't care to find out so
# don't remove this argument please
def search_chat(message, history):
    for response_text in generate_ir_response(message):
        yield response_text


def run():
    api_key = os.getenv('mistral-key')
    set_llm(key=api_key, model="mistral-large-latest", temperature=0)
    index, nodes = load_write_index_nodes(path='storage_mx')
    set_ir_chat_engine(index)

    logger.info("Launching Gradio ChatInterface...")
    search_examples = ["How do you improve RAG faithfulness?"]
    search_description = (f'''
        <div style="text-align: center;">
             Welcome. This is <span style="font-weight: bold;">DocBot</span>. DocBot can answer your questions about RAG development with attribution.
        </div>
    ''')


    searchbot = gr.ChatInterface(fn=search_chat, type="messages", title="DocBot", description=search_description,
                                 examples=search_examples,
                                 show_progress="full", theme="soft")

    demo = gr.TabbedInterface([searchbot], ["DocBot"],
                              theme="soft")

    demo.launch(allowed_paths=["."])
