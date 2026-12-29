import logging

from llama_index.core import Settings, PromptTemplate
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.base.llms.base import BaseLLM
from llama_index.core.base.llms.generic_utils import messages_to_history_str
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.chat_engine import CondensePlusContextChatEngine
from llama_index.core.chat_engine.types import BaseChatEngine
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.response_synthesizers import CompactAndRefine
from llama_index.embeddings.mistralai import MistralAIEmbedding
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.mistralai import MistralAI
from llama_index.llms.openai import OpenAI

from vectorize import save_user_response_to_index

llm: BaseLLM
embed_model: BaseEmbedding
ir_chat_engine: BaseChatEngine

logger = logging.getLogger("agent_logger")


def set_llm(model, key, temperature):
    global llm
    global embed_model

    logger.info(f'Setting up LLM with {model} and associated embedding model...')

    if "gpt" in model:
        llm = OpenAI(api_key=key, temperature=temperature, model=model)
        embed_model = OpenAIEmbedding(api_key=key)
    elif "mistral" in model:
        llm = MistralAI(api_key=key, model=model, temperature=temperature, safe_mode=True, max_tokens=850)
        embed_model = MistralAIEmbedding(model_name="mistral-embed", api_key=key)
    else:
        # Default model
        llm = OpenAI(api_key=key, model="gpt-3.5-turbo", temperature=0)
        embed_model = OpenAIEmbedding(api_key=key)

    Settings.llm = llm
    Settings.embed_model = embed_model


def get_llm():
    return llm


def set_ir_chat_engine(index):
    global ir_chat_engine
    memory = ChatMemoryBuffer.from_defaults(token_limit=3900)
    logger.info("Creating chat engine with index and memory...")
    response_synthesizer = CompactAndRefine()
    ir_chat_engine = CondensePlusContextChatEngine.from_defaults(
        response_synthesizer=response_synthesizer,
        retriever=index.as_retriever(),
        memory=memory,
        llm=llm,
        system_prompt=(
            """
                You are a search assistant specializing in LLM and RAG research and development.  
                \nKey Responsibilities:\n 
                    1. Only respond to LLM and RAG related queries. If users bring up unrelated subjects, guide them back to 
                        LLM and RAG discussions.                           
            \nRelevant context:\n
                {context_str}  
            \nInstructions:\n
                1. Analyze the user query and chat history.
                3. Use the provided context and new user response to formulate a helpful response.
            """
        ),
        verbose=True,
    )

def collect_history(message, history):
    logger.info(f'Input user message: {message}')

    def message_generator():
        messages = []
        logger.info("Fetching message history...")
        for past_message in history:
            if past_message["role"] == 'user':
                messages.append(ChatMessage(role=MessageRole.USER, content=past_message["content"]))
            else:
                messages.append(ChatMessage(role=MessageRole.ASSISTANT, content=past_message["content"]))
        logger.info(f'{len(messages)} messages in message history...')
        return messages

    messages = message_generator()
    messages.append(ChatMessage(role=MessageRole.USER, content=message))

    return messages


def generate_ir_response(message):
    logger.info("Generating IR chat response with history and rag...")
    string_output = ""
    if ir_chat_engine:
        logger.info(f'no. of messages in history: {len(ir_chat_engine.chat_history)}')

        assert isinstance(message, str), f"User message must be string not {type(message)}"

        ir_chat_engine.chat_history.append(ChatMessage(role=MessageRole.USER, content=message))
        response = ir_chat_engine.stream_chat(message)

        file_sources = []
        for node in response.source_nodes:
            logger.info(f"Fetched node {node.metadata} in search: {message}.")
            file_sources.append({'page': node.metadata['page_label'], 'name': node.metadata['file_name']})

        response_text = []
        for text in response.response_gen:
            if isinstance(text, str):
                response_text.append(text)
            elif hasattr(text, "text"):  # e.g. TextChunk
                response_text.append(text.text)
            else:
                # Fallback: just stringify
                response_text.append(str(text))
            string_output = ''.join(response_text)
            yield string_output

        logger.info(f'Assistant response: {string_output}')

        if len(file_sources) != 0:
            string_output = string_output + f'\n --- \n**Files Used**:\n'
            for source in file_sources:
                string_output = string_output + f' - File: <a href="/{source["name"]}">{source["name"]}</a>, Page: {source["page"]}\n'
            yield string_output

        assert isinstance(string_output, str), f"Assistant message must be string not {type(string_output)}"
        print(type(string_output), string_output)
        ir_chat_engine.chat_history.append(ChatMessage(role=MessageRole.ASSISTANT, content=string_output))
    else:
        yield 'Chat engine not initialized. Please set up chat engine before generating response.'



def condense_question(message, history):
    DEFAULT_TEMPLATE = """\
        Given a conversation (between Human and Assistant) and a follow up message from Human, \
        rewrite the message to be a standalone question that captures all relevant context \
        from the conversation.

        <Chat History>
        {chat_history}

        <Follow Up Message>
        {question}

        <Standalone question>
        """
    condense_question_prompt = PromptTemplate(DEFAULT_TEMPLATE)

    messages = collect_history(message, history)
    chat_history_str = messages_to_history_str(messages)

    question = llm.predict(condense_question_prompt, question=message, chat_history=chat_history_str)

    return question
