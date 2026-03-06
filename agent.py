"""Business logic for AI agent with knowledge-base integration.

This module initializes the retrieval agent lazily and returns
user-friendly messages when external services (AWS / OpenAI) are
misconfigured or unreachable.
"""
from dotenv import load_dotenv
load_dotenv()
import os
from typing import Optional

from llama_index.retrievers.bedrock import AmazonKnowledgeBasesRetriever
from llama_index.llms.openai import OpenAI
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.tools import QueryEngineTool
from llama_index.core.agent.workflow import ReActAgent
from llama_index.core.llms import ChatMessage, MessageRole


def get_agent() -> Optional[ReActAgent]:
    """Lazily construct and cache the agent. On failure, cache the
    error so callers can return a helpful message instead of crashing.
    """
    global agent
    if 'agent' in globals():
        return globals().get('agent')

    try:
        retriever = AmazonKnowledgeBasesRetriever(
            knowledge_base_id=os.getenv("BEDROCK_KNOWLEDGE_BASE_ID"),
            retrieval_config={"vectorSearchConfiguration": {"numberOfResults": 3}},
        )
        llm = OpenAI(model=os.getenv("OPENAI_MODEL"))

        _knowledge_base_tool = QueryEngineTool.from_defaults(
            query_engine=RetrieverQueryEngine(retriever=retriever),
            name="amazon_knowledge_base",
            description=(
                "A vector database of knowledge about companies and their financial data."
            ),
        )

        agent_obj = ReActAgent(
            tools=[_knowledge_base_tool],
            llm=llm,
            system_prompt=(
                "You are a helpful AI assistant with access to a vector database of knowledge about companies and their financial data. "
                "When users ask questions about companies or their financial data, "
                "use the available tool to retrieve accurate information. "
                "Always provide clear and concise answers based on the retrieved information."
                "You must use English language for your responses and provide the answer in a concise manner."
            ),
        )
        globals()['agent'] = agent_obj
        return agent_obj
    except Exception as e:
        # Cache the error for diagnostics and return None to callers
        globals()['_agent_init_error'] = str(e)
        globals()['agent'] = None
        return None


async def get_agent_response(message, chat_history):
    """Return a string response. If the agent cannot be initialized or
    an error occurs during runtime, return a helpful message instead
    of raising an exception to the Gradio UI.
    """
    agent = get_agent()
    if agent is None:
        err = globals().get('_agent_init_error', None)
        if err and 'NoRegionError' in err or 'You must specify a region' in err:
            return "Agent unavailable: AWS region not configured. Please set AWS_REGION in your .env."
        if err and 'Please verify the provided credentials' in err:
            return "Agent unavailable: AWS credentials invalid or missing. Check AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY in your .env."
        if err:
            return f"Agent unavailable: {err}"
        return "Agent unavailable due to initialization error. Check logs."

    messages = []
    for msg in chat_history:
        if msg["role"] == "user":
            messages.append(ChatMessage(role=MessageRole.USER, content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(ChatMessage(role=MessageRole.ASSISTANT, content=msg["content"]))

    user_message = ChatMessage(role=MessageRole.USER, content=message)

    try:
        response = await agent.run(user_message, chat_history=messages)
        return str(response)
    except Exception as e:
        # Provide a friendly error instead of crashing the UI
        return (
            "Sorry — I couldn't process that request due to an internal error. "
            "Check your AWS / OpenAI configuration and logs.\n" + str(e)
        )