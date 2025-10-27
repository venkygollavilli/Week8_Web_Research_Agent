import os
import warnings
import sys
import logging
from typing import TypedDict, Annotated, List
from operator import add
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
load_dotenv()

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage
from langchain.agents import create_agent  # Updated import
from langgraph.graph import StateGraph, END
from langchain_core.runnables import RunnableConfig

from langgraph.cache.memory import InMemoryCache
from langgraph.types import CachePolicy

warnings.filterwarnings("ignore", category=DeprecationWarning)

tavily_tool = TavilySearchResults(max_results=5)
tools = [tavily_tool]
logging.info(f"Tavily Search Tool initialized with max results: {tavily_tool.max_results}")

model = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
logging.info(f"LLM initialized: {model.model_name}")

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add]
    final_report: str

AGENT_PROMPT = """
You are an expert Web Research Agent. Your goal is to conduct comprehensive research on the topic and produce a detailed, well-structured report.

Process Rules:
1.Iterative Search:Perform multiple, targeted searches. Refine your query based on initial observations.
2.Synthesis Quality:The final report must be professional-grade Markdown.
3.STOP and Synthesize:Only when you have gathered sufficient information, you MUST use the exact action: 'Final Answer:' followed immediately by the complete report content.
"""

agent_executor = create_agent(
    model=model,
    tools=tools,
    system_prompt=AGENT_PROMPT,
)
logging.info("Agent Executor created using create_agent from langchain.agents.")

def run_agent_node(state: AgentState, config: RunnableConfig):
    logging.info("Running agent node...")
    try:
        result = agent_executor.invoke(state, config=config)
        last_message = result['messages'][-1]
        
        if "Final Answer:" in last_message.content:
            logging.info("Final Answer found.")
            return {"final_report": last_message.content}
        
        logging.info("Continuing agent execution.")
        return {"messages": result['messages']}
        
    except Exception as e:
        logging.error(f"Agent execution error: {e}", exc_info=True)
        return {"final_report": f"Execution error: {e}"}

def should_continue(state: AgentState) -> str:
    if state.get("final_report"):
        logging.info("Final report set, ending workflow.")
        return "end"
    return "agent"

workflow = StateGraph(AgentState)
workflow.add_node("agent", run_agent_node, cache_policy=CachePolicy(ttl=3600))
workflow.set_entry_point("agent")

workflow.add_conditional_edges("agent", should_continue, {"agent": "agent", "end": END})

app = workflow.compile(cache=InMemoryCache())
logging.info("LangGraph workflow compiled with InMemoryCache.")

if __name__ == "__main__":
    if not all([os.getenv("GROQ_API_KEY"), os.getenv("TAVILY_API_KEY"), os.getenv("LANGCHAIN_API_KEY")]):
        logging.error("Missing required API keys.")
        sys.exit(1)
    
    print("WEB RESEARCH AGENT: Ready for Query")
    research_topic = input("Enter your research topic (e.g., 'Impact of AI on the job market'): \n> ")
    if not research_topic:
        logging.error("No topic entered, exiting.")
        sys.exit(0)
    
    print(f"STARTING RESEARCH on: {research_topic}")
    logging.info("Execution started. Monitor LangSmith for tracing.")
    initial_message = HumanMessage(content=research_topic)
    initial_state = {"messages": [initial_message]}
    
    try:
        final_result = app.invoke(initial_state)
        final_content = final_result.get('final_report', 'Report failed or empty.')
        
        if final_content.startswith("Final Answer:"):
            final_content = final_content.replace("Final Answer:", "").strip()
        
        print("Research complete.")
        print("Final Report Snippet:")
        print(final_content[:150] + "...")
        logging.info(f"LangSmith Trace: check the dashboard for project: {os.getenv('LANGCHAIN_PROJECT')}")
        
    except Exception as e:
        logging.critical(f"Agent execution failed: {e}")
        print(f"Agent execution failed: {e}")
        print("Verify your Groq and Tavily API keys.")
