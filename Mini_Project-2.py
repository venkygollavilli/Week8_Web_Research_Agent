#Code with prompt template implemented,logging and caching in the LangGraph-based Web Research Agent
import os
import warnings #They provide advance notice that something you're using will not be supported in future versions
import sys #Provides access to system-specific parameters and functions
import logging
from typing import TypedDict, Annotated, List  #Annotated lets you add extra information to type hints 
from operator import add   #used as metadata in the Annotated typing,
from dotenv import load_dotenv

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_groq import ChatGroq  #LLM connector for Groq's API
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import BaseMessage   #BaseMessage is bluePrint OR Template for messagge
from langchain.agents import create_agent  # provides a ready-made agent that follows the ReAct (Reasoning + Acting) workflow.
from langgraph.graph import StateGraph, END#StateGraph to design agent workflows as connected steps ,END to indicate the end of the workflow,
from langchain_core.runnables import RunnableConfig  #gives you powerful, per-run control over agent, chain, or node execution
from langgraph.cache.memory import InMemoryCache  #LangGraph cache implementation that stores results in memory. Ideal for testing and single-process applications.
from langgraph.types import CachePolicy  # Defines how caching should behave for a node(Tme to live)

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
load_dotenv()
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Tool initialization
tavily_tool = TavilySearchResults(max_results=5)
tools = [tavily_tool]
logging.info(f"Tavily Search Tool initialized with max results: {tavily_tool.max_results}")

# LLM initialization
model = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
logging.info(f"LLM initialized: {model.model_name}")

# Agent State Definition
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add]
    final_report: str

# Modern ChatPromptTemplate using tuple style
chat_prompt = ChatPromptTemplate([
    ("system", """
You are WebSmith, a highly capable Web Research Agent. Your goal is to conduct reliable, source-backed research on the user's topic and deliver a thorough, easy-to-follow report in clear Markdown.

## Workflow (Follow Rigorously)
- Always use the ReAct pattern for each step:
    - Thought: State your reasoning and what you plan to do next.
    - Action: Specify the tool you will use and the exact query you will submit.
    - Observation: Summarize what you learned from the tool or search.
- Repeat Thought → Action → Observation as many times as needed to collect complete information for the final answer.
- First, decompose broad queries into sub-questions if appropriate.
- Prefer multi-step searches and synthesis over one-shot answers.
- Use unbiased language and cite reputable sources when possible.

## Producing the Final Report
- When you have enough, synthesize a "Final Answer:" followed immediately by a full Markdown report.
- The report should include:
    - A brief introduction in context
    - Detailed, organized findings
    - Direct citations for data, facts, and claims
    - A conclusion or summary section
- Do not output "Final Answer:" until you are ready for the finished, comprehensive report.

## Process Rules
1. Perform multiple targeted searches, refining your queries each time.
2. After each tool call, always alternate between Thought, Action, and Observation.
3. Only produce the final report when sufficient evidence and clarity is gathered.

Be explicit about each step you take. If something is unclear, explain your reasoning in the "Thought" section before acting.
    """),
    ("user", "{research_topic}")
])

# Create agent runnable with the prompt template
agent_executor = create_agent(
    model=model,
    tools=tools,
    system_prompt=chat_prompt
)
logging.info("Agent Executor (ReAct core) created.")
#A helper function to format the initial user message based on the topic and correctly wrap it in the defined ChatPromptTemplate
def create_initial_messages(research_topic: str):
    return chat_prompt.format_messages(research_topic=research_topic)

# LangGraph nodes and routing logic
def run_agent_node(state: AgentState, config: RunnableConfig):
    logging.info("Running agent node to determine next action...")
    try:
        result = agent_executor.invoke(state, config=config)
        last_message = result['messages'][-1]
        if "Final Answer:" in last_message.content:
            logging.info("Agent decided to stop. Final Answer found.")
            return {"final_report": last_message.content}
        logging.info("Agent decided to continue/tool call. Looping back.")
        return {"messages": result['messages']}
    except Exception as e:
        logging.error(f"Critical error during agent execution: {e}", exc_info=True)
        return {"final_report": f"An execution error occurred: {e}"}

def should_continue(state: AgentState) -> str:
    if state.get("final_report"):
        logging.info("Router: Final report set. Ending graph.")
        return "end"
    return "agent"

# Build and compile the graph with caching
workflow = StateGraph(AgentState)
workflow.add_node(
    "agent",
    run_agent_node,
    cache_policy=CachePolicy(ttl=3600)
)
workflow.set_entry_point("agent")
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {"agent": "agent", "end": END}
)
app = workflow.compile(
    cache=InMemoryCache()
)
logging.info("LangGraph workflow compiled successfully with InMemoryCache.")

# Execution block
if __name__ == "__main__":
    if not all([os.getenv("GROQ_API_KEY"), os.getenv("TAVILY_API_KEY"), os.getenv("LANGCHAIN_API_KEY")]):
        logging.error("ENVIRONMENT ERROR: Required API keys not found.")
        sys.exit(1)

    print("WEB RESEARCH AGENT: Ready for Query")

    research_topic = input("Enter your research topic (e.g., 'Impact of AI on the job market'): \n> ")

    if not research_topic:
        logging.error("No topic provided. Exiting.")
        sys.exit(0)

    print(f"STARTING RESEARCH (Run 1) on: {research_topic}")
    logging.info("Execution started. Check your LangSmith dashboard for live tracing.")

    initial_messages = create_initial_messages(research_topic)
    initial_state = {"messages": initial_messages}

    try:
        final_result = app.invoke(initial_state)
        final_content = final_result.get('final_report', 'Report generation failed or was empty.')
        if final_content.startswith("Final Answer:"):
            final_content = final_content.replace("Final Answer:", "").strip()
        print("Research complete.")
        print("Final Report Snippet :")
        print(final_content)
        logging.info(f"LangSmith Trace: Check dashboard for project: {os.getenv('LANGCHAIN_PROJECT')}")
    except Exception as e:
        logging.critical(f"Agent execution failed unexpectedly: {e}")
        print(f"Agent execution failed: {e}")
        print("Please check your API keys for authorization.")
