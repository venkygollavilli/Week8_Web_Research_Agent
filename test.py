#Implementing chache and logging in the LangGraph-based Web Research Agent
import os
import warnings  #They provide advance notice that something you're using will not be supported in future versions
import sys   #Provides access to system-specific parameters and functions
import logging 
from typing import TypedDict, Annotated, List #Annotated lets you add extra information to type hints 
from operator import add #used as metadata in the Annotated typing,
from dotenv import load_dotenv
# Configure Basic Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
# Load Environment Variables
load_dotenv()
# CORE IMPORTS
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_groq import ChatGroq  #LLM connector for Groq's API
from langchain_core.messages import BaseMessage, HumanMessage   #BaseMessage is bluePrint OR Template for messagge,HumanMessage iis from user
from langgraph.prebuilt import create_react_agent  # provides a ready-made agent that follows the ReAct (Reasoning + Acting) workflow.
from langgraph.graph import StateGraph, END #StateGraph to design agent workflows as connected steps ,END to indicate the end of the workflow,
from langchain_core.runnables import RunnableConfig  #gives you powerful, per-run control over agent, chain, or node execution
#CACHING IMPORTS
from langgraph.cache.memory import InMemoryCache  #LangGraph cache implementation that stores results in memory. Ideal for testing and single-process applications.
from langgraph.types import CachePolicy  # Defines how caching should behave for a node(Tme to live)

# Suppress warnings after imports
warnings.filterwarnings("ignore", category=DeprecationWarning)

#CONFIGURATION & TOOLS 
# Tool Initialization (Requires TAVILY_API_KEY)
tavily_tool = TavilySearchResults(max_results=5)
tools = [tavily_tool]
logging.info(f"Tavily Search Tool initialized with max results: {tavily_tool.max_results}")

# LLM Initialization (Requires GROQ_API_KEY)
model = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
logging.info(f"LLM initialized: {model.model_name}")

#AGENT STATE DEFINITION (LangGraph Memory) 
class AgentState(TypedDict):   
    """
    Defines the structure of the state object that will be passed between nodes in the LangGraph workflow
    Represents the state of the agent's run. 
    """
    messages: Annotated[List[BaseMessage],add] 
    final_report: str

#REASONING PROMPT (The Agent's Brain) 
AGENT_PROMPT = """
You are an expert Web Research Agent. Your goal is to conduct comprehensive research on the topic and produce a detailed, well-structured report.

Process Rules:
1.Iterative Search:Perform multiple, targeted searches. Refine your query based on initial observations.
2.Synthesis Quality:The final report must be professional-grade Markdown.
3.STOP and Synthesize:Only when you have gathered sufficient information, you MUST use the exact action: 'Final Answer:' followed immediately by the complete report content.
"""

#CREATE THE AGENT RUNNABLE 
agent_executor = create_react_agent(
    model=model, 
    tools=tools, 
    prompt=AGENT_PROMPT,
)
logging.info("Agent Executor (ReAct core) created.")

#LANGGRAPH NODES AND ROUTING LOGIC 
def run_agent_node(state: AgentState, config: RunnableConfig):
    """The main node that executes the ReAct logic via the prebuilt agent."""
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

#Router function
def should_continue(state: AgentState) -> str:
    """The router function that determines the next step: 'end' or 'agent'."""
    if state.get("final_report"):
        logging.info("Router: Final report set. Ending graph.")
        return "end" 
    return "agent" 

#BUILD AND COMPILE THE GRAPH (CACHING ENABLED)
workflow = StateGraph(AgentState)
#Add node with the CACHE POLICY (TTL set to 1 hour = 3600 seconds)
workflow.add_node(
    "agent",
    run_agent_node,
    cache_policy=CachePolicy(ttl=3600)  # Applies caching to this node
)
workflow.set_entry_point("agent") 

workflow.add_conditional_edges(
    "agent",
    should_continue,
    {"agent": "agent", "end": END}
)
#Compile the graph, passing the CACHE object directly
app = workflow.compile(
    cache=InMemoryCache() # Pass the cache object here as requested
)
logging.info("LangGraph workflow compiled successfully with InMemoryCache.")

#EXECUTION
if __name__ == "__main__":
    
    # Check for API keys before running
    if not all([os.getenv("GROQ_API_KEY"), os.getenv("TAVILY_API_KEY"), os.getenv("LANGCHAIN_API_KEY")]):
        logging.error("ENVIRONMENT ERROR: Required API keys (GROQ_API_KEY, TAVILY_API_KEY, LANGCHAIN_API_KEY) were not found.")
        sys.exit(1)
     
    # INTERACTIVE USER INPUT 
    print("WEB RESEARCH AGENT: Ready for Query")
    
    research_topic = input("Enter your research topic (e.g., 'Impact of AI on the job market'): \n> ")
    
    if not research_topic:
        logging.error("No topic provided. Exiting.")
        sys.exit(0)
        
    print(f"STARTING RESEARCH (Run 1) on: {research_topic}")
    logging.info("Execution started. Check your LangSmith dashboard for live tracing.")
    
    # RUN FIX: Use the standard HumanMessage for agent initialization
    initial_message = HumanMessage(content=research_topic)
    initial_state = {"messages": [initial_message]}
    
    # Run 1: Should be slow (no cache hit)
    try:
        final_result = app.invoke(initial_state)

        print("Run 1 complete (First execution).")
        
        # TEST CACHE HIT 
        print(f"STARTING RESEARCH (Run 2 - CACHE TEST) on: {research_topic}")
        print("If successful, this run will be instant.")
        
        # Run 2: Should be INSTANT (cache hit)
        final_result_cached = app.invoke(initial_state)
        final_content = final_result_cached.get('final_report', 'Report generation failed or was empty.')
        
        # Clean up the Final Answer phrase for display
        if final_content.startswith("Final Answer:"):
             final_content = final_content.replace("Final Answer:", "").strip()

        print("Run 2 complete (Instantaneously from Cache).")
        print("Final Report Snippet (from Cache):")
        print(final_content[:150] + "...")
        logging.info(f"LangSmith Trace: Check the dashboard for project: {os.getenv('LANGCHAIN_PROJECT')}")

    except Exception as e:
        logging.critical(f"Agent execution failed unexpectedly: {e}")
        print(f"Agent execution failed: {e}")
        print("Please check your Groq and Tavily API keys for correct authorization.")


# #  This implementation uses 'cache' parameter as requested, which relies on the latest LangGraph caching API.
# import os
# import warnings  #They provide advance notice that something you're using will not be supported in future versions
# import sys  #Provides access to system-specific parameters and functions
# from typing import TypedDict, Annotated, List
# from operator import add
# from dotenv import load_dotenv

# # Load Environment Variables
# load_dotenv()

# #CORE IMPORTS (Stable Components) 
# from langchain_community.tools.tavily_search import TavilySearchResults
# from langchain_groq import ChatGroq 
# from langchain_core.messages import BaseMessage, HumanMessage 
# from langgraph.prebuilt import create_react_agent 
# from langgraph.graph import StateGraph, END
# from langchain_core.runnables import RunnableConfig

# #CACHING IMPORTS (Using Requested Structure) 
# # NOTE: We assume this import path now works, as it is the last failing point.
# from langgraph.cache.memory import InMemoryCache 
# from langgraph.types import CachePolicy


# # Suppress warnings after imports
# warnings.filterwarnings("ignore", category=DeprecationWarning)
# # CONFIGURATION & TOOLS
# # Tool Initialization (Requires TAVILY_API_KEY)
# tavily_tool = TavilySearchResults(max_results=5)
# tools = [tavily_tool]

# # LLM Initialization (Requires GROQ_API_KEY)
# model = ChatGroq(model="llama-3.1-8b-instant", temperature=0)

# # AGENT STATE DEFINITION (LangGraph Memory) ---
# class AgentState(TypedDict):
#     """
#     Represents the state of the agent's run. 
#     """
#     messages: Annotated[List[BaseMessage], add] 
#     final_report: str

# #REASONING PROMPT (The Agent's Brain) 

# AGENT_PROMPT = """
# You are an expert Web Research Agent. Your goal is to conduct comprehensive research on the topic and produce a detailed, well-structured report.

# **Process Rules:**
# 1.  **Iterative Search:** Perform multiple, targeted searches. Refine your query based on initial observations.
# 2.  **Synthesis Quality:** The final report must be professional-grade Markdown.
# 3.  **STOP and Synthesize:** Only when you have gathered sufficient information, you MUST use the exact action: 'Final Answer:' followed immediately by the complete report content.
# """

# #CREATE THE AGENT RUNNABLE
# agent_executor = create_react_agent(
#     model=model, 
#     tools=tools, 
#     prompt=AGENT_PROMPT,
# )

# #LANGGRAPH NODES AND ROUTING LOGIC 

# def run_agent_node(state: AgentState, config: RunnableConfig):
#     """The main node that executes the ReAct logic via the prebuilt agent."""
#     try:
#         result = agent_executor.invoke(state, config=config)
#         last_message = result['messages'][-1]
        
#         if "Final Answer:" in last_message.content:
#             return {"final_report": last_message.content}
        
#         return {"messages": result['messages']}

#     except Exception as e:
#         print(f"An error occurred during agent execution: {e}")
#         return {"final_report": f"An execution error occurred: {e}"}


# def should_continue(state: AgentState) -> str:
#     """The router function that determines the next step: 'end' or 'agent'."""
#     if state.get("final_report"):
#         return "end" 
#     return "agent" 


# #BUILD AND COMPILE THE GRAPH (CACHING ENABLED)

# workflow = StateGraph(AgentState)

# #Add node with the CACHE POLICY (TTL set to 1 hour = 3600 seconds)
# workflow.add_node(
#     "agent",
#     run_agent_node,
#     cache_policy=CachePolicy(ttl=3600)  # Applies caching to this node
# )
# workflow.set_entry_point("agent") 

# workflow.add_conditional_edges(
#     "agent",
#     should_continue,
#     {"agent": "agent", "end": END}
# )

# #  Compile the graph, passing the CACHE object directly
# app = workflow.compile(
#     cache=InMemoryCache() # Pass the cache object here as requested
# )


# #EXECUTION 

# if __name__ == "__main__":
    
#     # Check for API keys before running
#     if not all([os.getenv("GROQ_API_KEY"), os.getenv("TAVILY_API_KEY"), os.getenv("LANGCHAIN_API_KEY")]):
#         print("--- ENVIRONMENT ERROR ---")
#         print("Required API keys (GROQ_API_KEY, TAVILY_API_KEY, LANGCHAIN_API_KEY) were not found.")
#         sys.exit(1)
    
    
#     # INTERACTIVE USER INPUT 
#     print("WEB RESEARCH AGENT: Ready for Query")
    
#     research_topic = input("Enter your research topic (e.g., 'Impact of AI on the job market'): \n> ")
    
#     if not research_topic:
#         print("No topic provided. Exiting.")
#         sys.exit(0)
        
#     print(f"STARTING RESEARCH (Run 1) on: {research_topic}")
#     print("Execution started. Check your LangSmith dashboard for live tracing.")
#     # RUN FIX: Use the standard HumanMessage for agent initialization
#     initial_message = HumanMessage(content=research_topic)
#     initial_state = {"messages": [initial_message]}
    
#     # Run 1: Should be slow (no cache hit)
#     try:
#         final_result = app.invoke(initial_state)

#         print("Run 1 complete (First execution).")
        
#         #TEST CACHE HIT 
#         print(f"STARTING RESEARCH (Run 2 - CACHE TEST) on: {research_topic}")
#         print("If successful, this run will be instant.")
#         print("="*80)
        
#         # Run 2: Should be INSTANT (cache hit)
#         final_result_cached = app.invoke(initial_state)
        
#         final_content = final_result_cached.get('final_report', 'Report generation failed or was empty.')
        
#         # Clean up the Final Answer phrase for display
#         if final_content.startswith("Final Answer:"):
#              final_content = final_content.replace("Final Answer:", "").strip()

#         print("Run 2 complete (Instantaneously).")
#         print("Final Report Snippet (from Cache):")
#         print(final_content[:150] + "...")
#         print(f"🚀 LangSmith Trace: Check your dashboard for the full execution path.")

#     except Exception as e:
#         print(f"Agent execution failed: {e}")
#         print("Please check your Groq and Tavily API keys for correct authorization.")




