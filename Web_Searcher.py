# researcher.py - FINAL, STABLE CODE (Using GROQ)
# ------------------------------------------------------------------------------------------------
# PREREQUISITES:
# 1. Install: pip install -U langchain-groq langchain-community tavily-python langgraph python-dotenv
# 2. Environment Variables (MUST be set using 'export' or in your .env file):
#    - GROQ_API_KEY="YOUR_GROQ_KEY"
#    - TAVILY_API_KEY="tvly-YOUR_TAVILY_KEY"
#    - LANGCHAIN_API_KEY="lsfk-YOUR_LANGSMITH_KEY"
# ------------------------------------------------------------------------------------------------

import os
import warnings
import sys # Import sys for reading input cleanly
from typing import TypedDict, Annotated, List
from operator import add
from dotenv import load_dotenv

# --- Load Environment Variables ---
load_dotenv()

# --- 1. CORE IMPORTS (Stable Components) ---
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage 
from langgraph.prebuilt import create_react_agent 
from langgraph.graph import StateGraph, END
from langchain_core.runnables import RunnableConfig

# Suppress warnings after imports
warnings.filterwarnings("ignore", category=DeprecationWarning)

# --- 2. CONFIGURATION & TOOLS ---

# Tool Initialization (Requires TAVILY_API_KEY)
tavily_tool = TavilySearchResults(max_results=5)
tools = [tavily_tool]

# LLM Initialization (Requires GROQ_API_KEY)
# Using Llama 3.1 8B (stable, fast, and effective for ReAct)
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# --- 3. AGENT STATE DEFINITION (LangGraph Memory) ---
class AgentState(TypedDict):
    """
    Represents the state of the agent's run. 
    The 'messages' field tracks the conversation history and the ReAct loop.
    """
    messages: Annotated[List[BaseMessage], add] 
    final_report: str

# --- 4. REASONING PROMPT (The Agent's Brain) ---

AGENT_PROMPT = """
You are an expert Web Research Agent. Your goal is to conduct comprehensive research on the topic and produce a detailed, well-structured report.

**Process Rules:**
1.  **Iterative Search:** Perform multiple, targeted searches. Refine your query based on initial observations.
2.  **Synthesis Quality:** The final report must be professional-grade Markdown.
3.  **STOP and Synthesize:** Only when you have gathered sufficient information, you MUST use the exact action: 'Final Answer:' followed immediately by the complete report content.
"""

# --- 5. CREATE THE AGENT RUNNABLE (LangGraph Prebuilt) ---
# This single line creates the core ReAct loop, handling formatting and parsing internally.
agent_executor = create_react_agent(
    model=model, 
    tools=tools, 
    prompt=AGENT_PROMPT,
)

# --- 6. LANGGRAPH NODES AND ROUTING LOGIC ---

def run_agent_node(state: AgentState, config: RunnableConfig):
    """The main node that executes the ReAct logic via the prebuilt agent."""
    try:
        # The prebuilt agent takes 'messages' as input and returns a state update.
        result = agent_executor.invoke(state, config=config)
        
        last_message = result['messages'][-1]
        
        # Check for the explicit Final Answer phrase
        if "Final Answer:" in last_message.content:
            return {"final_report": last_message.content}
        
        # Otherwise, return the messages to continue the loop
        return {"messages": result['messages']}

    except Exception as e:
        # Graceful handling of execution errors
        print(f"An error occurred during agent execution: {e}")
        return {"final_report": f"An execution error occurred: {e}"}


def should_continue(state: AgentState) -> str:
    """The router function that determines the next step: 'end' or 'agent'."""
    if state.get("final_report"):
        return "end" 
    return "agent" # Loop back to the agent node


# --- 7. BUILD AND COMPILE THE GRAPH ---

workflow = StateGraph(AgentState)
workflow.add_node("agent", run_agent_node) 
workflow.set_entry_point("agent") 

# Conditional edge creates the loop
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {"agent": "agent", "end": END}
)

app = workflow.compile()


# --- 8. EXECUTION ---

if __name__ == "__main__":
    
    # Check for API keys before running
    if not all([os.getenv("GOOGLE_API_KEY"), os.getenv("TAVILY_API_KEY"), os.getenv("LANGCHAIN_API_KEY")]):
        print("--- ENVIRONMENT ERROR ---")
        print("Required API keys (GROQ_API_KEY, TAVILY_API_KEY, LANGCHAIN_API_KEY) were not found.")
        print("Please check your .env file or set them manually using 'export'.")
        sys.exit(1) # Exit if keys are missing
    
    
    # --- INTERACTIVE USER INPUT ---
    print("\n" + "="*80)
    print("WEB RESEARCH AGENT: Ready for Query")
    print("="*80)
    
    research_topic = input("Enter your research topic (e.g., 'Impact of AI on the job market'): \n> ")
    
    if not research_topic:
        print("No topic provided. Exiting.")
        sys.exit(0)
        
    print("\n" + "="*80)
    print(f"STARTING RESEARCH on: {research_topic}")
    print("Execution started. Check your LangSmith dashboard for live tracing.")
    print("="*80)
    
    # RUN FIX: Use the standard HumanMessage for agent initialization
    initial_message = HumanMessage(content=research_topic)
    initial_state = {"messages": [initial_message]}
    
    try:
        # The invoke call is what triggers the execution loop
        final_result = app.invoke(initial_state)

        print("\n" + "="*80)
        print("FINAL RESEARCH REPORT (Synthesized)")
        print("="*80)
        
        # Extract the content from the final message or the final_report field
        final_content = final_result.get('final_report', 'Report generation failed or was empty.')
        
        # Clean up the Final Answer phrase for display
        if final_content.startswith("Final Answer:"):
             final_content = final_content.replace("Final Answer:", "").strip()

        print(final_content)
        print("\n---")
        print(f"🚀 LangSmith Trace: Check your dashboard for the full execution path under project: {os.getenv('LANGCHAIN_PROJECT')}")

    except Exception as e:
        print(f"Agent execution failed: {e}")
        print("\n---")
        print("Please check your Groq and Tavily API keys for correct authorization.")


# # researcher.py - FINAL, STABLE CODE (Using GROQ)
# # ------------------------------------------------------------------------------------------------
# # PREREQUISITES:
# # 1. Install: pip install -U langchain-groq langchain-community tavily-python langgraph python-dotenv
# # 2. Environment Variables (MUST be set using 'export' or in your .env file):
# #    - GROQ_API_KEY="YOUR_GROQ_KEY"
# #    - TAVILY_API_KEY="tvly-YOUR_TAVILY_KEY"
# #    - LANGCHAIN_API_KEY="lsfk-YOUR_LANGSMITH_KEY"
# # ------------------------------------------------------------------------------------------------

# import os
# import warnings
# from typing import TypedDict, Annotated, List
# from operator import add
# from dotenv import load_dotenv

# # --- Load Environment Variables ---
# load_dotenv()

# # --- 1. CORE IMPORTS (Stable Components) ---
# from langchain_community.tools.tavily_search import TavilySearchResults
# from langchain_groq import ChatGroq # NEW: Groq LLM integration
# from langchain_core.messages import BaseMessage, HumanMessage 
# from langgraph.prebuilt import create_react_agent 
# from langgraph.graph import StateGraph, END
# from langchain_core.runnables import RunnableConfig

# # Suppress warnings after imports
# warnings.filterwarnings("ignore", category=DeprecationWarning)

# # --- 2. CONFIGURATION & TOOLS ---

# # Tool Initialization (Requires TAVILY_API_KEY)
# tavily_tool = TavilySearchResults(max_results=5)
# tools = [tavily_tool]

# # LLM Initialization (Requires GROQ_API_KEY)
# # Using Llama 3 8B (fast and effective for ReAct)
# model = ChatGroq(model="llama-3.1-8b-instant", temperature=0)

# # --- 3. AGENT STATE DEFINITION (LangGraph Memory) ---
# class AgentState(TypedDict):
#     """
#     Represents the state of the agent's run. 
#     The 'messages' field tracks the conversation history and the ReAct loop.
#     """
#     messages: Annotated[List[BaseMessage], add] 
#     final_report: str

# # --- 4. REASONING PROMPT (The Agent's Brain) ---

# AGENT_PROMPT = """
# You are an expert Web Research Agent. Your goal is to conduct comprehensive research on the topic and produce a detailed, well-structured report.

# **Process Rules:**
# 1.  **Iterative Search:** Perform multiple, targeted searches. Refine your query based on initial observations.
# 2.  **Synthesis Quality:** The final report must be professional-grade Markdown.
# 3.  **STOP and Synthesize:** Only when you have gathered sufficient information, you MUST use the exact action: 'Final Answer:' followed immediately by the complete report content.
# """

# # --- 5. CREATE THE AGENT RUNNABLE (LangGraph Prebuilt) ---
# # This single line creates the core ReAct loop, resolving all prior import/parsing issues.
# agent_executor = create_react_agent(
#     model=model, 
#     tools=tools, 
#     prompt=AGENT_PROMPT,
# )

# # --- 6. LANGGRAPH NODES AND ROUTING LOGIC ---

# def run_agent_node(state: AgentState, config: RunnableConfig):
#     """The main node that executes the ReAct logic via the prebuilt agent."""
#     try:
#         # The prebuilt agent takes 'messages' as input and returns a state update.
#         result = agent_executor.invoke(state, config=config)
        
#         last_message = result['messages'][-1]
        
#         # Check for the explicit Final Answer phrase
#         if "Final Answer:" in last_message.content:
#             return {"final_report": last_message.content}
        
#         # Otherwise, return the messages to continue the loop
#         return {"messages": result['messages']}

#     except Exception as e:
#         # Graceful handling of execution errors
#         print(f"An error occurred during agent execution: {e}")
#         return {"final_report": f"An execution error occurred: {e}"}


# def should_continue(state: AgentState) -> str:
#     """The router function that determines the next step: 'end' or 'agent'."""
#     if state.get("final_report"):
#         return "end" 
#     return "agent" # Loop back to the agent node


# # --- 7. BUILD AND COMPILE THE GRAPH ---

# workflow = StateGraph(AgentState)
# workflow.add_node("agent", run_agent_node) 
# workflow.set_entry_point("agent") 

# # Conditional edge creates the loop
# workflow.add_conditional_edges(
#     "agent",
#     should_continue,
#     {"agent": "agent", "end": END}
# )

# app = workflow.compile()


# # --- 8. EXECUTION ---

# if __name__ == "__main__":
    
#     # Check for API keys before running
#     if not all([os.getenv("GROQ_API_KEY"), os.getenv("TAVILY_API_KEY"), os.getenv("LANGCHAIN_API_KEY")]):
#         print("--- ENVIRONMENT ERROR ---")
#         print("Required API keys (GROQ_API_KEY, TAVILY_API_KEY, LANGCHAIN_API_KEY) were not found.")
#         print("Please check your .env file or set them manually using 'export'.")
#     else:
#         research_topic = "The projected impact of autonomous vehicles on urban infrastructure and traffic patterns in major Asian cities over the next decade."
        
#         print("\n" + "="*80)
#         print(f"STARTING WEB RESEARCH AGENT on: {research_topic}")
#         print("="*80)
#         print("Execution started. Check your LangSmith dashboard for live tracing.")
        
#         # RUN FIX: Use the standard HumanMessage for agent initialization (to avoid message type conflict)
#         initial_message = HumanMessage(content=research_topic)
#         initial_state = {"messages": [initial_message]}
        
#         try:
#             # The invoke call is what triggers the execution loop
#             final_result = app.invoke(initial_state)

#             print("\n" + "="*80)
#             print("FINAL RESEARCH REPORT (Synthesized)")
#             print("="*80)
            
#             # Extract the content from the final message or the final_report field
#             final_content = final_result.get('final_report', 'Report generation failed or was empty.')
            
#             # Clean up the Final Answer phrase for display
#             if final_content.startswith("Final Answer:"):
#                  final_content = final_content.replace("Final Answer:", "").strip()

#             print(final_content)
#             print("\n---")
#             print(f"🚀 LangSmith Trace: Check your dashboard for the full execution path under project: {os.getenv('LANGCHAIN_PROJECT')}")

#         except Exception as e:
#             print(f"Agent execution failed: {e}")
#             print("\n---")
#             print("Please check your Groq and Tavily API keys for correct authorization.")
# # researcher.py - FINAL, STABLE CODE
# # ------------------------------------------------------------------------------------------------
# # Prerequisite: Ensure you have a .env file in the same directory with these keys set:
# # GOOGLE_API_KEY=AIzaSy...
# # TAVILY_API_KEY=tvly-...
# # LANGCHAIN_API_KEY=lsfk-...
# # LANGCHAIN_TRACING_V2=true
# # ------------------------------------------------------------------------------------------------

# import os
# import warnings
# from typing import TypedDict, Annotated, List
# from operator import add
# from dotenv import load_dotenv

# # --- Load Environment Variables ---
# load_dotenv()

# # --- 1. CORE IMPORTS ---
# from langchain_community.tools.tavily_search import TavilySearchResults
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_core.messages import BaseMessage, HumanMessage 
# from langgraph.prebuilt import create_react_agent 
# from langgraph.graph import StateGraph, END
# from langchain_core.runnables import RunnableConfig

# # Suppress warnings after imports
# warnings.filterwarnings("ignore", category=DeprecationWarning)

# # --- 2. CONFIGURATION & TOOLS ---

# # Tool Initialization (Requires TAVILY_API_KEY)
# tavily_tool = TavilySearchResults(max_results=5)
# tools = [tavily_tool]

# # LLM Initialization (Requires GOOGLE_API_KEY)
# model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# # --- 3. AGENT STATE DEFINITION (LangGraph Memory) ---
# class AgentState(TypedDict):
#     """
#     Represents the state of the agent's run. 
#     The 'messages' field tracks the conversation history and the ReAct loop.
#     """
#     messages: Annotated[List[BaseMessage], add] 
#     final_report: str

# # --- 4. REASONING PROMPT (The Agent's Brain) ---

# AGENT_PROMPT = """
# You are an expert Web Research Agent. Your goal is to conduct comprehensive research on the topic and produce a detailed, well-structured report.

# **Process Rules:**
# 1.  **Iterative Search:** Perform multiple, targeted searches. Refine your query based on initial observations.
# 2.  **Synthesis Quality:** The final report must be professional-grade Markdown (use headings, lists).
# 3.  **STOP and Synthesize:** Only when you have gathered sufficient information, you MUST use the exact action: 'Final Answer:' followed immediately by the complete report content.
# """

# # --- 5. CREATE THE AGENT RUNNABLE (LangGraph Prebuilt) ---
# # This single line creates the core ReAct loop, handling formatting and parsing internally.
# agent_executor = create_react_agent(
#     model=model, 
#     tools=tools, 
#     prompt=AGENT_PROMPT,
# )

# # --- 6. LANGGRAPH NODES AND ROUTING LOGIC ---

# def run_agent_node(state: AgentState, config: RunnableConfig):
#     """The main node that executes the ReAct logic via the prebuilt agent."""
#     try:
#         # Pass the current graph state (messages) to the agent executor
#         result = agent_executor.invoke(state, config=config)
        
#         last_message = result['messages'][-1]
        
#         # Check for the explicit Final Answer phrase
#         if "Final Answer:" in last_message.content:
#             # If found, set the final_report field to end the graph
#             return {"final_report": last_message.content}
        
#         # Otherwise, return the messages to continue the loop
#         return {"messages": result['messages']}

#     except Exception as e:
#         # Graceful handling of execution errors
#         print(f"An error occurred during agent execution: {e}")
#         return {"final_report": f"An execution error occurred: {e}"}


# def should_continue(state: AgentState) -> str:
#     """The router function that determines the next step: 'end' or 'agent'."""
#     # If the final_report field is populated, the agent is done.
#     if state.get("final_report"):
#         return "end" 
#     return "agent" # Loop back to the agent node


# # --- 7. BUILD AND COMPILE THE GRAPH ---

# workflow = StateGraph(AgentState)
# workflow.add_node("agent", run_agent_node) 
# workflow.set_entry_point("agent") 

# # Conditional edge creates the loop
# workflow.add_conditional_edges(
#     "agent",
#     should_continue,
#     {"agent": "agent", "end": END}
# )

# app = workflow.compile()


# # --- 8. EXECUTION ---

# if __name__ == "__main__":
    
#     # Check for API keys before running
#     if not all([os.getenv("GOOGLE_API_KEY"), os.getenv("TAVILY_API_KEY"), os.getenv("LANGCHAIN_API_KEY")]):
#         print("--- ENVIRONMENT ERROR ---")
#         print("Required API keys (GOOGLE_API_KEY, TAVILY_API_KEY, LANGCHAIN_API_KEY) were not found.")
#         print("Please check your .env file or set them manually using 'export'.")
#     else:
#         research_topic = "The projected impact of autonomous vehicles on urban infrastructure and traffic patterns in major Asian cities over the next decade."
        
#         print("\n" + "="*80)
#         print(f"STARTING WEB RESEARCH AGENT on: {research_topic}")
#         print("="*80)
#         print("Execution started. Check your LangSmith dashboard for live tracing.")
        
#         # RUN FIX: Use the standard HumanMessage for agent initialization
#         initial_message = HumanMessage(content=research_topic)
#         initial_state = {"messages": [initial_message]}
        
#         # The invoke call is what triggers the execution loop
#         final_result = app.invoke(initial_state)

#         print("\n" + "="*80)
#         print("FINAL RESEARCH REPORT (Synthesized)")
#         print("="*80)
        
#         # Extract the content from the final message or the final_report field
#         final_content = final_result.get('final_report', 'Report generation failed or was empty.')
        
#         # Clean up the Final Answer phrase for display
#         if final_content.startswith("Final Answer:"):
#              final_content = final_content.replace("Final Answer:", "").strip()

#         print(final_content)
#         print("\n---")
#         print(f"🚀 LangSmith Trace: Check your dashboard for the full execution path under project: {os.getenv('LANGCHAIN_PROJECT')}")