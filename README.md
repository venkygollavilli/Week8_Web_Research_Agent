# Week8_Web_Research_Agent
Mini Project 2 Documentation:  Web Research Agent
Project Description
This project implements an AI-powered web research assistant capable of answering complex research queries by iteratively searching and synthesizing information from the internet. It leverages the ReAct reasoning paradigm to explicitly reason, act (search), and observe in a loop until it produces a comprehensive final report.
The system integrates the LangChain ecosystem for language model interaction, LangGraph for workflow orchestration, the Tavily Search API for live web search, and Groq's ChatGroq model for natural language generation.

Key Features
Iterative ReAct Cycle: Agent performs multiple Thought, Action, Observation steps allowing dynamic and incremental knowledge building.
Workflow Management: LangGraph's StateGraph controls the reasoning steps as nodes with conditional routing.
Modular Tool Integration: Uses Tavily Search as an external tool seamlessly interfaced with the agent.
Advanced LLM: Utilizes Groq's ChatGroq LLM capable of reasoning and synthesizing detailed reports.
Caching Mechanism: Efficiently caches node outputs to avoid redundant computations for repeated queries.
Detailed Markdown Output: Final answers are presented as structured markdown reports for clarity and readability.

Architecture
Agent State: A typed dictionary for shared mutable state including all chat messages and the final report.
Agent Executor: Built using create_agent from LangChain with system prompt (string) and tools.
LangGraph StateGraph: Defines execution graph of agent steps, with nodes for reasoning and edges for control flow.
Prompt Design: A thorough system prompt directs the agent’s ReAct behavior.
Execution Flow: On receiving a query, the agent enters iterative reasoning until a final answer is synthesized.

Technologies and Libraries
Python 3.x
LangChain and LangGraph libraries
Groq ChatGroq large language model
Tavily Search API
python-dotenv for environment management

Installation and Setup
Clone the repository to your local machine.
Create and activate a virtual environment:
python -m venv venv
source venv/bin/activate
Install dependencies:
pip install -r requirements.txt
Create a .env file in the root directory and add your API keys:
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
LANGCHAIN_API_KEY=your_langchain_api_key_here
Run the project script:
python Mini_Project-2.py


Usage
Run the script.
Input your research question when prompted.
The agent performs iterative reasoning and web searches.
A detailed research report will be output to the console.

Challenges Faced
Crafting a clear and effective ReAct prompt for reliable agent reasoning.
Managing iterative state updates across complex workflows using LangGraph.
Ensuring API keys and environment variables are managed securely.
Debugging validation errors related to prompt template usage.

Future Work
Expand tool integration for additional search providers.
Build a web-based UI for better user experience.
Incorporate more sophisticated retrieval mechanisms such as vector databases.               
| USER INPUT    |                | ENVIRONMENT VARIABLES    |
| (research topic) |                | (API KEYS, .env loading) |
         |                                      |
         |                                      |
         v                                      v
+-----------------------+                     +--------------------------+
| INITIAL MESSAG|                      | TOOLS (Tavily Search) |
| (HumanMessage
 Wrapping user input)  |  -----------+ |                            |
|       |-         |
+-----------------------+                      +--------------------------+
         |
         v
+----------------------------------------------+
| LANGGRAPH StateGraph WORKFLOW                
| - Nodes: run_agent_node                        
| - Router: should_continue                      
| - Cache: InMemoryCache                         
+----------------------------------------------+
         |
         v
+----------------------------------------------+
| AGENT EXECUTOR (create_agent)                  
| - Uses model (ChatGroq)                        
| - Uses system prompt (plain string)            
| - Uses tools (Tavily Search)                   
+----------------------------------------------+
         |
         v
+----------------------------------------------+
| LLM + TOOL INTERACTION (ReAct Loop)            
| - Thought: Agent reasons                        
| - Action: Agent calls tool                      
| - Observation: Agent receives information    |
| - Loop continues until final answer ready      
+----------------------------------------------+
         |
         v
+--------------------------+
| FINAL REPORT             
| (Synthesized from LLM + |
|  collected info)         |
+--------------------------+
         |
         v
+--------------------------+
| OUTPUT TO USER            |
+--------------------------+


Requirement.txt
langchain>=0.0.200
langchain-community
langchain-groq
langgraph
python-dotenv

langchain: Core LangChain library for LLM pipelines, prompts, agents.

langchain-community: Community tools including Tavily Search.

langchain-groq: Groq LLM integration for ChatGroq model.

langgraph: Workflow orchestration library used for StateGraph.

python-dotenv: Loads environment variables securely from .env.


Your agent performs step-by-step reasoning to answer the question: "Impact of AI in jobs?" This involves:
Receiving the human question
Using the language model (LLM) to think about the problem
Using a web search tool for external knowledge
Synthesizing findings into a final answer
LangSmith’s trace visualizes each action taken, showing messages passed, tool usage, and final reasoning.

Step-by-step Explanation of LangSmith Trace
1. Agent Initialization (graphstep1, LangGraph)
The agent starts with the human question and iteration_count=0.
It sets up for iterative processing: Thinking → Acting → Observing, using LangChain’s workflow.​
2. Model Node (graphstep1, ChatGroq)
The LLM receives the question: "Impact of AI in jobs?" and your custom ReAct prompt.
It creates a Thought: Realizes it needs data about AI impact on various industries.
Action: Plans to search using the Tavily tool.
Observation: Anticipates a broad overview from search results.​
3. Prepare Tool Call (model_to_tools)
The agent transforms its thought and planned action (searching AI’s impact) into a tool call.
Passes query "impact of AI in jobs" to the Tavily search API.​
4. Run Tool (tools, tavily_search_results_json)
The Tavily search tool fetches external web results about AI’s impact.
Output shows various summaries, employment statistics, studies, and new job trends.​
5. Pass Results Back (tools_to_model)
The agent receives Tavily’s search results and provides them to the language model again.​
6. Model Synthesis (model, ChatGroq, graphstep2)
The LLM now has both the user query and real web data.
It generates deeper insights—multiple Thought-Action-Observation blocks:
Considers positive/negative impacts, industry effects, new job creation, displacement, skill needs.
Synthesizes all facts into a "Final Answer" including the nuanced overview and recommendations.​
7. Router Node
The agent checks if the final answer has been given ("Final Answer:" string detected).
If yes, the workflow ends and the complete report is returned.​
Otherwise, it would loop for another iteration (not needed here, as all info was found).

Trace Navigation Tips
Each screenshot represents either:
LLM thinking (thoughts, actions, observations)
Tool usage/results (searching, returning info)
Message passing between workflow components
All the T-A-O steps you see in the final report come from the LLM synthesizing both the original user input and factual web data.

“ LangSmith trace shows my agent’s internal workflow for answering ‘Impact of AI in jobs?’ Step-by-step, it received the question, reasoned with the language model, called an external search tool for up-to-date information, and then synthesized a comprehensive answer based on both its own logic and the fresh search results. Each node in the trace is logged: either a model (LLM) decision, a tool action, or a combination—making it easy to audit every part of the agent’s reasoning loop.”

