import os
import sys
import logging
import warnings
from typing import TypedDict, Annotated, List
from operator import add
from dotenv import load_dotenv


from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage   #BaseMessage is a base class designed to represent and store individual messages exchanged in the conversation between the user and the agent.,HumanMessage is from user
from langchain.agents import create_agent # provides a ready-made agent that follows the ReAct (Reasoning + Acting) workflow.
from langgraph.graph import StateGraph, END  #Core components of LangGraph. StateGraph defines the structure of your agent's workflow, and END signifies the termination of the workflow.
from langchain_core.runnables import RunnableConfig   #standardized container for metadata and execution options that travels alongside the data (state) through the LangGraph workflow.adn RunnableConfig holds the rules for processing that data (the itinerary).
from langgraph.cache.memory import InMemoryCache
from langgraph.types import CachePolicy
#OutParser
from langchain_core.output_parsers import BaseOutputParser # tool to convert raw text output from LLMs into structured, clean, and validated data by writing small parser classes

# Modern conversation memory
from langgraph.checkpoint.memory import MemorySaver #designed to manage agent memory in LangGraph workflows.

# Suppress deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ResearchAgent")


# STATE DEFINITION
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add]
    final_report: str
    iteration_count: int

#Stores all configurable parameters like model name,  max iterations, max search results, and cache expiry time.
class Config:
    def __init__(self): #self is that it's a mandatory convention in Python methods used to refer to the instance (object) itself.
        self.model_name = "llama-3.1-8b-instant"
        self.temperature = 0
        self.max_iterations = 5
        self.max_results = 4
        self.cache_expiry_sec = 86400

    def check_env_keys(self):
        keys = ["GROQ_API_KEY", "TAVILY_API_KEY", "LANGCHAIN_API_KEY", "LANGCHAIN_PROJECT"]
        missing = [k for k in keys if not os.getenv(k)]
        if missing:
            logger.warning(f"Missing environment keys: {missing}. Check your .env file.")
        if os.getenv("LANGCHAIN_API_KEY"):
            os.environ["LANGCHAIN_TRACING_V2"] = "true"
            logger.info("LangSmith tracing enabled via environment variables.")
        return True


def trim_messages(messages: List[BaseMessage], max_length=9000) -> List[BaseMessage]:
    combined = "" #Tracking total length
    trimmed = []  #Storing the final messages
    # Preserve the history starting from the end
    for msg in reversed(messages):
        content = str(msg.content)
        if len(combined) + len(content) > max_length:
            break
        combined = content + combined
        trimmed.insert(0, msg)
    # Always ensure the original HumanMessage (the query) is included if possible
    if messages and isinstance(messages[0], HumanMessage) and messages[0] not in trimmed:
        trimmed.insert(0, messages[0])
    return trimmed

#Custom Output Parser to extract clean final answer
class ResearchAgentOutputParser(BaseOutputParser):
    def parse(self, output: str) -> str:
        if "Final Answer:" in output:
            return output.split("Final Answer:", 1)[1].strip()
        return output.strip()

# THE RESEARCH AGENT CLASS
class ResearchAgent:
    def __init__(self, cfg: Config):
        self.cfg = cfg  #stores the configuration object (with model name, max iterations, etc.)
        self.search_tool = TavilySearchResults(max_results=cfg.max_results)
        self.llm_model = ChatGroq(model=cfg.model_name, temperature=cfg.temperature)
        self.output_parser = ResearchAgentOutputParser()

        # Plain string as system prompt for agent creation
        system_prompt = (
            "You are a Web Research Expert Agent. Use the ReAct pattern carefully. "
            "For each step, output Thought, Action, Observation. Perform focused searches. "
            "When ready, give the comprehensive final report starting with 'Final Answer:' in markdown."
        )
        self.memory_saver = MemorySaver()  # Modern memory checkpointer

        self.agent = create_agent(
            model=self.llm_model,
            tools=[self.search_tool],
            system_prompt=system_prompt,
            checkpointer=self.memory_saver,
        )

        self._build_workflow()   # constructs a LangGraph StateGraph workflow with nodes and edges managing the iterative research steps, caching, and termination logic.
        logger.info("ResearchAgent initialized with plain string system_prompt and MemorySaver.")

    def _build_workflow(self):
        graph = StateGraph(AgentState) #It creates a new instance of a LangGraph, which is a system for building agent state machines.
        graph.add_node("agent", self._agent_step, cache_policy=CachePolicy(ttl=self.cfg.cache_expiry_sec))
        graph.set_entry_point("agent")  #It specifies which node the workflow must start at.
        #It defines the rules for moving from the "agent" node to the next step
        graph.add_conditional_edges("agent", self._router, {"agent": "agent", "end": END})
        #It takes the defined graph structure (nodes and edges) and compiles it into a runnable application (workflow_app).
        self.workflow_app = graph.compile(cache=InMemoryCache())   #InMemoryCache provides temporary storage for intermediate results during execution.

    def _agent_step(self, state: AgentState, config: RunnableConfig) -> dict:
        """The main ReAct agent execution step with simple error handling."""
        iteration = state.get("iteration_count", 0) + 1
        logger.info(f"Iteration {iteration} started")

        if iteration > self.cfg.max_iterations:
            logger.info("Max iterations reached. Stopping and reporting with last available data.")
             # Synthesize a simple fallback if max iterations exceeded
            ai_msgs = [msg.content for msg in state.get("messages", []) if hasattr(msg, "content")]
            summary = "\n".join(ai_msgs[-5:]) if ai_msgs else "No useful insights generated."
            final_text = f"Final Answer:\n# Iteration Limit Fallback\n\n{summary}\n\n(Max iterations reached.)"
            parsed = self.output_parser.parse(final_text)
            return {"final_report": parsed, "iteration_count": iteration}
        
        # Trim messages before invocation
        state["messages"] = trim_messages(state["messages"])

        try:
            # AGENT EXECUTION
            result = self.agent.invoke(state, config=config)
            last_msg = result["messages"][-1]
            content = last_msg.content.strip()

            # SUCCESS/TERMINATION CHECK
            if "Final Answer:" in content:
                logger.info("Final Answer detected, finishing research.")
                parsed = self.output_parser.parse(content)
                return {"final_report": parsed, "iteration_count": iteration}
            else:
                return {"messages": result["messages"], "iteration_count": iteration}

        except Exception as e:
            # SIMPLE EXCEPTION HANDLING: If any error occurs, report with simple fallback
            logger.error(f"Iteration {iteration} failed: {e}", exc_info=True)
            ai_msgs = [msg.content for msg in state.get("messages", []) if hasattr(msg, "content")]
            summary = "\n".join(ai_msgs[-5:]) if ai_msgs else "No useful insights generated."
            final_text = f"Final Answer:\n# Simple Fallback Summary\n\n{summary}\n\n(Error during run.)"
            parsed = self.output_parser.parse(final_text)
            return {"final_report": parsed, "iteration_count": iteration}

    # GRAPH ROUTER 
    def _router(self, state: AgentState) -> str:
        if state.get("final_report"):
            return "end"
        return "agent"

    # EXECUTION
    def run(self, topic: str):
        logger.info(f"Running research for topic: {topic}")
        initial_state = {"messages": [HumanMessage(content=topic)], "iteration_count": 0}
        # Invoke the LangGraph workflow
        result = self.workflow_app.invoke(initial_state)
        # Clean up the report for display
        report = result.get("final_report", "")
        return report.strip()

# ENTRY POINT
def main():
    load_dotenv()
    cfg = Config()
    cfg.check_env_keys()

    print("--- Web Research Agent ---")
    topic = input("Enter research topic:\n> ").strip()
    if not topic:
        logger.error("No topic input, exiting.")
        sys.exit(0)

    try:
        agent = ResearchAgent(cfg)
        output = agent.run(topic)
        print("FINAL RESEARCH REPORT")
        print(output)
        logger.info("Report generation finished. Check LangSmith for trace.")
    except Exception as e:
        logger.error(f"A fatal error occurred during initialization/run: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

