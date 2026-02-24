from typing import TypedDict, List, Dict
from .RelevanceChecker import RelevanceChecker
from .ResearcherAgent import Researcher
from .VerificationAgent import Verifier, OutputStructure
from langgraph.graph import StateGraph, END
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document


class AgentState(TypedDict):
    user_query: str
    documents: List[Document]
    draft_response: str
    verification_report: OutputStructure
    is_relevant: bool
    retriver: EnsembleRetriever

class AgentWorkflow:
    def __init__(self):
        self.relevance_checker = RelevanceChecker()
        self.researcher = Researcher()
        self.verifier = Verifier()
        self.workflow = self.build_workflow()
        
    def build_workflow(self):
        graph = StateGraph(AgentState)
        graph.add_node("check_relevance",self.check_relevance)
        graph.add_node("research", self.research)
        graph.add_node("verify", self.verify)
        
        graph.set_entry_point("check_relevance")
        
        graph.add_conditional_edges("check_relevance", self.is_relevance)
        graph.add_edge("research", "verify")
        graph.add_conditional_edges("verify", self.is_verified)
        
        
        return graph.compile()
        
        
    def check_relevance(self, state: AgentState):
        response = self.relevance_checker.check(state["user_query"], state["retriver"], k=3)
        
        if response in ["CAN_ANSWER", "PARTIAL"]:
            return {"is_relevant": True,}
        elif response == "NO_MATCH":
            return {
                "is_relevant": False,
                "draft_response": "This question isn't related (or there's no data) for your query. Please ask another question relevant to the uploaded document(s)."
            }
    
    def is_relevance(self, state: AgentState):
        return "research" if state["is_relevant"] else END
        
    def research(self, state: AgentState):
        if not state["verification_report"]:
            response = self.researcher.research(state["user_query"], state["documents"])
        else:
            response = self.researcher.re_research(state["user_query"], state["documents"], state["draft_response"], state["verification_report"])
        return {"draft_response": response}
    
    def verify(self, state: AgentState):
        response = self.verifier.verify(state["user_query"], state["draft_response"], state["documents"])
        return {"verification_report": response}
    
    def is_verified(self, state: AgentState):
        if state["verification_report"].has_issues:
            if state["verification_report"].relevant and state["verification_report"].supported:
                return END
            return "research"
        return END
    
    def run(self, question: str, retriver: EnsembleRetriever)->Dict[str,str]:
        
        documents = retriver.invoke(question)[:3]
        
        intial_state: AgentState = {
            "user_query": question,
            "documents": documents,
            "draft_response":"",
            "verification_report":None,
            "is_relevant": False,
            "retriver": retriver
        }
        
        final_state = self.workflow.invoke(intial_state)
        return {
            "draft_answer": final_state["draft_response"],
            "verification_report": final_state["verification_report"],
            "is_relevant": final_state["is_relevant"]
        }
    
