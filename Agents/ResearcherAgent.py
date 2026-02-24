from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from typing import List
from .VerificationAgent import OutputStructure

class Researcher:
    def __init__(self):
        self.llm = ChatOllama(model="llama3.2", temperature=0)
        
    def research(self, question: str, context: List[str])-> str:
        prompt = ChatPromptTemplate.from_messages([(
                "system",
                """
                You are an AI assistant designed to provide precise and factual answers based on the given context.

                **Instructions:**
                - Answer the following question using only the provided context.
                - Be clear, concise, and factual.
                - Return as much information as you can get from the context.
                - Always answer only from context
                """
            ),
            (
                "human",
                "**Question:** {question}\n**Context:**\n{context}"
            )]
        )
        
        research_chain = prompt | self.llm
        response = research_chain.invoke({"question":question, "context":context})
        print(f"Researcher Agent: {response.content}")
        return response.content
    
    def re_research(self, user_query: str, context: List[str], drafted_response, verification_report: OutputStructure):
        
        prompt = ChatPromptTemplate.from_messages([
            ("system",
            """You are an expert academic researcher. Your task is to CRITIQUE and REVISE a previously drafted response that failed a quality audit.
            
            STRICT RULES:
            1. REPAIR ONLY: Identify the 'unsupported' claims in the Drafted Response and replace them with specific, verified facts from the Context.
            2. CONTEXT ONLY: If a claim in the draft isn't supported in the Context, delete it or replace it with what IS in the Context.
            3. BE SPECIFIC: Generate detailed content with concrete references from the Context.
            """),
            ("human",
            """
            **User Query**: {user_query}

            **Paper Context**: 
            {context}

            ---
            **PREVIOUS DRAFTED RESPONSE (TO BE FIXED)**:
            "{drafted_response}"

            **ISSUES FOUND TO FIX**:
            - Relevant: {is_relevant}
            - Unsupported Claims: {unsupported}
            - Contradictions: {contradictions}
            - Feedback: {feedback}
            
            **Task**: Provide a revised paragraph that fixes these issues while maintaining accuracy to the paper content.
            """)
        ])
        
        unsupported_str = "\n".join([f"- {list(d.keys())[0]}: {list(d.values())[0]}" for d in (verification_report.unsupported_claims or [])])
        contradictions_str = "\n".join([f"- {list(d.keys())[0]}: {list(d.values())[0]}" for d in (verification_report.contradictions or [])])

        research_chain = prompt | self.llm
        
        response = research_chain.invoke({
            "user_query": user_query, 
            "context": context, 
            "drafted_response": drafted_response,
            "is_relevant": verification_report.relevant,
            "unsupported": unsupported_str if unsupported_str else "None",
            "contradictions": contradictions_str if contradictions_str else "None",
            "feedback": ". ".join(verification_report.additional_details or ["No additional feedback"])
        })
        print("Researcher Revised Draft:", response)
        
        return response.content
    
if __name__ == "__main__":
    r = Researcher()
    question = "What is Backpropagation?",
    context = "Backpropagation is a supervised learning algorithm used to train neural networks..."
    response = r.research(question,context)
    print(response)