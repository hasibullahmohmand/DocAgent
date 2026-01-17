from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain.tools import tool
from typing import List, Optional, Dict
from pydantic import BaseModel, Field

class OutputStructure(BaseModel):
    supported: bool = Field(description="True ONLY if every claim in the answer is explicitly supported by the context.")
    relevant: bool = Field(description="True if the answer directly addresses the user's specific question.")
    has_issues: bool = Field(description="True if the lists 'unsupported_claims' or 'contradictions' are not empty.")
    unsupported_claims: Optional[List[Dict[str, str]]] = Field(description="Key value pair of unsupported claims and full reasons of any unsupported claims if present.")
    contradictions: Optional[List[Dict[str,str]]] = Field(description="Key value pair of contradicitons and full reasons of any contradictions if present.")
    additional_details: Optional[List[str]] = Field(description="Any extra information or explanations")

class Verifier:
    def __init__(self):
        self.llm = ChatOllama(model="llama3.2", temperature=0)
        
    def verify(self, question:str, answer:str, context:List[str])->str:
        prompt = ChatPromptTemplate.from_messages([(
                "system",
                """
                You are an expert RAG (Retrieval-Augmented Generation) Evaluator. Your task is to audit a candidate Answer to a Question based *solely* on the provided Context.

                **Guidelines for Evaluation:**

                1.  **Relevance Check:**
                    - Does the Answer directly address the user's Question?
                    - If the answer talks about the topic but ignores the specific constraint of the question, mark `relevant` as False.

                2.  **Support & Hallucination Check:**
                    - verify that every claim in the Answer is supported by the Context.
                    - **Do not** use your own outside knowledge. If a fact is true in the real world but missing from the Context, it is considered "Unsupported."
                    - If the Answer contains *any* information not found in the Context, `supported` must be False.

                3.  **Issue Identification (Populating the Fields):**
                    - **Unsupported Claims:** If the answer contains hallucinations or extra info, add an entry to `unsupported_claims`.
                    - *Format:* Key = The exact quote from the Answer; Value = Explanation of why it is missing from context.
                    - **Contradictions:** If the answer states the opposite of the context, add an entry to `contradictions`.
                    - *Format:* Key = The exact quote from the Answer; Value = The conflicting quote from the Context.
                    - **Has Issues:** Set `has_issues` to True if either unsupported claims or contradictions exist.

                **Output Requirement:**
                Produce a valid JSON object matching the `OutputStructure` schema.
                """
            ),
            (
                "human",
                "**Question**: {question}\n**Answer**: {answer}\n**context**: {context}"
            )]
        )

        
        verify_chain = prompt | self.llm.with_structured_output(OutputStructure)
        response = verify_chain.invoke({"question":question, "answer":answer, "context":context})
        print(f"Verification response: {response}")
        return response

if __name__ == "__main__":
    v = Verifier()
    question = "What is Backpropagation?",
    answer = "Backpropagation is a supervised learning algorithm used to train neural networks.",
    context = "Backpropagation is a supervised learning algorithm used to train neural networks..."
    
    response = v.verify(question, answer, context)
    print(response)