from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate


class RelevanceChecker():
    def __init__(self, model="llama3.2"):
        self.llm = ChatOllama(model=model, temperature=0)
        
    def check(self, question: str, retriver, k: int =3) -> str:
        
        top_doc = retriver.invoke(question)
        if not top_doc:
            return "NO_MATCH"
        
        document_content = "\n\n".join(doc.page_content for doc in top_doc[:k])
        print(document_content)
    
        prompt = ChatPromptTemplate.from_messages([(
                "system",
                """
                You are an AI relevance checker between a user's question and provided document content.
                **Instructions:**
                - Classify how well the document content addresses the user's question.
                - Respond with only one of the following labels: CAN_ANSWER, PARTIAL, NO_MATCH.
                - Do not include any additional text or explanation.
                **Labels:**
                1) "CAN_ANSWER": The passages contain enough explicit information to fully answer the question.
                2) "PARTIAL": The passages mention or discuss the question's topic but do not provide all the details needed for a complete answer.
                3) "NO_MATCH": The passages do not discuss or mention the question's topic at all.
                **Important:** If the passages mention or reference the topic or timeframe of the question in any way, even if incomplete, respond with "PARTIAL" instead of "NO_MATCH".
                **Respond ONLY with one of the following labels: CAN_ANSWER, PARTIAL, NO_MATCH**
                """
            ),
            (
                "human",
                "**Question:** {question}\n**Passages:** {document_content}"
            )]
        )

        relevance_chain = prompt | self.llm
        response = relevance_chain.invoke({"question":question, "document_content": document_content})
        print(f"Relevance checker response: {response.content}")
        return response.content
        