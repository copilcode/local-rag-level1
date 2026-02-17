import json
from typing import List, Dict, Any, Optional
from ..integrations.ollama_client import LocalLLMClient


class QueryOptimizer:
    def __init__(self, llm_client: LocalLLMClient):
        self.llm_client = llm_client

    def enhance_user_query(self, original_query: str, conversation_history: List[Dict[str, str]]) -> str:
        recent_context = "\n".join([f"{msg['role']}: {msg['content']}" for msg in conversation_history[-2:]])
        
        optimization_prompt = f"""Enhance the following query by incorporating relevant context from the conversation history.
        The enhanced query should:
        
        - Maintain the core intent and meaning of the original query
        - Expand and clarify the query to make it more specific and informative for document retrieval
        - Avoid introducing new topics or queries that deviate from the original intent
        - Focus on rephrasing and expanding the query, NOT answering it
        
        Return ONLY the enhanced query text, without any additional formatting or explanations.
        
        Conversation History:
        {recent_context}
        
        Original query: [{original_query}]
        
        Enhanced query: 
        """

        try:
            response = self.llm_client.generate_completion(
                messages=[{"role": "system", "content": optimization_prompt}],
                max_tokens=200,
                temperature=0.1
            )
            return response.strip()
        except Exception as e:
            print(f"Error enhancing query: {str(e)}")
            return original_query


class ConversationManager:
    def __init__(self, llm_client: LocalLLMClient, system_prompt: str):
        self.llm_client = llm_client
        self.system_prompt = system_prompt
        self.conversation_history: List[Dict[str, str]] = []
        self.query_optimizer: Optional[QueryOptimizer] = None

    def enable_query_optimization(self, enable: bool = True) -> None:
        if enable:
            self.query_optimizer = QueryOptimizer(self.llm_client)
        else:
            self.query_optimizer = None

    def add_user_message(self, content: str) -> None:
        self.conversation_history.append({"role": "user", "content": content})

    def add_assistant_message(self, content: str) -> None:
        self.conversation_history.append({"role": "assistant", "content": content})

    def process_user_input(self, user_query: str, retrieved_context: List[str]) -> str:
        enhanced_query = user_query
        
        if self.query_optimizer and len(self.conversation_history) > 0:
            enhanced_query = self.query_optimizer.enhance_user_query(user_query, self.conversation_history)
            print(f"🔍 Original Query: {user_query}")
            print(f"✨ Enhanced Query: {enhanced_query}")

        context_enhanced_message = user_query
        if retrieved_context:
            context_string = "\n".join(retrieved_context)
            print(f"📚 Retrieved Context:\n{context_string}")
            context_enhanced_message = f"{user_query}\n\nRelevant Context:\n{context_string}"
        else:
            print("❌ No relevant context found.")

        self.add_user_message(context_enhanced_message)

        message_sequence = [
            {"role": "system", "content": self.system_prompt},
            *self.conversation_history
        ]

        try:
            assistant_response = self.llm_client.generate_completion(
                messages=message_sequence,
                max_tokens=2000
            )
            
            self.add_assistant_message(assistant_response)
            return assistant_response
        except Exception as e:
            error_message = f"Error processing request: {str(e)}"
            self.add_assistant_message(error_message)
            return error_message

    def clear_conversation_history(self) -> None:
        self.conversation_history = []


class IntelligentRAGInterface:
    def __init__(self, llm_client: LocalLLMClient, retrieval_engine, system_message: str):
        self.retrieval_engine = retrieval_engine
        self.conversation_manager = ConversationManager(llm_client, system_message)

    def enable_smart_query_rewriting(self, enable: bool = True) -> None:
        self.conversation_manager.enable_query_optimization(enable)

    def chat_with_documents(self, user_input: str, max_context_items: int = 5) -> str:
        query_for_retrieval = user_input
        if self.conversation_manager.query_optimizer and len(self.conversation_manager.conversation_history) > 0:
            query_for_retrieval = self.conversation_manager.query_optimizer.enhance_user_query(
                user_input, self.conversation_manager.conversation_history
            )

        relevant_documents = self.retrieval_engine.retrieve_relevant_context(
            query_for_retrieval, max_context_items
        )

        return self.conversation_manager.process_user_input(user_input, relevant_documents)

    def reset_conversation(self) -> None:
        self.conversation_manager.clear_conversation_history()