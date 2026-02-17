import torch
import ollama
import json
import os
from typing import List, Optional, Tuple


class EmbeddingGenerator:
    def __init__(self, model_name: str = 'qwen3-embedding'):
        self.model_name = model_name

    def create_single_embedding(self, text: str) -> List[float]:
        try:
            response = ollama.embeddings(model=self.model_name, prompt=text)
            return response["embedding"]
        except Exception as e:
            print(f"Error generating embedding: {str(e)}")
            return []

    def create_batch_embeddings(self, text_list: List[str]) -> List[List[float]]:
        embeddings = []
        for text in text_list:
            embedding = self.create_single_embedding(text)
            if embedding:
                embeddings.append(embedding)
        return embeddings


class VectorDatabase:
    def __init__(self, embedding_generator: EmbeddingGenerator):
        self.embedding_generator = embedding_generator
        self.document_embeddings = torch.tensor([])
        self.document_contents = []

    def load_embeddings_from_cache(self, cache_file_path: str) -> bool:
        if os.path.exists(cache_file_path):
            try:
                with open(cache_file_path, "r", encoding="utf-8") as file:
                    cached_embeddings = json.load(file)
                    self.document_embeddings = torch.tensor(cached_embeddings)
                    return True
            except json.JSONDecodeError:
                print(f"Invalid JSON format in cache file '{cache_file_path}'")
        return False

    def save_embeddings_to_cache(self, cache_file_path: str) -> None:
        try:
            with open(cache_file_path, "w", encoding="utf-8") as file:
                json.dump(self.document_embeddings.tolist(), file)
            print(f"Embeddings cached to '{cache_file_path}'")
        except Exception as e:
            print(f"Error saving embeddings cache: {str(e)}")

    def build_vector_index(self, documents: List[str], cache_file_path: str) -> None:
        self.document_contents = documents

        if self.load_embeddings_from_cache(cache_file_path):
            print(f"Loaded embeddings from cache '{cache_file_path}'")
        else:
            print("Generating new embeddings...")
            embeddings = self.embedding_generator.create_batch_embeddings(documents)
            self.document_embeddings = torch.tensor(embeddings)
            self.save_embeddings_to_cache(cache_file_path)

    def find_similar_documents(self, query: str, top_k: int = 5) -> List[str]:
        if self.document_embeddings.nelement() == 0:
            return []

        try:
            query_embedding = self.embedding_generator.create_single_embedding(query)
            if not query_embedding:
                return []

            query_tensor = torch.tensor(query_embedding).unsqueeze(0)
            similarity_scores = torch.cosine_similarity(query_tensor, self.document_embeddings)
            
            top_k = min(top_k, len(similarity_scores))
            top_indices = torch.topk(similarity_scores, k=top_k)[1].tolist()
            
            return [self.document_contents[idx].strip() for idx in top_indices]
        except Exception as e:
            print(f"Error finding similar documents: {str(e)}")
            return []


class SemanticSearchEngine:
    def __init__(self, embedding_model: str = 'qwen3-embedding'):
        self.embedding_generator = EmbeddingGenerator(embedding_model)
        self.vector_db = VectorDatabase(self.embedding_generator)

    def initialize_from_knowledge_base(self, knowledge_base_path: str, cache_path: str) -> None:
        if not os.path.exists(knowledge_base_path):
            print(f"Knowledge base file '{knowledge_base_path}' not found")
            return

        with open(knowledge_base_path, "r", encoding='utf-8') as kb_file:
            documents = kb_file.readlines()
        
        self.vector_db.build_vector_index(documents, cache_path)
        print(f"Semantic search engine initialized with {len(documents)} documents")

    def retrieve_relevant_context(self, query: str, max_results: int = 5) -> List[str]:
        return self.vector_db.find_similar_documents(query, max_results)