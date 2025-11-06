from rank_bm25 import BM25Okapi
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from sentence_transformers import CrossEncoder
from typing import Dict, Any, List
import numpy as np
import json
import os


class HybridRetriever:
    def __init__(self, vectorstore, documents):
        self.vectorstore = vectorstore
        self.documents = documents

        # Create BM25 index for keyword search
        tokenized_docs = [doc.page_content.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)

    def hybrid_search(self, query: str, k: int = 5, alpha: float = 0.5):
        """
        Hybrid search combining semantic and keyword search
        alpha: weight for semantic search (1-alpha for BM25)
        """
        # 1. Semantic search (dense retrieval)
        semantic_results = self.vectorstore.similarity_search_with_score(query, k=k * 2)

        # 2. BM25 keyword search (sparse retrieval)
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)

        # Normalize scores
        semantic_scores = {
            doc.page_content: 1 / (1 + score) for doc, score in semantic_results
        }
        bm25_normalized = {
            self.documents[i].page_content: score / max(bm25_scores)
            for i, score in enumerate(bm25_scores)
        }

        # 3. Combine scores
        all_docs = set(semantic_scores.keys()) | set(bm25_normalized.keys())
        hybrid_scores = {}
        for doc_content in all_docs:
            sem_score = semantic_scores.get(doc_content, 0)
            bm25_score = bm25_normalized.get(doc_content, 0)
            hybrid_scores[doc_content] = alpha * sem_score + (1 - alpha) * bm25_score

        # 4. Return top k results
        sorted_results = sorted(
            hybrid_scores.items(), key=lambda x: x[1], reverse=True
        )[:k]
        return [doc for doc, score in sorted_results]


class ReRanker:
    def __init__(self):
        # Use a cross-encoder model for re-ranking
        self.model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def rerank(self, query: str, documents: list, top_k: int = 3):
        """
        Re-rank documents using cross-encoder
        """
        # Create query-document pairs
        pairs = [[query, doc.page_content] for doc in documents]

        # Score all pairs
        scores = self.model.predict(pairs)

        # Sort by score and return top k
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        return [doc for doc, score in scored_docs[:top_k]]


def format_results(documents: list) -> Dict[str, Any]:
    """Format search results for tool output"""
    return {
        "total_results": len(documents),
        "tips": [
            {
                "content": doc.page_content,
                "source": doc.metadata.get('source', 'unknown'),
                "relevance_score": "high"
            }
            for doc in documents
        ]
    }


def parse_subqueries(response_content: str) -> List[str]:
    """Parse sub-queries from LLM response"""
    try:
        # Try to parse as JSON
        if '[' in response_content and ']' in response_content:
            start = response_content.index('[')
            end = response_content.rindex(']') + 1
            json_str = response_content[start:end]
            return json.loads(json_str)
        else:
            # Fallback: split by newlines
            lines = [line.strip() for line in response_content.split('\n') if line.strip()]
            return [line.lstrip('- ').lstrip('1234567890. ') for line in lines if line]
    except Exception as e:
        print(f"Error parsing subqueries: {e}")
        return [response_content]  # Return original as single query


class QueryDecomposer:
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    def decompose_query(self, query: str):
        """
        Break complex query into simpler sub-queries
        """
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are a query decomposition expert. Break down complex energy-related 
            queries into 2-3 simpler sub-queries that can be answered independently.
            
            Return a JSON list of sub-queries.""",
                ),
                ("user", "{query}"),
            ]
        )

        messages = prompt.format_messages(query=query)
        response = self.llm.invoke(messages)
        # Parse sub-queries from response
        return parse_subqueries(response.content)

    def multi_step_search(self, query: str, vectorstore):
        """
        Perform multi-step retrieval
        """
        # 1. Decompose query
        sub_queries = self.decompose_query(query)

        # 2. Search for each sub-query
        all_results = []
        for sub_q in sub_queries:
            results = vectorstore.similarity_search(sub_q, k=2)
            all_results.extend(results)

        # 3. Deduplicate and return
        unique_results = list({doc.page_content: doc for doc in all_results}.values())
        return unique_results[:5]
