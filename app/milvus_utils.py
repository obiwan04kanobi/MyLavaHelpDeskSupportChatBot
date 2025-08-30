# app/milvus_utils.py
from pymilvus import MilvusClient, connections
from .config import get_settings
import random
import asyncio
import time
from typing import Any, List, Dict, Optional, Tuple
import logging
from functools import lru_cache
import threading
import re
import math
from collections import Counter, defaultdict

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

settings = get_settings()

class BM25Scorer:
    """
    BM25 (Best Matching 25) implementation for keyword-based scoring.
    This provides complementary search to semantic similarity.
    """
    
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1  # Term frequency saturation parameter
        self.b = b    # Length normalization parameter
        self.documents = []
        self.doc_frequencies = {}
        self.idf = {}
        self.doc_len = []
        self.avgdl = 0
        
    def build_index(self, documents: List[str]):
        """Build BM25 index from documents"""
        self.documents = documents
        self.doc_len = []
        self.doc_frequencies = []
        
        # Process each document
        for doc in documents:
            doc_terms = self._tokenize(doc)
            self.doc_len.append(len(doc_terms))
            
            # Count term frequencies in this document
            tf = Counter(doc_terms)
            self.doc_frequencies.append(tf)
        
        # Calculate average document length
        self.avgdl = sum(self.doc_len) / len(self.doc_len) if self.doc_len else 0
        
        # Calculate document frequencies for each term
        df = defaultdict(int)
        for tf in self.doc_frequencies:
            for term in tf.keys():
                df[term] += 1
        
        # Calculate IDF for each term
        N = len(documents)
        self.idf = {}
        for term, freq in df.items():
            self.idf[term] = math.log((N - freq + 0.5) / (freq + 0.5) + 1.0)
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization - can be enhanced with stemming/lemmatization"""
        if not text:
            return []
        # Convert to lowercase, remove punctuation, split on whitespace
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        return [term for term in text.split() if len(term) > 2]  # Filter short terms
    
    def score(self, query: str, doc_idx: int) -> float:
        """Calculate BM25 score for a query against a specific document"""
        if doc_idx >= len(self.doc_frequencies):
            return 0.0
            
        query_terms = self._tokenize(query)
        score = 0.0
        
        tf = self.doc_frequencies[doc_idx]
        doc_len = self.doc_len[doc_idx]
        
        for term in query_terms:
            if term in tf:
                term_freq = tf[term]
                idf = self.idf.get(term, 0)
                
                # BM25 formula
                numerator = term_freq * (self.k1 + 1)
                denominator = term_freq + self.k1 * (1 - self.b + self.b * (doc_len / self.avgdl))
                score += idf * (numerator / denominator)
        
        return score
    
    def search(self, query: str, limit: int = 10) -> List[Tuple[int, float]]:
        """Search and return document indices with BM25 scores"""
        scores = []
        for i in range(len(self.documents)):
            score = self.score(query, i)
            if score > 0:  # Only include documents with positive scores
                scores.append((i, score))
        
        # Sort by score (descending) and return top results
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:limit]

class OptimizedMilvusClient:
    """Optimized Milvus client with connection pooling and caching"""
    
    def __init__(self):
        self.client = None
        self.collection = None
        self._lock = threading.Lock()
        self._connection_pool = []
        self._max_connections = 5
        self.bm25_index = None
        self._documents_cache = []
        self._last_index_update = 0
        self._initialize_client()
        
    def _initialize_client(self):
        """Initialize Milvus client with optimizations"""
        try:
            # Use connection pooling for better performance
            self.client = MilvusClient(
                uri=settings.milvus_uri,
                # Add connection pool settings
                pool_size=self._max_connections,
                # Enable connection reuse
                enable_mmap=True,  # Memory mapping for faster I/O
            )
            
            # Create index if not exists for faster search
            self._ensure_index_exists()
            
            # Initialize BM25 index
            self._update_bm25_index()
            
            logger.info("Milvus client initialized successfully with optimizations and BM25 index")
            
        except Exception as e:
            logger.error(f"Failed to initialize Milvus client: {e}")
            raise
    
    def _ensure_index_exists(self):
        """Ensure proper index exists for fast vector search"""
        try:
            indexes = self.client.list_indexes(
                collection_name=settings.milvus_collection_name
            )

            if not indexes:
                index_params = {
                    "metric_type": "COSINE",
                    "index_type": "IVF_FLAT",
                    "params": {"nlist": 1024}
                }
                self.client.create_index(
                    collection_name=settings.milvus_collection_name,
                    field_name="embedding",
                    index_name="embedding_index",
                    index_params=index_params
                )
                logger.info("Created optimized index for faster searches")
        except Exception as e:
            logger.warning(f"Index creation failed or already exists: {e}")

    def _update_bm25_index(self):
        """Update BM25 index with current documents from Milvus"""
        try:
            # Check if we need to update (every 5 minutes or if not initialized)
            current_time = time.time()
            if (self.bm25_index is not None and 
                current_time - self._last_index_update < 300):  # 5 minutes
                return
            
            logger.info("Updating BM25 index...")
            
            # Fetch all documents for BM25 indexing
            query_results = self.client.query(
                collection_name=settings.milvus_collection_name,
                filter="",  # Get all documents
                output_fields=["issue_text", "resolution_text"],
                limit=10000  # Reasonable limit
            )
            
            if query_results:
                # Combine issue and resolution text for BM25 indexing
                documents = []
                self._documents_cache = []
                
                for result in query_results:
                    issue_text = result.get('issue_text', '')
                    resolution_text = result.get('resolution_text', '')
                    combined_text = f"{issue_text} {resolution_text}"
                    documents.append(combined_text)
                    self._documents_cache.append({
                        'issue_text': issue_text,
                        'resolution_text': resolution_text
                    })
                
                # Build BM25 index
                self.bm25_index = BM25Scorer()
                self.bm25_index.build_index(documents)
                self._last_index_update = current_time
                
                logger.info(f"BM25 index updated with {len(documents)} documents")
            else:
                logger.warning("No documents found for BM25 indexing")
                
        except Exception as e:
            logger.error(f"Failed to update BM25 index: {e}")
    
    def get_client(self):
        """Get client with connection management"""
        if not self.client:
            with self._lock:
                if not self.client:
                    self._initialize_client()
        return self.client

# Global optimized client instance
_milvus_client = OptimizedMilvusClient()

# Cache for recent queries to avoid repeated searches
@lru_cache(maxsize=100)
def _cached_search_key(query_str: str, limit: int, search_type: str = "hybrid") -> str:
    """Generate cache key for search results"""
    return f"{hash(query_str)}_{limit}_{search_type}"

# In-memory cache for recent searches
_search_cache = {}
_cache_ttl = 300  # 5 minutes TTL

def _get_cached_result(cache_key: str) -> Optional[List[Dict]]:
    """Get cached search result if available and not expired"""
    if cache_key in _search_cache:
        result, timestamp = _search_cache[cache_key]
        if time.time() - timestamp < _cache_ttl:
            return result
        else:
            # Remove expired cache entry
            del _search_cache[cache_key]
    return None

def _cache_result(cache_key: str, result: List[Dict]):
    """Cache search result with timestamp"""
    _search_cache[cache_key] = (result, time.time())
    
    # Cleanup old cache entries if cache gets too large
    if len(_search_cache) > 200:
        # Remove oldest 50 entries
        sorted_items = sorted(_search_cache.items(), key=lambda x: x[1][1])
        for key, _ in sorted_items[:50]:
            del _search_cache[key]

def keyword_search(
    query_text: str,
    limit: int = 10,
    min_score: float = 0.1
) -> List[Dict[str, Any]]:
    """
    Perform BM25-based keyword search.
    
    Args:
        query_text: Search query
        limit: Maximum number of results
        min_score: Minimum BM25 score threshold
    
    Returns:
        List of results with BM25 scores
    """
    try:
        client = _milvus_client.get_client()
        
        # Ensure BM25 index is up to date
        _milvus_client._update_bm25_index()
        
        if not _milvus_client.bm25_index:
            logger.warning("BM25 index not available")
            return []
        
        # Perform BM25 search
        bm25_results = _milvus_client.bm25_index.search(query_text, limit * 2)
        
        results = []
        for doc_idx, bm25_score in bm25_results:
            if bm25_score >= min_score and doc_idx < len(_milvus_client._documents_cache):
                doc_data = _milvus_client._documents_cache[doc_idx]
                results.append({
                    "issue_text": doc_data['issue_text'],
                    "resolution_text": doc_data['resolution_text'],
                    "relevance": bm25_score,
                    "search_type": "keyword"
                })
        
        return results[:limit]
        
    except Exception as e:
        logger.error(f"Error in keyword search: {e}")
        return []

def hybrid_search(
    query_text: str,
    query_embedding: List[float],
    limit: int = 5,
    semantic_weight: float = 0.6,
    keyword_weight: float = 0.4,
    semantic_threshold: float = 0.7,
    keyword_threshold: float = 0.1
) -> List[Dict[str, Any]]:
    """
    Perform hybrid search combining semantic and keyword search.
    
    Args:
        query_text: Text query for keyword search
        query_embedding: Vector embedding for semantic search
        limit: Maximum number of results
        semantic_weight: Weight for semantic search scores (0-1)
        keyword_weight: Weight for keyword search scores (0-1)
        semantic_threshold: Minimum similarity threshold for semantic search
        keyword_threshold: Minimum BM25 score threshold for keyword search
    
    Returns:
        List of merged and ranked results
    """
    try:
        start_time = time.time()
        
        # Check cache first
        cache_key = _cached_search_key(query_text, limit, "hybrid")
        cached_result = _get_cached_result(cache_key)
        if cached_result:
            logger.info(f"Cache hit for hybrid search, returning {len(cached_result)} results.")
            return cached_result
        
        # Perform semantic search
        semantic_results = search_similar_issues(
            query_embedding=query_embedding,
            limit=limit * 2,
            similarity_threshold=semantic_threshold,
            query_text=None  # Don't use cache for this internal call
        )
        
        # Perform keyword search
        keyword_results = keyword_search(
            query_text=query_text,
            limit=limit * 2,
            min_score=keyword_threshold
        )
        
        # Normalize scores to [0, 1] range for fair combination
        if semantic_results:
            max_semantic_score = max(r['relevance'] for r in semantic_results)
            min_semantic_score = min(r['relevance'] for r in semantic_results)
            semantic_range = max_semantic_score - min_semantic_score
            
            if semantic_range > 0:
                for result in semantic_results:
                    result['normalized_semantic_score'] = (
                        (result['relevance'] - min_semantic_score) / semantic_range
                    )
            else:
                for result in semantic_results:
                    result['normalized_semantic_score'] = 1.0
        
        if keyword_results:
            max_keyword_score = max(r['relevance'] for r in keyword_results)
            min_keyword_score = min(r['relevance'] for r in keyword_results)
            keyword_range = max_keyword_score - min_keyword_score
            
            if keyword_range > 0:
                for result in keyword_results:
                    result['normalized_keyword_score'] = (
                        (result['relevance'] - min_keyword_score) / keyword_range
                    )
            else:
                for result in keyword_results:
                    result['normalized_keyword_score'] = 1.0
        
        # Merge results by issue text (avoid duplicates)
        merged_results = {}
        
        # Add semantic results
        for result in semantic_results:
            key = result['issue_text']
            merged_results[key] = {
                **result,
                'semantic_score': result['normalized_semantic_score'],
                'keyword_score': 0.0,
                'search_type': 'semantic'
            }
        
        # Add or merge keyword results
        for result in keyword_results:
            key = result['issue_text']
            if key in merged_results:
                # Update existing result with keyword score
                merged_results[key]['keyword_score'] = result['normalized_keyword_score']
                merged_results[key]['search_type'] = 'hybrid'
            else:
                # Add new keyword-only result
                merged_results[key] = {
                    **result,
                    'semantic_score': 0.0,
                    'keyword_score': result['normalized_keyword_score'],
                    'search_type': 'keyword'
                }
        
        # Calculate hybrid scores and sort
        final_results = []
        for result in merged_results.values():
            hybrid_score = (
                result['semantic_score'] * semantic_weight + 
                result['keyword_score'] * keyword_weight
            )
            
            final_results.append({
                'issue_text': result['issue_text'],
                'resolution_text': result['resolution_text'],
                'relevance': hybrid_score,
                'semantic_score': result['semantic_score'],
                'keyword_score': result['keyword_score'],
                'search_type': result['search_type']
            })
        
        # Sort by hybrid score and return top results
        final_results.sort(key=lambda x: x['relevance'], reverse=True)
        final_results = final_results[:limit]
        
        # Cache the results
        _cache_result(cache_key, final_results)
        
        response_time = (time.time() - start_time) * 1000
        logger.info(
            f"Hybrid search completed in {response_time:.2f}ms, "
            f"found {len(final_results)} results "
            f"({len(semantic_results)} semantic, {len(keyword_results)} keyword)"
        )
        
        return final_results
        
    except Exception as e:
        logger.error(f"Error in hybrid search: {e}")
        return []

def search_similar_issues(
    query_embedding: List[float], 
    limit: int = 3,
    similarity_threshold: float = 0.7,
    query_text: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Optimized search for similar issues, returning structured data.
    """
    start_time = time.time()
    
    # Cache logic
    cache_key = None
    if query_text:
        cache_key = _cached_search_key(query_text, limit, "semantic")
        cached_result = _get_cached_result(cache_key)
        if cached_result:
            logger.info(f"Cache hit for semantic search, returning {len(cached_result)} results.")
            return cached_result
    
    try:
        client = _milvus_client.get_client()
        search_params = {
            "metric_type": "COSINE",
            "params": {"nprobe": 16}
        }
        
        search_results = client.search(
            collection_name=settings.milvus_collection_name,
            data=[query_embedding],
            limit=limit * 2,
            output_fields=["issue_text", "resolution_text"],
            search_params=search_params
        )
        
        final_results = []
        if search_results and search_results[0]:
            
            # Add logging to see raw scores before filtering
            unfiltered_hits = []
            for hit in search_results[0]:
                similarity_score = 1.0 - hit.get('distance', 1.0)
                entity = hit.get('entity', {})
                unfiltered_hits.append({
                    "score": similarity_score,
                    "issue": entity.get('issue_text', '')[:100] + "..."
                })
            
            logger.info(f"Top raw semantic search results (before filtering): {unfiltered_hits}")

            filtered_hits = []
            for hit in search_results[0]:
                similarity_score = 1.0 - hit.get('distance', 1.0)
                if similarity_score >= similarity_threshold:
                    filtered_hits.append((hit, similarity_score))

            filtered_hits.sort(key=lambda x: x[1], reverse=True)
            
            for hit, score in filtered_hits[:limit]:
                entity = hit.get('entity', {})
                final_results.append({
                    "issue_text": entity.get('issue_text', 'N/A'),
                    "resolution_text": entity.get('resolution_text', 'N/A'),
                    "relevance": score,
                    "search_type": "semantic"
                })
        
        if query_text and cache_key:
            _cache_result(cache_key, final_results)
        
        response_time = (time.time() - start_time) * 1000
        logger.info(f"Semantic search completed in {response_time:.2f}ms, found {len(final_results)} results after filtering at threshold >={similarity_threshold}.")
        
        return final_results
        
    except Exception as e:
        logger.error(f"Error searching Milvus: {e}")
        return []

async def async_hybrid_search(
    query_text: str,
    query_embedding: List[float],
    limit: int = 5,
    semantic_weight: float = 0.6,
    keyword_weight: float = 0.4,
    semantic_threshold: float = 0.7,
    keyword_threshold: float = 0.1
) -> List[Dict[str, Any]]:
    """
    Async wrapper for hybrid search.
    """
    loop = asyncio.get_event_loop()
    
    return await loop.run_in_executor(
        None,
        hybrid_search,
        query_text,
        query_embedding,
        limit,
        semantic_weight,
        keyword_weight,
        semantic_threshold,
        keyword_threshold
    )

async def async_search_similar_issues(
    query_embedding: List[float], 
    limit: int = 3,
    similarity_threshold: float = 0.7,
    query_text: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Async wrapper for the synchronous search function.
    Runs the blocking search operation in a separate thread to avoid blocking the event loop.
    """
    loop = asyncio.get_event_loop()
    
    # Use run_in_executor to properly run the sync function in a background thread
    return await loop.run_in_executor(
        None,  # Use the default thread pool executor
        search_similar_issues,
        query_embedding,
        limit,
        similarity_threshold,
        query_text
    )

def add_new_solution(
    query: str, 
    resolution: str, 
    embedding: List[float],
    metadata: Optional[Dict] = None
) -> bool:
    """
    Optimized method to add a new resolved query to Milvus.
    """
    try:
        client = _milvus_client.get_client()
        
        # Generate unique ID
        new_id = random.randint(1000000, 9999999)
        
        # Prepare data with optional metadata
        new_data = {
            "id": new_id,
            "issue_text": query,
            "resolution_text": resolution,
            "embedding": embedding
        }
        
        # Add metadata if provided
        if metadata:
            new_data.update(metadata)
        
        # Insert data
        result = client.insert(
            collection_name=settings.milvus_collection_name, 
            data=[new_data]
        )
        
        # Flush to ensure data persistence
        client.flush(collection_name=settings.milvus_collection_name)
        
        logger.info(f"Successfully inserted new solution with ID: {new_id}")
        
        # Invalidate caches and update BM25 index
        _invalidate_cache_for_new_data(query)
        _milvus_client._last_index_update = 0  # Force BM25 index update
        
        return True
        
    except Exception as e:
        logger.error(f"Error inserting new solution into Milvus: {e}")
        return False

def add_solutions_batch(
    solutions: List[Dict],
    batch_size: int = 100
) -> bool:
    """
    Optimized batch insertion with chunking for large datasets.
    """
    if not solutions:
        logger.info("No new solutions to add.")
        return True
    
    try:
        client = _milvus_client.get_client()
        total_inserted = 0
        
        # Process in smaller batches for better performance
        for i in range(0, len(solutions), batch_size):
            batch = solutions[i:i + batch_size]
            
            result = client.insert(
                collection_name=settings.milvus_collection_name,
                data=batch
            )
            
            batch_count = result.get('insert_count', len(batch))
            total_inserted += batch_count
            
            logger.info(f"Batch {i//batch_size + 1}: Inserted {batch_count} records")
        
        # Flush once after all batches
        client.flush(collection_name=settings.milvus_collection_name)
        
        logger.info(f"Successfully inserted total of {total_inserted} solutions into Milvus.")
        
        # Clear cache and force BM25 index update since we have new data
        _search_cache.clear()
        _milvus_client._last_index_update = 0
        
        return True
        
    except Exception as e:
        logger.error(f"Error inserting batch into Milvus: {e}")
        return False

def _invalidate_cache_for_new_data(query: str):
    """Invalidate cache entries that might be affected by new data"""
    # Simple approach: clear cache entries with similar query text
    keys_to_remove = []
    for key in _search_cache.keys():
        # This is a simplified cache invalidation
        # In production, you might want more sophisticated invalidation logic
        if len(keys_to_remove) < 10:  # Limit cache invalidation
            keys_to_remove.append(key)
    
    for key in keys_to_remove:
        if key in _search_cache:
            del _search_cache[key]

def get_collection_stats() -> Dict:
    """Get collection statistics for monitoring"""
    try:
        client = _milvus_client.get_client()
        
        stats = client.get_collection_stats(collection_name=settings.milvus_collection_name)
        
        return {
            "total_records": stats.get("row_count", 0),
            "cache_size": len(_search_cache),
            "bm25_documents": len(_milvus_client._documents_cache) if _milvus_client._documents_cache else 0,
            "last_bm25_update": _milvus_client._last_index_update,
            "cache_hit_ratio": "Not implemented",
            "collection_loaded": True
        }
        
    except Exception as e:
        logger.error(f"Error getting collection stats: {e}")
        return {"error": str(e)}

def health_check() -> Dict:
    """Health check for Milvus connection"""
    try:
        client = _milvus_client.get_client()
        
        # Simple connectivity test
        collections = client.list_collections()
        
        return {
            "status": "healthy",
            "collections_count": len(collections),
            "target_collection_exists": settings.milvus_collection_name in collections,
            "cache_entries": len(_search_cache),
            "bm25_index_ready": _milvus_client.bm25_index is not None,
            "bm25_documents": len(_milvus_client._documents_cache) if _milvus_client._documents_cache else 0
        }
        
    except Exception as e:
        logger.error(f"Milvus health check failed: {e}")
        return {
            "status": "unhealthy",
            "error": str(e)
        }

# Cleanup function to be called on app shutdown
def cleanup():
    """Clean up resources"""
    global _search_cache, _milvus_client
    
    _search_cache.clear()
    
    if _milvus_client and _milvus_client.client:
        try:
            _milvus_client.client.close()
        except:
            pass
        
    logger.info("Milvus utils cleanup completed")