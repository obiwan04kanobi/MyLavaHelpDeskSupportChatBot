# app/langchain_utils.py
from langchain_milvus import Milvus
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import RedisChatMessageHistory
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from .milvus_utils import async_search_similar_issues 
import openai
import redis.asyncio as redis
from typing import Dict, Any, List, Tuple
from .config import get_settings
from openai import AsyncOpenAI
import httpx
import asyncio
import re
import json
import traceback
from .milvus_utils import async_hybrid_search
from .rate_limiter import rate_limiter, RateLimitedOpenAIClient
from .local_models import model_manager

# --- Initialize models and settings once ---
settings = get_settings()

embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model_name)

# Define connection limits for an httpx client.
limits = httpx.Limits(
    max_connections=5,
    max_keepalive_connections=5
)

# Create a single, configured AsyncOpenAI client instance.
openai_client = AsyncOpenAI(
    api_key=settings.openai_api_key,
    http_client=httpx.AsyncClient(limits=limits)
)

# Create the rate-limited client wrapper
rate_limited_client = RateLimitedOpenAIClient(openai_client, rate_limiter)

# Initialize the LangChain LLM
llm = ChatOpenAI(
    model="gpt-4.1-nano",
    max_retries=1,
    client=rate_limited_client,
    openai_api_key=settings.openai_api_key
)

# --- IMPROVED: Context-aware system prompt ---
system_prompt = """
You are a helpful Mylava support assistant. Mylava is a business platform with both a mobile app and web portal used by sales executives, distributors, and retailers.

**Core Principles:**
- Only reference previous conversation when there actually was previous relevant discussion
- If this is the first question or a new topic, treat it fresh - don't assume prior context
- Never start with "Building on..." unless you actually have relevant previous context
- Be natural and direct in your responses

**Conversation Context Rules:**
- Check if there's genuine previous context before referencing it
- If user says "yes/no", only relate it to immediate previous question if contextually clear
- Don't fabricate or assume previous discussions that didn't happen

**Platform Guidelines:**
- Ask for platform (app/web) only when the process actually differs
- Remember platform choice once established in the conversation

**Here is some important internal information:**
# - DM: Distribution Manager
# - DSE: Distributor Sales Executive  
# - ZM: Zonal Manager
# - DBR: Distributor Branch Representative

**Contact Information:**
- Mylava Help Desk: 01204637477
- Email: mylavahelpdesk@lavainternational.in

Context: {context}
"""

# --- Updated Custom Retriever Class ---
class CustomMilvusRetriever(BaseRetriever):
    """A custom retriever that uses our optimized hybrid search logic."""
    k: int = 3
    similarity_threshold: float = 0.6
    use_hybrid: bool = True  # New parameter to enable/disable hybrid search
    semantic_weight: float = 0.6  # Weight for semantic search
    keyword_weight: float = 0.4   # Weight for keyword search
    keyword_threshold: float = 0.1  # Minimum BM25 score threshold

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> List[Document]:
        raise NotImplementedError("CustomMilvusRetriever does not support synchronous retrieval.")

    async def _aget_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> List[Document]:
        """Asynchronously get relevant documents using hybrid search."""
        
        # 1. Embed the user's query into a vector
        query_embedding = embeddings.embed_query(query)
        
        # 2. Choose search method based on use_hybrid flag
        if self.use_hybrid:
            # Use hybrid search combining semantic and keyword search
            search_results = await async_hybrid_search(
                query_text=query,
                query_embedding=query_embedding,
                limit=self.k,
                semantic_weight=self.semantic_weight,
                keyword_weight=self.keyword_weight,
                semantic_threshold=self.similarity_threshold,
                keyword_threshold=self.keyword_threshold
            )
        else:
            # Fallback to semantic-only search
            search_results = await async_search_similar_issues(
                query_embedding=query_embedding,
                limit=self.k,
                similarity_threshold=self.similarity_threshold,
                query_text=query
            )
        
        # 3. Convert the structured results into LangChain Document objects
        documents = []
        for result in search_results:
            # Enhanced page content with search type information
            search_type = result.get('search_type', 'unknown')
            page_content = f"Issue: {result.get('issue_text')}\nResolution: {result.get('resolution_text')}"
            
            metadata = {
                "source": "milvus",
                "relevance": result.get('relevance'),
                "search_type": search_type
            }
            
            # Add additional metadata for hybrid search results
            if search_type == 'hybrid':
                metadata.update({
                    "semantic_score": result.get('semantic_score', 0.0),
                    "keyword_score": result.get('keyword_score', 0.0)
                })
            
            documents.append(Document(page_content=page_content, metadata=metadata))
            
        return documents

# --- Create prompt ---
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

# --- Initialize the Milvus vector store as a LangChain retriever ---
retriever = CustomMilvusRetriever(
    k=3, 
    similarity_threshold=0.6,
    use_hybrid=True,  # Enable hybrid search
    semantic_weight=0.6,
    keyword_weight=0.4,
    keyword_threshold=0.1
)

# --- New configuration function ---
def configure_retriever(
    k: int = 3,
    similarity_threshold: float = 0.6,
    use_hybrid: bool = True,
    semantic_weight: float = 0.6,
    keyword_weight: float = 0.4,
    keyword_threshold: float = 0.1
):
    """Configure the global retriever with new parameters."""
    global retriever
    retriever = CustomMilvusRetriever(
        k=k,
        similarity_threshold=similarity_threshold,
        use_hybrid=use_hybrid,
        semantic_weight=semantic_weight,
        keyword_weight=keyword_weight,
        keyword_threshold=keyword_threshold
    )

# Create document chain
def create_enhanced_document_chain(llm, prompt):
    """Create a document chain that can handle both regular context and web search context"""
    return create_stuff_documents_chain(llm, prompt)

document_chain = create_enhanced_document_chain(llm, prompt)

# --- Enhanced Web Search Function ---
async def web_search_mylava(query: str) -> str:
    """Perform web search specifically for Mylava-related queries"""
    try:
        enhanced_query = f"Mylava app Lava International Ltd {query}"
        
        response = await rate_limited_client.chat.completions.create(
            model="gpt-4.1-nano",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that searches for information about the Mylava app and Lava International Ltd business processes. Provide specific, actionable information."},
                {"role": "user", "content": f"Search for information about: {enhanced_query}"}
            ],
            max_completion_tokens=500
        )
        
        return response.choices[0].message.content.strip()
        
    except Exception as e:
        print(f"Web search failed: {e}")
        return "Unable to fetch additional information at the moment."

# --- Create retrieval chain ---
retrieval_chain = create_retrieval_chain(retriever, document_chain)

# --- Redis connection for message history ---
def get_redis_client():
    """Get Redis client for message history storage"""
    return redis.Redis(
        host=settings.redis_host,
        port=settings.redis_port,
        db=settings.redis_db,
        password=settings.redis_password if settings.redis_password else None,
        decode_responses=True
    )

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """Creates or retrieves a Redis-backed message history for a given session ID."""
    if settings.redis_password:
        redis_url = f"redis://:{settings.redis_password}@{settings.redis_host}:{settings.redis_port}/{settings.redis_db}"
    else:
        redis_url = f"redis://{settings.redis_host}:{settings.redis_port}/{settings.redis_db}"
    
    return RedisChatMessageHistory(
        session_id=session_id,
        url=redis_url,
        key_prefix="mylava_chat:",
        ttl=settings.session_ttl
    )

# --- Create conversational chain ---
conversational_chain = RunnableWithMessageHistory(
    retrieval_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer"
)

def safe_language_detection(query: str) -> tuple[bool, str, str]:
    """
    Safely detect language with fallback handling.
    Returns: (is_indian_language, language_name, language_code)
    """
    try:
        # First attempt: Use the model manager
        detection_result = model_manager.detect_language(query)
        
        if detection_result is not None:
            language_name, language_code = detection_result
            return True, language_name, language_code
        
        # If detection_result is None, check if it's English or unsupported
        try:
            outputs = model_manager.lid_model.batch_predict([query], batch_size=1)
            detected_code = outputs[0][1]
            
            if detected_code == 'eng_Latn':
                return False, "English", "eng_Latn"
            else:
                # Unsupported language
                return False, "Unsupported", detected_code
                
        except Exception as inner_e:
            print(f"Error in batch_predict: {inner_e}")
            # Final fallback - assume English
            return False, "English", "eng_Latn"
            
    except Exception as e:
        print(f"Complete language detection failure: {e}")
        # Ultimate fallback - assume English
        return False, "English", "eng_Latn"

# --- IMPROVED: Platform detection with conversation context ---
def detect_platform_specific_content(context_docs: List[Document]) -> Dict[str, Any]:
    """Enhanced platform detection that considers conversation context."""
    if not context_docs:
        return {"is_platform_specific": False}
    
    combined_content = " ".join([doc.page_content.lower() for doc in context_docs])
    
    # Only detect if explicitly mentioned as platform-exclusive
    app_only = any(phrase in combined_content for phrase in [
        "app only", "mobile only", "android only", "phone only"
    ])
    web_only = any(phrase in combined_content for phrase in [
        "web only", "portal only", "website only", "browser only"
    ])
    
    if app_only:
        return {"is_platform_specific": True, "platform": "app"}
    elif web_only:
        return {"is_platform_specific": True, "platform": "web"}
    else:
        return {"is_platform_specific": False}

# --- IMPROVED: Session State Management with conversation context ---
async def get_user_platform_preference(session_id: str) -> str:
    """Get user's platform preference from session history"""
    try:
        redis_client = get_redis_client()
        platform = await redis_client.get(f"mylava_chat:{session_id}:platform")
        await redis_client.aclose()
        return platform if platform else None
    except Exception as e:
        print(f"Error getting platform preference: {e}")
        return None

async def set_user_platform_preference(session_id: str, platform: str):
    """Set user's platform preference in session"""
    try:
        redis_client = get_redis_client()
        await redis_client.set(f"mylava_chat:{session_id}:platform", platform, ex=settings.session_ttl)
        await redis_client.aclose()
    except Exception as e:
        print(f"Error setting platform preference: {e}")

# --- IMPROVED: Context-aware conversation analysis ---
async def analyze_conversation_context(chat_history: List, current_query: str) -> Dict[str, Any]:
    """Analyze conversation context to understand user intent and provide continuity."""
    context = {
        "has_previous_context": len(chat_history) > 0,
        "platform_established": None,
        "topic_continuation": False,
        "simple_response": False,
        "last_assistant_message": None,
        "conversation_length": len(chat_history)  # Add this
    }
    
    if not chat_history or len(chat_history) == 0:  # Explicit check
        return context
    
    # Only analyze if there are actually previous messages
    if len(chat_history) >= 2:  # At least one exchange
        # Get last assistant message for context
        for msg in reversed(chat_history):
            if isinstance(msg, AIMessage):
                context["last_assistant_message"] = msg.content
                break
    
    # Check if user is responding to a question/offer
    last_msg = context["last_assistant_message"]
    current_lower = current_query.lower().strip()
    
    if last_msg:
        # Simple yes/no responses
        if current_lower in ["yes", "yeah", "yep", "sure", "ok", "okay", "y"]:
            context["simple_response"] = "yes"
        elif current_lower in ["no", "nope", "nah", "n"]:
            context["simple_response"] = "no"
        
        # Platform preference from history
        if any(word in last_msg.lower() for word in ["app", "portal", "platform", "using"]):
            if "app" in current_lower or "mobile" in current_lower or "android" in current_lower:
                context["platform_established"] = "app"
            elif "web" in current_lower or "portal" in current_lower or "website" in current_lower:
                context["platform_established"] = "web"
    
    # Check for topic continuation
    recent_topics = []
    for msg in chat_history[-4:]:  # Last 4 messages
        if isinstance(msg, HumanMessage):
            recent_topics.append(msg.content.lower())
    
    if recent_topics:
        # Check if current query relates to recent topics
        for topic in recent_topics:
            if any(word in current_query.lower() for word in topic.split() if len(word) > 3):
                context["topic_continuation"] = True
                break
    
    return context

def generate_platform_question() -> str:
    """Generate platform clarification question"""
    return """Perfect! I can walk you through the secondary process. Are you using:

1. **Mylava Mobile App** (Android)
2. **Mylava Web Portal** (Website)

Let me know which one so I can give you the exact steps!"""

# --- IMPROVED: Intent Classification with conversation context ---
async def classify_intent_with_context(query: str, conversation_context: Dict[str, Any]) -> str:
    """
    Enhanced intent classification with better guardrails for Mylava-related content.
    """
    # Handle simple responses first
    if conversation_context.get("simple_response") == "yes":
        return "continuation_yes"
    elif conversation_context.get("simple_response") == "no":
        return "continuation_no"
    
    # Enhanced intent classification with specific examples
    intent_prompt = f"""
    Classify the user query into ONE category. Be very specific about what constitutes Mylava-related vs not related.

    Query: "{query}"
    
    **MYLAVA_RELATED includes:**
    - Any mobile app issues: "app crashing", "otp not coming", "app won't open", "login issues"
    - Location/GPS problems: "location not detecting", "500 meters error", "distance not capturing"
    - Business processes: "secondary", "invoice", "reports", "distributor", "retailer", "sales"
    - Technical app features: "selfie capture", "camera not working", "data sync", "offline mode"
    - User management: "password reset", "user creation", "profile update", "GSTIN change"
    - Platform issues: "web portal", "website not loading", "browser problems"

    **NOT_MYLAVA_RELATED includes:**
    - General finance/banking: "stock market", "mutual funds", "personal loans"
    - Programming/coding: "python code", "API development", "database queries"
    - News/politics: "election results", "government policies", "current events"
    - Weather: "today's weather", "rain forecast", "temperature"
    - Entertainment: "movies", "celebrity news", "sports scores"
    - General knowledge: "what is AI", "history of India", "math problems"

    Categories: "mylava_related", "contact_request", "greeting", "platform_choice", "not_mylava_related"

    Respond with only the category name.
    """
    
    try:
        response = await rate_limited_client.chat.completions.create(
            model="gpt-4.1-nano",
            messages=[{"role": "user", "content": intent_prompt}],
            max_completion_tokens=15
        )
        intent = response.choices[0].message.content.strip().lower()
        if intent in ["mylava_related", "contact_request", "greeting", "platform_choice", "not_mylava_related"]:
            return intent
        return "mylava_related"  # Default fallback
    except Exception as e:
        print(f"Intent classification failed: {e}")
        return "mylava_related"

# --- IMPROVED: Translation functions (keeping existing) ---
async def translate_and_classify_intent(text: str, source_language: str) -> Dict[str, Any]:
    """
    Enhanced batched translation with improved classification guardrails.
    """
    try:
        batched_prompt = f"""
        Translate the {source_language} text to English, then classify if it's Mylava business platform related.

        Text: "{text}"

        **Translation + Classification Rules:**

        Classify as MYLAVA_RELATED if about:
        - Mobile app issues: app crashes, login problems, OTP issues, camera/selfie problems
        - Location/GPS: distance tracking, location errors, "500 meters" errors, travel tracking
        - Business processes: secondary sales, invoices, reports, distributor/retailer functions
        - User management: password, profile, GSTIN, user creation
        - Web portal/website issues

        Classify as NOT_MYLAVA_RELATED if about:
        - General finance/banking (not business processes)
        - Programming/coding/development
        - Politics/news/current events
        - Weather/entertainment/sports
        - General knowledge questions
        - Personal topics unrelated to business

        **Response format:**
        - If NOT_MYLAVA_RELATED: respond with exactly "NOT_MYLAVA_RELATED"
        - If MYLAVA_RELATED: respond with only the English translation
        """
        
        response = await rate_limited_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": batched_prompt}],
            max_completion_tokens=300,
            temperature=0.1
        )
        
        result = response.choices[0].message.content.strip()
        
        if result == "NOT_MYLAVA_RELATED":
            return {
                "intent": "not_mylava_related",
                "translated_text": None
            }
        else:
            return {
                "intent": "mylava_related", 
                "translated_text": result
            }
        
    except Exception as e:
        print(f"Batched translation and intent classification failed: {e}")
        return {
            "intent": "mylava_related",
            "translated_text": text
        }

# Fallback validation function
def is_likely_mylava_related(query: str) -> bool:
    """
    Fallback function to catch Mylava-related queries that might be misclassified.
    """
    query_lower = query.lower()
    
    # Mobile app indicators
    app_indicators = [
        "app", "mobile", "android", "otp", "login", "password", "crash", 
        "camera", "selfie", "location", "gps", "meters", "distance",
        "travel", "sync", "offline", "data"
    ]
    
    # Business process indicators  
    business_indicators = [
        "secondary", "invoice", "report", "distributor", "retailer", 
        "sales", "gstin", "user", "profile", "account", "dashboard"
    ]
    
    # Web portal indicators
    portal_indicators = [
        "portal", "website", "browser", "web", "dashboard", "upload"
    ]
    
    # Check if query contains relevant indicators
    has_app_context = any(indicator in query_lower for indicator in app_indicators)
    has_business_context = any(indicator in query_lower for indicator in business_indicators)
    has_portal_context = any(indicator in query_lower for indicator in portal_indicators)
    
    return has_app_context or has_business_context or has_portal_context

async def translate_from_english_chatgpt(text: str, target_language: str) -> str:
    """Translates English text to Indian language using ChatGPT."""
    try:
        translation_prompt = f"""
        Translate the following English text to {target_language}. Provide only the translation, no explanations or additional text.

        Text to translate: {text}
        """
        
        response = await rate_limited_client.chat.completions.create(
            model="gpt-4.1-nano",
            messages=[{"role": "user", "content": translation_prompt}],
            max_completion_tokens=300,
            temperature=0.1
        )
        
        return response.choices[0].message.content.strip()
        
    except Exception as e:
        print(f"ChatGPT translation from English failed: {e}")
        return text  # Fallback to original text

# --- Quick response functions ---
async def get_direct_contact_response(language_name: str | None = None) -> str:
    """Provide direct contact information response, translated if needed."""
    contact_response_en = """For Mylava app support, please contact:

Mylava Help Desk Landline (Toll-Free): 01204637477
Email: mylavahelpdesk@lavainternational.in

The help desk team will assist you with any Mylava app related issues or questions."""
    
    if language_name and language_name != "English":
        return await translate_from_english_chatgpt(contact_response_en, language_name)
    
    return contact_response_en

async def get_simple_response(language_name: str | None = None) -> str:
    """Provides a generic, pre-defined greeting response, translated if necessary."""
    greeting_response_en = "Hello! I'm here to help with your Mylava app and web portal questions. What can I assist you with today?"
    
    if language_name and language_name != "English":
        return await translate_from_english_chatgpt(greeting_response_en, language_name)
    
    return greeting_response_en

# --- COMPLETELY REWRITTEN: Context-aware conversational streaming ---
async def get_conversational_stream(session_id: str, query: str):
    """Context-aware conversational streaming that feels like ChatGPT."""
    final_answer_for_history = ""
    original_query = query
    
    try:
        # Step 1: Language detection and translation
        is_indian_language, language_name, language_code = safe_language_detection(query)
        
        if language_name == "Unsupported":
            yield {"answer": "Please ask your question in English or any Indian language.", "is_final": True}
            return

        translated_query = query
        if is_indian_language:
            yield {"answer": f"Processing your {language_name} query...", "is_final": False, "is_interim": True}
            batch_result = await translate_and_classify_intent(query, language_name)
            intent = batch_result["intent"]
            translated_query = batch_result["translated_text"]
            
            if intent == "not_mylava_related":
                response = "I can only help with Mylava app and web portal questions. Please ask about Mylava features or business processes."
                final_response = await translate_from_english_chatgpt(response, language_name)
                yield {"answer": final_response, "is_final": True}
                return

        # Step 2: Get conversation history and analyze context
        history = get_session_history(session_id)
        chat_history = await history.aget_messages()
        conversation_context = await analyze_conversation_context(chat_history, translated_query)

        # ADD THIS NEW CODE HERE:
        # Validate if there's actual relevant context
        has_relevant_context = validate_conversation_context(chat_history, translated_query)
        conversation_context["topic_continuation"] = has_relevant_context

        # Step 3: Enhanced intent classification with context
        if not is_indian_language:
            intent = await classify_intent_with_context(translated_query, conversation_context)
        else:
            intent = batch_result["intent"]

        # ADD THIS FALLBACK VALIDATION:
        # Double-check with fallback if classified as not_mylava_related
        if intent == "not_mylava_related":
            # Use fallback validation to catch misclassified queries
            if is_likely_mylava_related(translated_query):
                intent = "mylava_related"  # Override the classification

        # Step 4: Handle continuation responses (yes/no to previous questions)
        if intent == "continuation_yes":
            last_msg = conversation_context.get("last_assistant_message", "")
            
            # Check what the assistant last offered
            if "web portal" in last_msg.lower() or "steps" in last_msg.lower():
                # User said yes to getting secondary steps
                await set_user_platform_preference(session_id, "web")  # Default to web for secondary
                enhanced_query = "how to do secondary on web portal"
            elif "platform" in last_msg.lower() or "using" in last_msg.lower():
                # User said yes to something else - treat as general affirmation
                enhanced_query = translated_query + " (user confirmed yes)"
            else:
                enhanced_query = translated_query
                
        elif intent == "platform_choice":
            # User is specifying their platform
            if "app" in translated_query.lower() or "mobile" in translated_query.lower():
                await set_user_platform_preference(session_id, "app")
                enhanced_query = "secondary process on mobile app"
            elif "web" in translated_query.lower() or "portal" in translated_query.lower():
                await set_user_platform_preference(session_id, "web")
                enhanced_query = "secondary process on web portal"
            else:
                enhanced_query = translated_query
                
        elif intent == "greeting":
            response = await get_simple_response(language_name if is_indian_language else None)
            yield {"answer": response, "is_final": True}
            final_answer_for_history = "Hello! I'm here to help with your Mylava app and web portal questions. What can I assist you with today?"
            return
            
        elif intent == "contact_request":
            response = await get_direct_contact_response(language_name if is_indian_language else None)
            yield {"answer": response, "is_final": True}
            final_answer_for_history = response
            return
            
        else:
            enhanced_query = translated_query

        # Step 5: Get user's platform preference
        user_platform = conversation_context.get("platform_established") or await get_user_platform_preference(session_id)
        
        if user_platform:
            await set_user_platform_preference(session_id, user_platform)

        # Step 6: Search for relevant context
        context_result = await retriever.ainvoke(enhanced_query)
        
        if not context_result:
            response_en = "I don't have specific information about that. Let me connect you with our help desk for detailed assistance at 01204637477 or mylavahelpdesk@lavainternational.in."
            final_response = await translate_from_english_chatgpt(response_en, language_name) if is_indian_language else response_en
            yield {"answer": final_response, "is_final": True}
            final_answer_for_history = response_en
            return

        # Step 7: Generate contextual, conversational response
        # Add platform and conversation context
        meaningful_history = len(chat_history) >= 2 and conversation_context.get("has_previous_context")

        context_enhanced_query = enhanced_query
        if user_platform:
            context_enhanced_query += f" (User platform: {user_platform})"
            
        # Only add continuation context if there's actual relevant history
        if meaningful_history and conversation_context.get("topic_continuation"):
            context_enhanced_query += " (continuing previous discussion)"

        # Stream the response naturally with full conversation context
        response_parts = []
        async for chunk in document_chain.astream({
            "input": context_enhanced_query,
            "context": context_result,
            "chat_history": chat_history  # This provides the conversation memory
        }):
            content = chunk.get('answer', '') if isinstance(chunk, dict) else str(chunk)
            if content:
                response_parts.append(content)
                yield {"answer": content, "is_final": False}
        
        response_en = ''.join(response_parts)
        final_answer_for_history = response_en
        
        # Translate if needed
        if is_indian_language and response_en:
            final_translation = await translate_from_english_chatgpt(response_en, language_name)
            yield {"answer": final_translation, "is_final_translation": True}
        else:
            yield {"answer": "", "is_final": True}

    except Exception as e:
        print(f"Error in stream: {e}")
        error_msg = "I'm having trouble right now. Please try again or contact our help desk."
        yield {"answer": error_msg, "is_final": True}
        final_answer_for_history = error_msg
    
    finally:
        # Always save to history for context continuity - this is crucial!
        if final_answer_for_history:
            try:
                history_to_save = get_session_history(session_id)
                await history_to_save.aadd_messages([
                    HumanMessage(content=original_query),
                    AIMessage(content=final_answer_for_history)
                ])
            except Exception as e:
                print(f"History save error: {e}")

def validate_conversation_context(chat_history: List, current_topic: str) -> bool:
    """Validate if there's actual relevant context for the current topic."""
    if not chat_history or len(chat_history) < 2:
        return False
    
    # Check if any recent messages actually relate to current topic
    recent_topics = []
    for msg in chat_history[-4:]:
        if isinstance(msg, HumanMessage):
            recent_topics.append(msg.content.lower())
    
    # Only return True if there's genuine topic overlap
    current_words = set(current_topic.lower().split())
    for topic in recent_topics:
        topic_words = set(topic.split())
        if len(current_words.intersection(topic_words)) >= 2:  # At least 2 common words
            return True
    
    return False

# --- IMPROVED: Non-streaming version with context ---
async def get_conversational_response(session_id: str, query: str) -> Dict[str, Any]:
    """Context-aware conversational response that maintains natural flow."""
    try:
        # Use the streaming logic but collect all parts
        response_parts = []
        async for chunk in get_conversational_stream(session_id, query):
            if chunk.get("answer"):
                response_parts.append(chunk["answer"])
                
        final_answer = "".join(response_parts)
        
        return {
            "answer": final_answer,
            "source_documents": [],
            "session_id": session_id,
            "used_web_search": False,
            "used_hybrid_search": True,
            "original_language": "English",
            "translated": False,
            "original_query": query
        }
        
    except Exception as e:
        return {
            "answer": "I'm having trouble right now. Please try again or contact our help desk at 01204637477.",
            "source_documents": [],
            "session_id": session_id,
            "used_web_search": False,
            "used_hybrid_search": False,
            "original_language": "English", 
            "translated": False,
            "original_query": query
        }

# --- Test Functions ---
async def test_translation(text: str, source_lang: str, target_lang: str) -> Dict[str, Any]:
    """Test ChatGPT translation functionality."""
    try:
        if target_lang.lower() == "english":
            # For testing purposes, we'll use the batched function
            result = await translate_and_classify_intent(text, source_lang)
            return {
                "success": True,
                "original_text": text,
                "source_language": source_lang,
                "target_language": target_lang,
                "translated_text": result.get("translated_text", "Translation failed"),
                "intent": result.get("intent", "unknown")
            }
        else:
            result = await translate_from_english_chatgpt(text, target_lang)
            return {
                "success": True,
                "original_text": text,
                "source_language": source_lang,
                "target_language": target_lang,
                "translated_text": result
            }
        
    except Exception as e:
        return {"success": False, "error": str(e)}

async def test_hybrid_search(query: str) -> Dict[str, Any]:
    """Test function to verify hybrid search functionality"""
    try:
        # Test with different configurations
        test_results = {}
        
        # Test semantic-only search
        configure_retriever(use_hybrid=False)
        semantic_docs = await retriever.ainvoke(query)
        test_results["semantic_only"] = {
            "count": len(semantic_docs),
            "results": [{"content": doc.page_content[:100] + "...", "metadata": doc.metadata} for doc in semantic_docs[:2]]
        }
        
        # Test hybrid search
        configure_retriever(use_hybrid=True)
        hybrid_docs = await retriever.ainvoke(query)
        test_results["hybrid"] = {
            "count": len(hybrid_docs),
            "results": [{"content": doc.page_content[:100] + "...", "metadata": doc.metadata} for doc in hybrid_docs[:2]]
        }
        
        return {
            "success": True,
            "query": query,
            "test_results": test_results
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}

# --- Utility functions ---
async def get_session_messages(session_id: str) -> list:
    """Retrieve the message history for a given session."""
    try:
        history = get_session_history(session_id)
        messages = await history.aget_messages()
        return [{"type": type(msg).__name__, "content": msg.content} for msg in messages]
    except Exception as e:
        print(f"Error retrieving session messages: {e}")
        return []

async def clear_session_history(session_id: str) -> bool:
    """Clear the message history for a given session."""
    try:
        history = get_session_history(session_id)
        history.clear()
        # Also clear platform preference
        redis_client = get_redis_client()
        await redis_client.delete(f"mylava_chat:{session_id}:platform")
        await redis_client.aclose()
        return True
    except Exception as e:
        print(f"Error clearing session history: {e}")
        return False

async def check_redis_health() -> bool:
    """Check if Redis is accessible"""
    try:
        client = get_redis_client()
        await client.ping()
        await client.aclose()
        return True
    except Exception as e:
        print(f"Redis health check failed: {e}")
        return False

async def test_web_search(query: str) -> Dict[str, Any]:
    """Test function to verify web search functionality"""
    try:
        result = await web_search_mylava(query)
        return {"success": True, "result": result}
    except Exception as e:
        return {"success": False, "error": str(e)}

# --- NEW: Conversation context debugging ---
async def debug_conversation_context(session_id: str, query: str) -> Dict[str, Any]:
    """Debug function to analyze conversation context"""
    try:
        history = get_session_history(session_id)
        chat_history = await history.aget_messages()
        conversation_context = await analyze_conversation_context(chat_history, query)
        
        return {
            "session_id": session_id,
            "query": query,
            "chat_history_length": len(chat_history),
            "conversation_context": conversation_context,
            "user_platform": await get_user_platform_preference(session_id),
            "recent_messages": [
                {"type": type(msg).__name__, "content": msg.content[:100] + "..."}
                for msg in chat_history[-4:]
            ]
        }
    except Exception as e:
        return {"error": str(e)}

# --- Updated system status function ---
def get_system_status() -> Dict[str, Any]:
    """Get overall system status including all components"""
    return {
        "vector_store": "initialized",
        "llm": "initialized",
        "web_search": "enabled",
        "redis": "configured",
        "embeddings": f"model: {settings.embedding_model_name}",
        "retriever_k": retriever.k if retriever else 3,
        "hybrid_search": getattr(retriever, 'use_hybrid', False),
        "semantic_weight": getattr(retriever, 'semantic_weight', 0.6),
        "keyword_weight": getattr(retriever, 'keyword_weight', 0.4),
        "multi_language": "enabled",
        "conversation_context": "enabled",
        "platform_memory": "enabled",
        "supported_languages": ["English", "Hindi", "Telugu", "Tamil", "Bengali", "Gujarati", "Marathi", "Kannada", "Malayalam", "Punjabi", "Odia", "Urdu"]
    }