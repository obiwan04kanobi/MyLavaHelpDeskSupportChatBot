# app/main.py
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
import json
from app import embedding_utils
from typing import Optional
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

# Centralized imports
from . import models, milvus_utils, milvus_setup, postgres_utils
from .config import get_settings
# --- MODIFIED: Import the local_models manager ---
from . import local_models
from .langchain_utils import (
    get_conversational_response, 
    get_conversational_stream,
    get_session_messages,
    clear_session_history,
    check_redis_health
)

class ResetSyncRequest(BaseModel):
    ticket_ids: Optional[list[int]] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- MODIFIED: Pre-load local models at startup ---
    print("Application startup: Pre-loading local AI models...")
    # This line initializes the ModelManager singleton and loads all models.
    _ = local_models.model_manager
    print("Local models loaded successfully.")

    print("Setting up Milvus collection...")
    milvus_setup.setup_milvus_collection()
    print("Milvus setup complete.")
    
    print("Checking Redis connectivity...")
    redis_healthy = await check_redis_health()
    if redis_healthy:
        print("Redis connection successful.")
    else:
        print("Warning: Redis connection failed. Chat history may not persist.")
    
    yield
    print("Application shutdown.")

app = FastAPI(
    title="Mylava Support Chatbot API",
    description="An API for the Mylava RAG-based support chatbot with local language processing.",
    version="3.0.0", # Version updated to reflect major changes
    lifespan=lifespan
)

# vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
# 2. ADD THE MIDDLEWARE BLOCK HERE
# vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
origins = [
    # "http://localhost",
    # "http://localhost:3000",
    # "http://localhost:8080",
    "*",
    # Add your frontend's production URL when you deploy
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

@app.get("/", tags=["Status"])
def read_root():
    return {"status": "API is running", "version": "3.0.0"}

@app.get("/health", tags=["Status"])
async def health_check():
    """Comprehensive health check for all services"""
    redis_healthy = await check_redis_health()
    return {
        "status": "healthy",
        "services": {
            "api": "running",
            "redis": "connected" if redis_healthy else "disconnected",
            "milvus": "connected"  # Could add Milvus health check here
        }
    }

# --- The /chat endpoint remains the same and will work with the new logic ---
@app.post("/chat", response_model=models.ChatResponse, tags=["Chatbot"])
async def handle_chat(request: models.ChatRequest):
    """
    Handles a user's query using the hybrid local/remote model workflow.
    """
    try:
        result = await get_conversational_response(request.session_id, request.query)
        updated_history = await get_session_messages(request.session_id)
        return models.ChatResponse(answer=result["answer"], history=updated_history)
    except Exception as e:
        print(f"An unexpected error occurred in chat endpoint: {e}")
        raise HTTPException(status_code=500, detail="An internal error occurred.")

# --- MODIFIED: Updated streaming endpoint ---
@app.post("/chat-stream", tags=["Chatbot"])
# 1. Add `background_tasks: BackgroundTasks` to the function signature
async def handle_chat_stream(request: models.ChatRequest, background_tasks: BackgroundTasks):
    """
    Handles a user's query with a streaming response, formatted as newline-delimited JSON.
    """
    try:
        print(f"\n--- INCOMING CHAT STREAM REQUEST ---")
        print(f"Session ID: {request.session_id}")
        print(f"Query: {request.query}")
        print("-----------------------------------\n")

        # 2. Add this line to save the query in the background
        background_tasks.add_task(postgres_utils.save_user_query, request.session_id, request.query)

        async def generate_stream():
            """Yields JSON strings followed by a newline."""
            try:
                # get_conversational_stream will yield dictionaries
                async for chunk in get_conversational_stream(request.session_id, request.query):
                    yield json.dumps(chunk) + "\n"
            except Exception as e:
                error_data = {"answer": f"An error occurred during the stream: {e}", "is_final": True}
                yield json.dumps(error_data) + "\n"

        return StreamingResponse(
            generate_stream(),
            media_type="application/x-ndjson", # Correct media type for newline-delimited JSON
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
        )

    except Exception as e:
        print(f"An unexpected error occurred in chat stream endpoint: {e}")
        raise HTTPException(status_code=500, detail="An internal error occurred.")


@app.get("/chat/history/{session_id}", tags=["Chatbot"])
async def get_chat_history(session_id: str):
    """Retrieve the chat history for a specific session"""
    try:
        history = await get_session_messages(session_id)
        return {
            "session_id": session_id,
            "history": history,
            "message_count": len(history)
        }
    except Exception as e:
        print(f"Error retrieving chat history: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve chat history.")

@app.delete("/chat/history/{session_id}", tags=["Chatbot"])
async def clear_chat_history(session_id: str):
    """Clear the chat history for a specific session"""
    try:
        success = await clear_session_history(session_id)
        if success:
            return {
                "status": "success",
                "message": f"Chat history cleared for session {session_id}"
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to clear chat history.")
    except Exception as e:
        print(f"Error clearing chat history: {e}")
        raise HTTPException(status_code=500, detail="Failed to clear chat history.")

# --- MODIFIED: Updated sync function to prevent duplicates ---
def sync_database_to_milvus():
    """Updated sync function that prevents duplicates using database tracking"""
    print("Background task started: Syncing PostgreSQL to Milvus.")
    
    # First, sync approved feedback to helpdesk table
    print("Step 1: Moving approved feedback to helpdesk table...")
    moved_count = postgres_utils.sync_approved_feedback_to_helpdesk()
    print(f"Moved {moved_count} approved feedback records to helpdesk table.")
    
    # Then, fetch new tickets from helpdesk table for Milvus
    print("Step 2: Fetching new support tickets from helpdesk table...")
    new_tickets = postgres_utils.fetch_new_support_tickets()
    
    if not new_tickets:
        print("Background task finished: No new tickets found.")
        return moved_count
        
    print(f"Found {len(new_tickets)} new tickets to process.")
    solutions_to_add = []
    ticket_ids_to_mark = []
    
    for ticket in new_tickets:
        if not all(k in ticket for k in ['issue', 'resolution']):
            print(f"Skipping malformed ticket: {ticket}")
            continue
            
        unique_content = str(ticket['issue']) + str(ticket['resolution'])
        generated_id = abs(hash(unique_content))
        embedding = embedding_utils.get_embedding(ticket['issue'])
        
        solutions_to_add.append({
            "id": generated_id,
            "issue_text": ticket['issue'],
            "resolution_text": ticket['resolution'],
            "embedding": embedding
        })
        
        # Keep track of ticket IDs for marking as synced
        ticket_ids_to_mark.append(ticket['id'])
    
    if solutions_to_add:
        print(f"Adding {len(solutions_to_add)} new solutions to Milvus...")
        success = milvus_utils.add_solutions_batch(solutions_to_add)
        
        if success:
            # Mark tickets as synced to prevent future duplicates
            print("Marking tickets as synced in PostgreSQL...")
            mark_success = postgres_utils.mark_tickets_as_synced(ticket_ids_to_mark)
            
            if mark_success:
                print(f"Background task finished: Successfully processed and marked {len(new_tickets)} records.")
            else:
                print(f"Warning: {len(new_tickets)} records added to Milvus but failed to mark as synced in PostgreSQL.")
        else:
            print("Error: Failed to add solutions to Milvus. Not marking tickets as synced.")
            return moved_count
    
    return len(new_tickets) + moved_count

# --- MODIFIED: Updated API Endpoint for Syncing ---
@app.post("/sync-knowledge-base", response_model=models.SyncResponse, tags=["Admin"])
def trigger_sync(background_tasks: BackgroundTasks):
    # Note: We can't get the return value from background tasks directly,
    # so we'll return 0 for records_found and let the background task handle logging
    background_tasks.add_task(sync_database_to_milvus)
    return models.SyncResponse(
        status="success",
        message="Knowledge base synchronization has been started in the background. This includes moving approved feedback to the helpdesk table and updating the vector database.",
        records_found=0
    )

# --- Background Task for Feedback ---
def add_feedback_to_db(query: str, resolution: str):
    """
    Background task to store new, user-approved solutions in PostgreSQL feedback table for manual review.
    """
    print("Background task started: Storing new feedback in PostgreSQL feedback table for review.")
    # Call the function to insert the ticket into PostgreSQL feedback table
    postgres_utils.insert_feedback_ticket(issue=query, resolution=resolution)
    print("Background task finished.")

# --- API Endpoint for Feedback ---
@app.post("/feedback", response_model=models.FeedbackResponse, tags=["Chatbot"])
async def handle_feedback(request: models.FeedbackRequest, background_tasks: BackgroundTasks):
    # BUG FIX: The 'if' condition is removed.
    # Now, the background task will run for BOTH 'is_resolved: true' and 'is_resolved: false'.
    background_tasks.add_task(add_feedback_to_db, request.query, request.resolution)
    if request.is_resolved:
        return models.FeedbackResponse(
            status="success",
            message="Thank you for your feedback! It has been submitted for review and will be added to the knowledge base once approved."
        )
    else:
        # The message is still different, but the data is now being saved.
        return models.FeedbackResponse(
            status="info",
            message="Thank you for the feedback. We'll use this to improve our service."
        )

# Add this new endpoint to your FastAPI app for monitoring sync status
@app.get("/sync-status", tags=["Admin"])
def get_sync_status():
    """Get statistics about sync status between PostgreSQL and Milvus"""
    try:
        stats = postgres_utils.get_sync_statistics()
        milvus_stats = milvus_utils.get_collection_stats()
        
        return {
            "postgres_stats": stats,
            "milvus_stats": milvus_stats,
            "sync_health": {
                "status": "healthy" if not stats.get('error') else "error",
                "pending_sync": stats.get('pending_sync', 0),
                "last_check": "just now"
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting sync status: {str(e)}")
    
# Add endpoint to reset sync status (use with caution)
@app.post("/reset-sync-status", tags=["Admin"])
def reset_sync_status_endpoint(request: ResetSyncRequest = ResetSyncRequest()):
    """
    Reset sync status for specific tickets or all tickets.
    WARNING: This will cause tickets to be re-synced to Milvus, potentially creating duplicates.
    
    Body (optional):
    {
        "ticket_ids": [1, 2, 3]  // Optional: specific ticket IDs to reset, omit to reset all
    }
    """
    try:
        print(f"DEBUG: Received request with ticket_ids: {request.ticket_ids}")
        success = postgres_utils.reset_sync_status(request.ticket_ids)
        if success:
            return {
                "status": "success",
                "message": f"Reset sync status for {'specific tickets' if request.ticket_ids else 'all tickets'}"
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to reset sync status")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error resetting sync status: {str(e)}")