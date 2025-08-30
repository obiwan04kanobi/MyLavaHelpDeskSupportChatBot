# app/postgres_utils.py
import psycopg2
import psycopg2.extras
from .config import get_settings
from typing import List

def fetch_new_support_tickets() -> list[dict]:
    """
    Connects to the PostgreSQL database and fetches only NEW support tickets 
    that haven't been synced to Milvus yet.
    """
    settings = get_settings()
    records = []
    try:
        # Establish the connection
        conn = psycopg2.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            user=settings.postgres_user,
            password=settings.postgres_password,
            dbname=settings.postgres_db
        )
        # Create a cursor that returns dictionaries
        cursor = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)
        
        # Fixed query to explicitly check for FALSE or NULL synced_to_milvus
        # Remove quotes around table name to match working queries
        query = f'''
            SELECT id, issue_description AS issue, solution_provided AS resolution, status, created_at, synced_to_milvus
            FROM {settings.postgres_table} 
            WHERE status = 'Approved' 
            AND (synced_to_milvus IS NULL OR synced_to_milvus = FALSE)
            AND issue_description IS NOT NULL 
            AND solution_provided IS NOT NULL
            AND TRIM(issue_description) != ''
            AND TRIM(solution_provided) != ''
            ORDER BY created_at ASC
        '''
        
        print(f"DEBUG: Executing query: {query}")
        cursor.execute(query)
        
        # Fetch all rows and convert them to a list of standard dicts
        rows = cursor.fetchall()
        records = []
        
        print(f"DEBUG: Raw query returned {len(rows)} rows")
        
        for row in rows:
            print(f"DEBUG: Processing ticket ID {row['id']}, synced_to_milvus: {row['synced_to_milvus']} (type: {type(row['synced_to_milvus'])})")
            
            # Double-check that this record is indeed not synced
            if row['synced_to_milvus'] is False or row['synced_to_milvus'] is None:
                records.append({
                    'id': row['id'],
                    'issue': row['issue'].strip(),
                    'resolution': row['resolution'].strip(),
                    'status': row['status'],
                    'created_at': row['created_at']
                })
            else:
                print(f"DEBUG: SKIPPING ticket ID {row['id']} - already synced (synced_to_milvus = {row['synced_to_milvus']})")
            
        print(f"Fetched {len(records)} new unsynced tickets from helpdesk table (after filtering).")
        
        # Additional verification - let's check current sync status
        cursor.execute(f'''
            SELECT 
                COUNT(*) as total_approved,
                COUNT(CASE WHEN synced_to_milvus = TRUE THEN 1 END) as synced_count,
                COUNT(CASE WHEN synced_to_milvus IS NULL OR synced_to_milvus = FALSE THEN 1 END) as unsynced_count
            FROM {settings.postgres_table} 
            WHERE status = 'Approved'
        ''')
        
        stats = cursor.fetchone()
        print(f"DEBUG: Current DB state - Total approved: {stats[0]}, Synced: {stats[1]}, Unsynced: {stats[2]}")
        
    except psycopg2.Error as e:
        print(f"Error connecting to PostgreSQL or fetching data: {e}")
    finally:
        if 'conn' in locals() and conn:
            cursor.close()
            conn.close()
    return records

def mark_tickets_as_synced(ticket_ids: List[int]) -> bool:
    """
    Mark tickets as synced to Milvus to prevent duplicate processing.
    
    Args:
        ticket_ids: List of ticket IDs that have been successfully synced
    
    Returns:
        bool: True if successful, False otherwise
    """
    if not ticket_ids:
        print("No ticket IDs provided to mark as synced.")
        return True
    
    settings = get_settings()
    success = False
    conn = None
    
    try:
        # Establish the connection
        conn = psycopg2.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            user=settings.postgres_user,
            password=settings.postgres_password,
            dbname=settings.postgres_db
        )
        cursor = conn.cursor()
        
        print(f"DEBUG: Marking {len(ticket_ids)} tickets as synced: {ticket_ids}")
        
        # First, let's verify these tickets exist and their current status
        placeholders_check = ','.join(['%s'] * len(ticket_ids))
        check_query = f'''
            SELECT id, synced_to_milvus 
            FROM {settings.postgres_table} 
            WHERE id IN ({placeholders_check})
        '''
        cursor.execute(check_query, ticket_ids)
        current_status = cursor.fetchall()
        
        print("DEBUG: Current status before marking as synced:")
        for ticket_id, sync_status in current_status:
            print(f"  Ticket {ticket_id}: synced_to_milvus = {sync_status}")
        
        # Update the synced_to_milvus flag for the processed tickets
        # Remove quotes around table name to match working queries
        placeholders = ','.join(['%s'] * len(ticket_ids))
        query = f'''
            UPDATE {settings.postgres_table} 
            SET synced_to_milvus = TRUE, 
                milvus_sync_date = CURRENT_TIMESTAMP,
                updated_at = CURRENT_TIMESTAMP
            WHERE id IN ({placeholders})
        '''
        
        print(f"DEBUG: Executing update query: {query}")
        cursor.execute(query, ticket_ids)
        conn.commit()
        
        updated_count = cursor.rowcount
        print(f"Successfully marked {updated_count} tickets as synced to Milvus.")
        
        # Verify the update worked
        cursor.execute(check_query, ticket_ids)
        updated_status = cursor.fetchall()
        
        print("DEBUG: Status after marking as synced:")
        for ticket_id, sync_status in updated_status:
            print(f"  Ticket {ticket_id}: synced_to_milvus = {sync_status}")
        
        success = True
        
    except psycopg2.Error as e:
        print(f"Error marking tickets as synced: {e}")
        if conn:
            conn.rollback()
    finally:
        if conn:
            cursor.close()
            conn.close()
    
    return success

def get_sync_statistics() -> dict:
    """
    Get statistics about synced vs unsynced tickets for monitoring.
    
    Returns:
        dict: Statistics including total, synced, and unsynced counts
    """
    settings = get_settings()
    stats = {
        'total_approved': 0,
        'synced_to_milvus': 0,
        'pending_sync': 0,
        'error': None
    }
    
    try:
        # Establish the connection
        conn = psycopg2.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            user=settings.postgres_user,
            password=settings.postgres_password,
            dbname=settings.postgres_db
        )
        cursor = conn.cursor()
        
        # Get total approved tickets
        cursor.execute(f'SELECT COUNT(*) FROM "{settings.postgres_table}" WHERE "status" = \'Approved\'')
        stats['total_approved'] = cursor.fetchone()[0]
        
        # Get synced tickets count
        cursor.execute(f'SELECT COUNT(*) FROM "{settings.postgres_table}" WHERE "status" = \'Approved\' AND synced_to_milvus = TRUE')
        stats['synced_to_milvus'] = cursor.fetchone()[0]
        
        # Get pending sync tickets count
        cursor.execute(f'SELECT COUNT(*) FROM "{settings.postgres_table}" WHERE "status" = \'Approved\' AND (synced_to_milvus IS NULL OR synced_to_milvus = FALSE)')
        stats['pending_sync'] = cursor.fetchone()[0]
        
        print(f"Sync statistics: Total approved: {stats['total_approved']}, Synced: {stats['synced_to_milvus']}, Pending: {stats['pending_sync']}")
        
    except psycopg2.Error as e:
        print(f"Error getting sync statistics: {e}")
        stats['error'] = str(e)
    finally:
        if 'conn' in locals() and conn:
            cursor.close()
            conn.close()
    
    return stats

def reset_sync_status(ticket_ids: List[int] = None) -> bool:
    """
    Reset the sync status for specific tickets or all tickets.
    Use with caution - this will cause tickets to be re-synced to Milvus.
    
    Args:
        ticket_ids: List of specific ticket IDs to reset, or None to reset all
    
    Returns:
        bool: True if successful, False otherwise
    """
    settings = get_settings()
    success = False
    conn = None
    
    try:
        # Establish the connection
        conn = psycopg2.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            user=settings.postgres_user,
            password=settings.postgres_password,
            dbname=settings.postgres_db
        )
        print(f"DEBUG: Actively connected to -> {conn.dsn}")
        cursor = conn.cursor()
        
        if ticket_ids is not None and len(ticket_ids) > 0:
            # Reset specific tickets
            print(f"DEBUG: Resetting specific tickets: {ticket_ids}")
            
            # First, let's check if these tickets actually exist
            placeholders_check = ','.join(['%s'] * len(ticket_ids))
            check_query = f'''
                SELECT id, status, synced_to_milvus 
                FROM {settings.postgres_table} 
                WHERE id IN ({placeholders_check})
            '''
            cursor.execute(check_query, ticket_ids)
            existing_tickets = cursor.fetchall()
            print(f"DEBUG: Found {len(existing_tickets)} existing tickets:")
            for ticket in existing_tickets:
                print(f"  ID: {ticket[0]}, Status: {ticket[1]}, Synced: {ticket[2]}")
            
            if not existing_tickets:
                print(f"WARNING: None of the provided ticket IDs {ticket_ids} exist in the database.")
                return True
                
            placeholders = ','.join(['%s'] * len(ticket_ids))
            update_query = f'''
                UPDATE {settings.postgres_table} 
                SET synced_to_milvus = FALSE, 
                    milvus_sync_date = NULL,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id IN ({placeholders})
            '''
            
            print(f"DEBUG: Executing update for specific {len(ticket_ids)} tickets")
            print(f"DEBUG: Query: {update_query}")
            cursor.execute(update_query, ticket_ids)
            
        else:
            # Reset ALL approved and synced tickets - use the working SQL directly
            update_query = f'''
                UPDATE {settings.postgres_table}
                SET synced_to_milvus = FALSE,
                    milvus_sync_date = NULL,
                    updated_at = CURRENT_TIMESTAMP
                WHERE status = 'Approved' AND synced_to_milvus = TRUE
            '''
            
            print(f"DEBUG: Executing bulk update for all synced tickets")
            print(f"DEBUG: Query: {update_query}")
            cursor.execute(update_query)
        
        conn.commit()
        updated_count = cursor.rowcount
        print(f"Successfully reset sync status for {updated_count} tickets.")
        success = True
        
    except psycopg2.Error as e:
        print(f"Error resetting sync status: {e}")
        if conn:
            conn.rollback()
    finally:
        if conn:
            cursor.close()
            conn.close()
    
    return success

def insert_feedback_ticket(issue: str, resolution: str) -> bool:
    """
    Inserts a new support ticket from user feedback into the PostgreSQL feedback table
    with a status of 'Not Approved' for manual review.
    Returns:
        bool: True if insertion was successful, False otherwise.
    """
    settings = get_settings()
    success = False
    conn = None # Ensure conn is defined in the outer scope
    try:
        # Establish the connection
        conn = psycopg2.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            user=settings.postgres_user,
            password=settings.postgres_password,
            dbname=settings.postgres_db
        )
        cursor = conn.cursor()
        
        # SQL INSERT statement for the feedback table
        query = f"""
            INSERT INTO "{settings.postgres_feedback_table}" (issue_description, solution_provided, status)
            VALUES (%s, %s, %s)
        """
        # The values to insert, with a hardcoded 'Not Approved' status
        record_to_insert = (issue, resolution, 'Not Approved')
        cursor.execute(query, record_to_insert)
        conn.commit() # Commit the transaction to save the changes
        print(f"Successfully inserted new feedback ticket into PostgreSQL feedback table for review.")
        success = True
    except psycopg2.Error as e:
        print(f"Error inserting feedback into PostgreSQL: {e}")
        if conn:
            conn.rollback() # Rollback the transaction on error
    finally:
        if conn:
            cursor.close()
            conn.close()
    return success

def sync_approved_feedback_to_helpdesk() -> int:
    """
    Moves approved feedback from the feedback table to the helpdesk table.
    New records will have synced_to_milvus = FALSE by default.
    Returns:
        int: Number of records moved successfully.
    """
    settings = get_settings()
    moved_count = 0
    conn = None
    
    try:
        # Establish the connection
        conn = psycopg2.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            user=settings.postgres_user,
            password=settings.postgres_password,
            dbname=settings.postgres_db
        )
        cursor = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)
        
        # First, fetch approved feedback records
        select_query = f"""
            SELECT issue_description, solution_provided 
            FROM "{settings.postgres_feedback_table}" 
            WHERE status = 'Approved'
        """
        cursor.execute(select_query)
        approved_feedback = cursor.fetchall()
        
        if approved_feedback:
            # Insert approved feedback into helpdesk table with synced_to_milvus = FALSE
            for record in approved_feedback:
                insert_query = f"""
                    INSERT INTO "{settings.postgres_table}" (issue_description, solution_provided, status, synced_to_milvus)
                    VALUES (%s, %s, %s, %s)
                """
                cursor.execute(insert_query, (
                    record['issue_description'], 
                    record['solution_provided'], 
                    'Approved',
                    False  # New records are not synced to Milvus yet
                ))
            
            # Delete the moved records from feedback table
            delete_query = f"""
                DELETE FROM "{settings.postgres_feedback_table}" 
                WHERE status = 'Approved'
            """
            cursor.execute(delete_query)
            
            conn.commit()
            moved_count = len(approved_feedback)
            print(f"Successfully moved {moved_count} approved feedback records to helpdesk table (marked as unsynced).")
        else:
            print("No approved feedback records found to move.")
            
    except psycopg2.Error as e:
        print(f"Error syncing approved feedback to helpdesk: {e}")
        if conn:
            conn.rollback()
    finally:
        if conn:
            cursor.close()
            conn.close()
            
    return moved_count


def save_user_query(session_id: str, query: str):
    """
    Saves a user's question to the user_queries table in PostgreSQL.
    Extracts the user_id from the session_id string.
    """
    settings = get_settings()
    
    # --- Extract user_id from session_id ---
    # Example session_id: "mylava_chat:session_51010162" or "session_51010162"
    try:
        # This safely gets the part after the last underscore, which is the employee ID
        user_id = session_id.split('_')[-1]
        if not user_id:
            print(f"Error: Could not extract user_id from session_id '{session_id}'")
            return
    except IndexError:
        print(f"Error: Malformed session_id '{session_id}'")
        return

    conn = None
    try:
        conn = psycopg2.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            user=settings.postgres_user,
            password=settings.postgres_password,
            dbname=settings.postgres_db
        )
        cursor = conn.cursor()
        
        # SQL INSERT statement for the new user queries table
        insert_query = f"""
            INSERT INTO {settings.postgres_user_queries_table} (user_id, question)
            VALUES (%s, %s)
        """
        record_to_insert = (user_id, query)
        
        cursor.execute(insert_query, record_to_insert)
        conn.commit()
        print(f"Successfully saved query for user_id '{user_id}'.")
        
    except psycopg2.Error as e:
        print(f"Error inserting user query into PostgreSQL: {e}")
        if conn:
            conn.rollback()
    finally:
        if conn:
            cursor.close()
            conn.close()