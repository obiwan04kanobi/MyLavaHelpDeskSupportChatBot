# app/milvus_setup.py
from pymilvus import MilvusClient, DataType
from .config import get_settings

def setup_milvus_collection():
    """
    Connects to Milvus and creates the collection with the correct schema
    and index if it doesn't already exist.
    """
    settings = get_settings()
    client = MilvusClient(uri=settings.milvus_uri)
    
    collection_name = settings.milvus_collection_name
    
    # Check if the collection already exists
    if client.has_collection(collection_name=collection_name):
        print(f"Milvus collection '{collection_name}' already exists.")
        return

    print(f"Milvus collection '{collection_name}' not found. Creating now...")
    
    # 1. Define the schema for our collection
    schema = MilvusClient.create_schema(
        auto_id=False,
        enable_dynamic_field=False,
    )
    
    schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name="issue_text", datatype=DataType.VARCHAR, max_length=5000)
    schema.add_field(field_name="resolution_text", datatype=DataType.VARCHAR, max_length=20000)
    schema.add_field(field_name="embedding", datatype=DataType.FLOAT_VECTOR, dim=settings.vector_dimension)

    # 2. Create the collection
    client.create_collection(
        collection_name=collection_name,
        schema=schema,
        consistency_level="Strong"
    )
    
    # 3. Define the index for the vector field
    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="embedding",
        index_type="AUTOINDEX",
        metric_type="COSINE" # Euclidean distance is a good default
    )

    # 4. Create the index
    client.create_index(
        collection_name=collection_name,
        index_params=index_params
    )
    
    # 5. Load the collection into memory for searching
    client.load_collection(collection_name=collection_name)
    
    print(f"Successfully created and loaded Milvus collection '{collection_name}'.")