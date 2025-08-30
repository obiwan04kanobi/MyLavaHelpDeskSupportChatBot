# MyLava Support RAG Chatbot

![Chatbot](https://img.shields.io/badge/Chatbot-RAG%20Powered-blue)
![Python](https://img.shields.io/badge/Python-3.11-blueviolet)
![FastAPI](https://img.shields.io/badge/Framework-FastAPI-green)
![Docker](https://img.shields.io/badge/Deployment-Docker-orange)

An advanced, multi-lingual Retrieval-Augmented Generation (RAG) chatbot designed to provide expert support for the "Mylava" mobile application. The system leverages local AI models for language detection and a powerful hybrid search mechanism to deliver accurate, context-aware responses in English and 22 Indian languages.

---

## 🏛️ System Architecture (Flow Chart)

The application is built on a modern, decoupled microservices architecture, ensuring scalability and maintainability.

```mermaid
graph TD
    subgraph User Interaction
        User[📱 User] -->|Query in any language| API{FastAPI Backend};
    end

    subgraph Core Logic
        API --> LD["Local Language Detection (IndicLID)"];
        LD -- English --> Intent["Intent Classification (OpenAI)"];
        LD -- Indian Language --> TC["Translate & Classify (OpenAI)"];
        TC --> Intent;
        Intent -- Mylava Related --> RAG["RAG Chain (LangChain)"];
        Intent -- Other --> Simple["Simple Response"];
        RAG --> HS["Hybrid Search Retriever"];
        HS --> Milvus["Vector DB (Milvus)"];
        HS -->|Query Vector| Milvus;
        Milvus -->|Context| RAG;
        RAG --> LLM["LLM Generation (OpenAI)"];
        LLM --> |English Answer| API;
        Simple --> |Pre-defined Answer| API;
        API --> |Translate if needed| TT["Translate to Original Language (OpenAI)"];
        TT --> User;
    end

    subgraph Data & Services
        API -- Chat History --> Redis["Cache & History (Redis)"];
        RAG -- Chat History --> Redis;
    end

    subgraph Knowledge Base Sync
        Admin[🧑‍💻 Admin] --> |Trigger Sync| API;
        API --> Sync["Sync Service"];
        Sync --> PG["Knowledge Base (PostgreSQL)"];
        PG --> |New Tickets| Sync;
        Sync --> |Embed & Store| Milvus;
        User -- Feedback --> API;
        API -- Store Feedback --> PG;
    end

```
------------
![MyLava Architecture](./flowchart.png)

-----

## ✨ Key Features

- **Multi-Lingual Support**: Natively handles queries in **English** and **22 Indian languages** using a sophisticated local-first processing pipeline.
- **Local Language Detection**: Utilizes the on-premise `IndicLID` model from AI4Bharat for fast, secure, and private language identification without external API calls.
- **Advanced Hybrid Search**: Combines **semantic (vector) search** with traditional **BM25 keyword search** to retrieve the most relevant documents, ensuring both contextual understanding and keyword precision.
- **Automated Knowledge Base Syncing**: Periodically and automatically syncs approved support tickets from a PostgreSQL database into the Milvus vector store, keeping the chatbot's knowledge up-to-date.
- **Continuous Learning via Feedback Loop**: Captures user feedback on the helpfulness of responses. Positive feedback is stored for manual review and can be integrated into the primary knowledge base, creating a cycle of continuous improvement.
- **Streaming API**: Provides a `/chat-stream` endpoint for real-time, token-by-token responses, enhancing the user experience.
- **Robust & Scalable**: Built with FastAPI and containerized with Docker, the application is designed for high performance and easy deployment in both local and production environments.
- **Built-in Rate Limiting**: A token-bucket algorithm manages requests to the OpenAI API, preventing rate-limit errors and ensuring service stability.

-----

## 🛠️ Technology Stack

| Component                | Technology                                                                 |
| :----------------------- | :------------------------------------------------------------------------- |
| **Backend**              | [FastAPI](https://fastapi.tiangolo.com/), [Gunicorn](https://gunicorn.org/), [Uvicorn](https://www.uvicorn.org/) |
| **Vector Database**      | [Milvus](https://milvus.io/)                                               |
| **Knowledge Base**       | [PostgreSQL](https://www.postgresql.org/)                                  |
| **Chat History/Cache**   | [Redis](https://redis.io/)                                                 |
| **AI Orchestration**     | [LangChain](https://www.langchain.com/)                                    |
| **LLM Provider**         | [OpenAI](https://openai.com/)                               |
| **Embedding Model**      | [Sentence Transformers](https://www.sbert.net/) (`paraphrase-mpnet-base-v2`)|
| **Language Detection**   | [AI4Bharat IndicLID](https://github.com/AI4Bharat/IndicLID)                |
| **Deployment**           | [Docker](https://www.docker.com/), [Docker Compose](https://docs.docker.com/compose/) |

-----

## 📁 Project Structure

The project is organized into logical components for clarity and maintainability.

```
.
├── app/                  # Main FastAPI application source code
│   ├── main.py           # API endpoints and application lifecycle
│   ├── langchain_utils.py# Core RAG, LangChain, and OpenAI logic
│   ├── milvus_utils.py   # Milvus client, hybrid search, and data management
│   ├── postgres_utils.py # PostgreSQL interaction and data syncing logic
│   ├── local_models.py   # Manages loading of the local IndicLID model
│   ├── config.py         # Pydantic settings management for environment variables
│   ├── embedding_utils.py# Handles text-to-vector embedding
│   ├── rate_limiter.py   # Rate limiting for external API calls
│   ├── models.py         # Pydantic models for API requests/responses
│   └── requirements.txt  # Python dependencies
├── IndicLID/             # Submodule for the AI4Bharat language detection library
├── models/               # Downloaded AI models (created by script)
├── .env                  # Environment variables for local development
├── .env.prod             # Environment variables for production
├── .dockerignore         # Docker ignore file
├── Dockerfile            # Instructions to build the backend application image
├── docker-compose-local.yml # Docker Compose for local development (all services)
├── docker-compose-prod.yml  # Docker Compose for production (Milvus only)
├── download_models.sh    # Script to download and set up local AI models
└── README.md             # This file
```

-----

## 🚀 Local Development Setup

Follow these steps to set up and run the application on your local machine.

### 1. Prerequisites

- **Docker** and **Docker Compose**
- **Git** (for cloning the repository)
- **Bash environment** (for running scripts)

### 2. Configuration

1. **Clone the repository**:

  ```bash
  git clone https://github.com/obiwan04kanobi/MyLavaSupportRag
  cd MyLavaSupportRag
  ```

2. **Create an environment file**:  
   Create a file named `.env` inside the `./` root directory and add the following configuration with your own.

  ```env
  OPENAI_API_KEY=your_openai_api_key

  # Milvus Settings (matches docker-compose-local.yml)
  MILVUS_HOST=milvus-standalone
  MILVUS_PORT=19530

  # PostgreSQL Settings (matches docker-compose-local.yml)
  POSTGRES_HOST=
  POSTGRES_USER=
  POSTGRES_PASSWORD=
  POSTGRES_DB=
  POSTGRES_TABLE=
  POSTGRES_FEEDBACK_TABLE=
  POSTGRES_USER_QUERIES_TABLE=
  POSTGRES_PORT=5432

  # Redis Settings (matches docker-compose-local.yml)
  REDIS_HOST=redis
  REDIS_PORT=6379

  # Model Settings
  EMBEDDING_MODEL_NAME=sentence-transformers/paraphrase-mpnet-base-v2
  MILVUS_COLLECTION_NAME=
  VECTOR_DIMENSION=768
  INDICLID_MODEL_PATH=/code/IndicLID/Inference/models
  ```

### 3. Download AI Models

The local language detection models are required for the application to run.

```bash
chmod +x download_models.sh
./download_models.sh
```

This will download and extract several hundred megabytes of model files into a `models/` directory.

### 4. Launch Services

Run the local Docker Compose file to start all required services (Milvus, PostgreSQL, and Redis).

```bash
docker-compose -f docker-compose-local.yml up -d
```

### 5. Set Up the Database

Connect to the PostgreSQL container and create the necessary tables using the schemas provided in `mysql.txt`.

- `mylava_chatbot_helpdesk` table.
- `mylava_chatbot_feedback` table.

### 6. Build and Run the Application

Build the Docker image and run the application container.

```bash
# Build the image
docker build -t mylava-backend:dev .

# Run the container
docker run -d \
  --name mylava-backend-dev \
  --network milvus \
  -e ENV_FILE=.env \
  --env-file .env \
  -p 8001:8001 \
  -v "$(pwd)/models:/code/IndicLID/Inference/models" \
  -v "$(pwd)/app:/code/app" \
  mylava-backend:dev
```

*The volume mount for `/app` enables hot-reloading for local development.*

The API will be available at `http://localhost:8001/docs`.

-----

## 🔌 API Endpoints

A brief overview of the primary API endpoints.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/chat` | Handles a user's query and returns a complete response. |
| `POST` | `/chat-stream` | Handles a query and provides a streaming response (NDJSON). |
| `POST` | `/feedback` | Allows users to submit feedback on whether a resolution was helpful. |
| `POST` | `/sync-knowledge-base` | **[Admin]** Triggers a background task to sync the PostgreSQL knowledge base with Milvus. |
| `POST` | `/reset-sync-status` | **[Admin]** Reset sync status for specific tickets or all tickets in PostgreSQL. |
|  `DELETE` | `/chat/history/{session_id}` | Clear the chat history for a specific session |
| `GET` | `/sync-status` | **[Admin]** Provides statistics on the sync status between PostgreSQL and Milvus. |
| `GET` | `/health` | A health check endpoint for monitoring the API and its connected services. |
| `GET` | `/chat/history/{session_id}` | Retrieves the conversation history for a given session ID. |

-----

## MyLava Support RAG - RHEL Server Deployment Guide 🌐

This guide provides the step-by-step instructions to deploy the MyLava Support RAG application stack on a Red Hat Enterprise Linux (RHEL) server.

This deployment assumes that **PostgreSQL** and **Redis** are already running and accessible from the RHEL server. The Milvus vector database and its dependencies will be run as Docker containers.

---

## 1. Prerequisites

Before you begin, ensure the following are installed and configured on your RHEL server:
- **Docker**: The container runtime.
- **Docker Compose**: For orchestrating the infrastructure services.
- **Git**: For cloning the repository (if not transferring files manually).
- **Wget**: For downloading the AI models.

---

## 2. Setup and Configuration

### Step 2.1: Transfer Project Files

Transfer the following files and directories from the project to a dedicated directory on the RHEL server (e.g., `/opt/mylava-rag/`):

- `docker-compose-prod.yml`
- `download_models.sh`
- `.env.prod` (The production-specific environment file)

### Step 2.2: Configure Production Environment

Edit the `.env.prod` file on the server and ensure the following variables are set correctly for your production environment:

  ```env
  OPENAI_API_KEY=your_openai_api_key

  # --- Milvus Configuration ---
  # Connects to the Milvus container via the Docker network
  MILVUS_HOST=milvus-standalone
  MILVUS_PORT=19530

  # --- PostgreSQL Database Credentials ---
  # Points to your company's dedicated Postgres server
  POSTGRES_HOST=
  POSTGRES_USER=
  POSTGRES_PASSWORD=
  POSTGRES_DB=
  POSTGRES_TABLE=
  POSTGRES_FEEDBACK_TABLE=
  POSTGRES_USER_QUERIES_TABLE=
  POSTGRES_PORT=5432

  # --- Redis Settings ---
  REDIS_HOST=redis
  REDIS_PORT=6379
  REDIS_DB=0

  # --- Model and Collection settings ---
  embedding_model_name=sentence-transformers/paraphrase-mpnet-base-v2
  milvus_collection_name=
  vector_dimension=768
  INDICLID_MODEL_PATH=/code/IndicLID/Inference/models

  # --- Session settings ---
  session_ttl=3600
  ```

---

## 3. Download AI Models

The large AI models are managed outside of the Docker image to keep it lightweight.

1.  **Make the script executable**:
    ```bash
    chmod +x download_models.sh
    ```

2.  **Run the script to download and extract the models**:
    This will create a `models` directory in your current location.
    ```bash
    ./download_models.sh
    ```

---

## 4. Deploy the Application

Deployment is a two-stage process: first, start the infrastructure, then run the backend application container.

### Step 4.1: Start the Infrastructure Services

Run the production compose file to start Milvus, MinIO, and Etcd. This command will also create a dedicated Docker network named `milvus`.

```bash
docker-compose -f docker-compose-prod.yml up -d
```

### Step 4.2: Pull the Backend Docker Image

Log in to Docker Hub and pull the pre-built application image.

```bash
docker login
docker pull obiwan04kanobi/mylava-backend:prod
```
### Step 4.3: Run the Backend Container

Run the backend application as a separate container. The -e ENV_FILE=.env.prod flag tells the application to use your production configuration file.

```bash
docker run -d \
  --name mylava-backend-prod \
  --network milvus \
  -e ENV_FILE=.env.prod \
  --env-file ./.env.prod \
  -p 8001:8001 \
  -v "$(pwd)/models:/code/IndicLID/Inference/models" \
  obiwan04kanobi/mylava-backend:prod
```

- ```--network milvus```: Connects the container to the Milvus infrastructure.
- ```-e ENV_FILE=.env.prod```: Tells the application which environment file to load.
- ```--env-file ./.env.prod```: Loads your production configuration.
- ```-v "$(pwd)/models:/code/IndicLID/Inference/models"```: Mounts the locally downloaded models into the container.

5. Verification

To ensure all services are running correctly, you can check the status of the Docker containers:

```bash
# Check the infrastructure services
docker-compose -f docker-compose-prod.yml ps

# Check the backend container
docker ps --filter "name=mylava-backend"

# View logs for the backend container
docker logs mylava-backend -f
```

Your application should now be accessible on http://<your-rhel-server-ip>:8001.

6. Stopping the Services

To stop the application and its infrastructure:

Stop the backend container:
```bash
docker stop mylava-backend && docker rm mylava-backend
```

Stop the infrastructure services:
```bash
docker-compose -f docker-compose-prod.yml down
```
