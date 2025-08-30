# Dockerfile

# ---- 1. Build Stage ----
# Use a full Python image to get the build tools
FROM python:3.11 AS builder

WORKDIR /code

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git && rm -rf /var/lib/apt/lists/*

# Install python dependencies, creating wheels in the cache
COPY ./app/requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir --upgrade pip -r /code/requirements.txt

# Compile and install fasttext from source
RUN pip install git+https://github.com/facebookresearch/fastText.git


# ---- 2. Final Stage ----
# Start from a clean, lightweight slim image
FROM python:3.11-slim

WORKDIR /code

# Copy only the installed packages from the build stage
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy your application code
COPY ./app /code/app

# Copy ONLY the necessary inference code from IndicLID
COPY ./IndicLID/Inference /code/IndicLID/Inference

# Install the IndicLID library from the copied source
RUN pip install --no-deps /code/IndicLID/Inference

# Expose the port your application will run on
EXPOSE 8001

# Define the command to run your app with Gunicorn
CMD ["gunicorn", "-w", "4", "-k", "uvicorn.workers.UvicornWorker", "app.main:app", "--bind", "0.0.0.0:8001"]