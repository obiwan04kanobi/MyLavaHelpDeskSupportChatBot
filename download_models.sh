#!/bin/bash
# download_models.sh

# This script downloads and extracts the IndicLID models into a local 'models' directory.
# This 'models' directory will be mounted into the Docker container.

# Create the target directory
echo "Creating ./models directory..."
mkdir -p models
cd models

# Download the model files
echo "Downloading models..."
wget https://github.com/AI4Bharat/IndicLID/releases/download/v1.0/indiclid-bert.zip
wget https://github.com/AI4Bharat/IndicLID/releases/download/v1.0/indiclid-ftn.zip
wget https://github.com/AI4Bharat/IndicLID/releases/download/v1.0/indiclid-ftr.zip

# Unzip the files
echo "Extracting models..."
unzip indiclid-bert.zip
unzip indiclid-ftn.zip
unzip indiclid-ftr.zip

# Clean up zip files
echo "Cleaning up..."
rm indiclid-bert.zip
rm indiclid-ftn.zip
rm indiclid-ftr.zip

echo "✅ Models are downloaded and extracted in the './models' directory."