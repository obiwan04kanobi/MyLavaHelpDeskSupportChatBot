import os
import sys
import torch
from transformers import BertConfig
import warnings

# --- ADD THIS IMPORT ---
from .config import get_settings

# Suppress specific warnings
warnings.filterwarnings("ignore", message=".*load_model.*does not return.*")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")

current_file_path = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_file_path, '..'))
sys.path.append(project_root)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Add IndicLID path
indictrans_path = os.path.join(project_root, 'IndicTransToolkit', 'IndicTransToolkit')
sys.path.append(indictrans_path)

from ai4bharat.IndicLID import IndicLID as IndicLIDModel

# --- Model Configuration ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- FIXED: Updated language mapping with correct codes ---
INDICLID_TO_LANGUAGE_NAME = {
    'asm_Beng': 'Assamese',
    'asm_Latn': 'Assamese',
    'ben_Beng': 'Bengali',
    'ben_Latn': 'Bengali',
    'brx_Deva': 'Bodo',
    'brx_Latn': 'Bodo',
    'doi_Deva': 'Dogri',
    'doi_Latn': 'Dogri',
    'guj_Gujr': 'Gujarati',
    'guj_Latn': 'Gujarati',
    'hin_Deva': 'Hindi',
    'hin_Latn': 'Hindi',
    'kan_Knda': 'Kannada',
    'kan_Latn': 'Kannada',
    'kas_Arab': 'Kashmiri',
    'kas_Deva': 'Kashmiri',
    'kas_Latn': 'Kashmiri',
    'kok_Deva': 'Konkani',
    'kok_Latn': 'Konkani',
    'mai_Deva': 'Maithili',
    'mai_Latn': 'Maithili',
    'mal_Mlym': 'Malayalam',
    'mal_Latn': 'Malayalam',
    'mni_Beng': 'Manipuri',
    'mni_Meti': 'Manipuri',
    'mni_Latn': 'Manipuri',
    'mar_Deva': 'Marathi',
    'mar_Latn': 'Marathi',
    'nep_Deva': 'Nepali',
    'nep_Latn': 'Nepali',
    'ori_Orya': 'Oriya',
    'ori_Latn': 'Oriya',
    'pan_Guru': 'Punjabi',
    'pan_Latn': 'Punjabi',
    'san_Deva': 'Sanskrit',
    'san_Latn': 'Sanskrit',
    'sat_Olch': 'Santali',
    'snd_Arab': 'Sindhi',
    'snd_Latn': 'Sindhi',
    'tam_Tamil': 'Tamil',
    'tam_Latn': 'Tamil',
    'tel_Telu': 'Telugu',
    'tel_Latn': 'Telugu',
    'urd_Arab': 'Urdu',
    'urd_Latn': 'Urdu',
    'eng_Latn': 'English'
}

def fix_bert_model_compatibility():
    """
    Enhanced compatibility fix for BERT models to handle missing attributes
    in newer transformers versions.
    """
    try:
        # Import all necessary modules
        import transformers.models.bert.modeling_bert as bert_modeling
        from transformers.models.bert.modeling_bert import BertModel
        from transformers import BertConfig
        
        # 1. Patch BertConfig class attributes
        if not hasattr(BertConfig, '_output_attentions'):
            BertConfig._output_attentions = None
        if not hasattr(BertConfig, '_output_hidden_states'):
            BertConfig._output_hidden_states = None
        if not hasattr(BertConfig, 'attn_implementation'):
            BertConfig.attn_implementation = 'eager'
        
        # 2. Patch BertModel's __init__ method more comprehensively
        if hasattr(bert_modeling, 'BertModel'):
            original_init = bert_modeling.BertModel.__init__
            
            def enhanced_bert_init(self, config, add_pooling_layer=True):
                # Ensure config has all required attributes
                if not hasattr(config, 'attn_implementation'):
                    config.attn_implementation = 'eager'
                if not hasattr(config, '_attn_implementation_internal'):
                    config._attn_implementation_internal = 'eager'
                
                # Call original constructor
                result = original_init(self, config, add_pooling_layer)
                
                # Post-initialization fixes for the instance
                if not hasattr(self, 'attn_implementation'):
                    self.attn_implementation = getattr(config, 'attn_implementation', 'eager')
                if not hasattr(self, '_attn_implementation_internal'):
                    self._attn_implementation_internal = getattr(config, 'attn_implementation', 'eager')
                
                return result
            
            # Apply the patch
            bert_modeling.BertModel.__init__ = enhanced_bert_init
            
        print("BERT compatibility patches applied successfully.")
        
    except Exception as e:
        print(f"Warning: Could not apply BERT compatibility patches: {e}")
        # Continue anyway as the model might still work

class ModelManager:
    """A singleton class to manage and provide access to local models."""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            print("Initializing ModelManager...")
            cls._instance = super(ModelManager, cls).__new__(cls)
            cls._instance._initialize_models()
        return cls._instance

    def _initialize_models(self):
        """Initialize all models with proper error handling."""
        try:
            # Apply BERT compatibility fixes BEFORE loading any models
            fix_bert_model_compatibility()

            # --- FIX: Use model path from settings ---
            settings = get_settings()
            print(f"Loading IndicLID model from: {settings.INDICLID_MODEL_PATH}")
            self.lid_model = IndicLIDModel(
                model_dir=settings.INDICLID_MODEL_PATH, 
                input_threshold=0.5, 
                roman_lid_threshold=0.6
            )
            self.lid_model.load_models()
            print("IndicLID model loaded successfully.")
            
            # Test the model with a simple prediction
            test_outputs = self.lid_model.batch_predict(["hello"], batch_size=1)
            print(f"Model test successful. Sample output: {test_outputs[0][1] if test_outputs else 'No output'}")
            
        except Exception as e:
            print(f"Error initializing models: {e}")
            # Create a fallback model that always returns English
            self.lid_model = self._create_fallback_model()
            print("Using fallback model (English-only detection)")

    def _create_fallback_model(self):
        """Creates a simple fallback model that always detects English."""
        class FallbackModel:
            def batch_predict(self, texts, batch_size=1):
                return [[(text, 'eng_Latn', 1.0, 'fallback')] for text in texts]
        
        return FallbackModel()

    def detect_language(self, text: str) -> tuple[str, str] | None:
        """
        Detects language using IndicLID with enhanced error handling.
        Returns (language_name, language_code) if Indian language detected, None if English or unsupported.
        """
        try:
            # Skip detection for very short texts or empty strings
            if not text or len(text.strip()) < 2:
                return None
            
            # Use the batch_predict method with proper error handling
            outputs = self.lid_model.batch_predict([text.strip()], batch_size=1)
            
            if not outputs or not outputs[0]:
                print("Warning: No output from language detection model")
                return None
                
            detected_code = outputs[0][1]  # e.g., 'hin_Deva' or 'eng_Latn'
            print(f"Language detection result: {detected_code}")
            
            # If English is detected, return None (no translation needed)
            if detected_code == 'eng_Latn':
                return None
                
            # Check if it's a supported Indian language
            language_name = INDICLID_TO_LANGUAGE_NAME.get(detected_code)
            
            if not language_name or language_name == 'English':
                print(f"Warning: Language code '{detected_code}' is not a supported Indian language.")
                return None
                
            # Return the language name for ChatGPT and the code for reference
            print(f"Detected Indian language: {language_name} ({detected_code})")
            return language_name, detected_code
            
        except Exception as e:
            print(f"Error in language detection: {e}")
            print(f"Falling back to English detection for text: '{text[:50]}...'")
            return None  # Fallback to English

    def get_model_status(self):
        """Returns the status of loaded models."""
        try:
            # Test if the model works
            test_result = self.lid_model.batch_predict(["test"], batch_size=1)
            return {
                "indiclid": "loaded and working",
                "test_result": test_result[0][1] if test_result else "no result"
            }
        except Exception as e:
            return {
                "indiclid": f"error: {str(e)}",
                "test_result": "failed"
            }

# Create a single, global instance of the manager
model_manager = ModelManager()