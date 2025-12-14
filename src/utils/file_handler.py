# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import json
from typing import Dict, Any
from src.models.schemas import ChatConversation, ContextVectors
import logging

logger = logging.getLogger(__name__)

class FileHandler:
    @staticmethod
    def load_json(file_path: Path) -> Dict[str, Any]:
        """Load JSON file"""
        try:
            # FIX: Change encoding to 'utf-8-sig' to handle the UTF-8 BOM
            with open(file_path, 'r', encoding='utf-8-sig') as f: 
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading JSON from {file_path}: {e}")
            raise
    
    @staticmethod
    def save_json(data: Dict[str, Any], file_path: Path) -> None:
        """Save JSON file"""
        try:
            file_path.parent.mkdir(parents=True, exist_ok=True)
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, default=str)
            logger.info(f"Saved JSON to {file_path}")
        except Exception as e:
            logger.error(f"Error saving JSON to {file_path}: {e}")
            raise
    
    @staticmethod
    def load_chat_conversation(file_path: Path) -> ChatConversation:
        """Load and validate chat conversation"""
        data = FileHandler.load_json(file_path)
        return ChatConversation(**data)
    
    @staticmethod
    def load_context_vectors(file_path: Path) -> ContextVectors:
        """Load and validate context vectors"""
        data = FileHandler.load_json(file_path)
        return ContextVectors(**data)
    
    @staticmethod
    def save_evaluation_result(result: Dict[str, Any], output_dir: Path) -> Path:
        """Save evaluation result"""
        timestamp = result.get('timestamp', '').replace(':', '-').split('.')[0]
        output_file = output_dir / f"evaluation_{timestamp}.json"
        FileHandler.save_json(result, output_file)
        return output_file