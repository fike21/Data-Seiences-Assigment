"""Utility functions for the diabetes prediction project."""

import yaml
import os
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from pathlib import Path


def load_config(config_path: str = None) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    if config_path is None:
        # Try to find config relative to project root
        current_dir = Path(__file__).parent.parent
        config_path = current_dir / "config" / "config.yaml"
        if not config_path.exists():
            # Fallback to relative path
            config_path = "config/config.yaml"
    
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config


def map_columns(df: pd.DataFrame, column_mapping: Dict[str, str]) -> pd.DataFrame:
    """Map column names according to configuration."""
    df = df.copy()
    df.rename(columns=column_mapping, inplace=True)
    return df


def create_output_dir(dir_path: str) -> None:
    """Create output directory if it doesn't exist."""
    os.makedirs(dir_path, exist_ok=True)


def save_dataframe(df: pd.DataFrame, filepath: str, **kwargs) -> None:
    """Save dataframe to CSV file."""
    create_output_dir(os.path.dirname(filepath) if os.path.dirname(filepath) else ".")
    df.to_csv(filepath, index=False, **kwargs)
    print(f"✅ Data saved to {filepath}")


def print_section(title: str) -> None:
    """Print a formatted section title."""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80 + "\n")


