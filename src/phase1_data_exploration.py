"""
Phase 1: Data Collection & Understanding
Performs initial data exploration and identifies data quality issues.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple
import warnings
import os
from pathlib import Path
warnings.filterwarnings('ignore')

from src.utils import print_section, save_dataframe, map_columns, load_config


class DataExplorer:
    """Class for initial data exploration and assessment."""
    
    def __init__(self, config: Dict = None):
        """Initialize with configuration."""
        if config is None:
            config = load_config()
        self.config = config
        self.data = None
        self.assessment_report = {}
        
    def load_data(self, filepath: str = None) -> pd.DataFrame:
        """Load the diabetes dataset."""
        if filepath is None:
            filepath = self.config['data']['input_file']
            # Handle relative paths
            if not os.path.exists(filepath):
                # Try from project root
                project_root = Path(__file__).parent.parent
                alt_path = project_root / filepath
                if alt_path.exists():
                    filepath = str(alt_path)
                elif os.path.exists("../Diabetes_Prediction_Project/diabetes.csv"):
                    filepath = "../Diabetes_Prediction_Project/diabetes.csv"
        
        print_section("Loading Data")
        self.data = pd.read_csv(filepath)
        print(f"✅ Dataset loaded: {self.data.shape[0]} rows, {self.data.shape[1]} columns")
        print(f"📁 File: {filepath}")
        
        # Map columns if needed
        if 'column_mapping' in self.config['data']:
            self.data = map_columns(self.data, self.config['data']['column_mapping'])
            print("✅ Column names mapped to standard format")
        
        return self.data
    
    def basic_info(self) -> Dict:
        """Display basic information about the dataset."""
        print_section("Basic Dataset Information")
        
        info = {
            'shape': self.data.shape,
            'columns': list(self.data.columns),
            'dtypes': self.data.dtypes.to_dict(),
            'memory_usage': self.data.memory_usage(deep=True).sum() / 1024**2  # MB
        }
        
        print(f"Dataset Shape: {info['shape'][0]} rows × {info['shape'][1]} columns")
        print(f"Memory Usage: {info['memory_usage']:.2f} MB")
        print("\nColumn Names and Data Types:")
        print(self.data.dtypes)
        
        self.assessment_report['basic_info'] = info
        return info
    
    def display_head_tail(self, n: int = 5):
        """Display first and last n rows."""
        print_section(f"First {n} Rows")
        print(self.data.head(n))
        print(f"\nLast {n} Rows")
        print(self.data.tail(n))
    
    def missing_values_analysis(self) -> Dict:
        """Analyze missing values (including zeros where impossible)."""
        print_section("Missing Values Analysis")
        
        # Standard missing values (NaN)
        missing_nan = self.data.isnull().sum()
        missing_pct = (missing_nan / len(self.data)) * 100
        
        print("Missing Values (NaN):")
        missing_df = pd.DataFrame({
            'Missing Count': missing_nan,
            'Percentage': missing_pct
        })
        print(missing_df[missing_df['Missing Count'] > 0])
        
        # Impossible zeros analysis
        zero_impossible = self.config['data'].get('zero_impossible_features', [])
        zero_analysis = {}
        
        print("\n\nImpossible Zeros Analysis (Biological Impossibilities):")
        for col in zero_impossible:
            if col in self.data.columns:
                zero_count = (self.data[col] == 0).sum()
                zero_pct = (zero_count / len(self.data)) * 100
                zero_analysis[col] = {
                    'count': int(zero_count),
                    'percentage': float(zero_pct)
                }
                print(f"  {col}: {zero_count} zeros ({zero_pct:.2f}%)")
        
        analysis = {
            'missing_nan': missing_df.to_dict(),
            'impossible_zeros': zero_analysis,
            'total_missing_values': int(missing_nan.sum())
        }
        
        self.assessment_report['missing_values'] = analysis
        return analysis
    
    def data_type_inconsistencies(self) -> Dict:
        """Check for data type inconsistencies."""
        print_section("Data Type Consistency Check")
        
        inconsistencies = {}
        
        # Check numeric columns for string values
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            non_numeric = pd.to_numeric(self.data[col], errors='coerce').isna().sum()
            if non_numeric > 0:
                inconsistencies[col] = {
                    'non_numeric_count': int(non_numeric),
                    'type': 'mixed_types'
                }
        
        if inconsistencies:
            print("⚠️  Data type inconsistencies found:")
            for col, info in inconsistencies.items():
                print(f"  {col}: {info['non_numeric_count']} non-numeric values")
        else:
            print("✅ No data type inconsistencies detected")
        
        self.assessment_report['type_inconsistencies'] = inconsistencies
        return inconsistencies
    
    def statistical_summary(self):
        """Display statistical summary of the dataset."""
        print_section("Statistical Summary")
        print(self.data.describe())
        
        # Store summary statistics
        self.assessment_report['statistics'] = self.data.describe().to_dict()
    
    def target_distribution(self):
        """Analyze target variable distribution."""
        print_section("Target Variable Distribution")
        
        target_col = self.config['data']['target_column']
        if target_col in self.data.columns:
            distribution = self.data[target_col].value_counts()
            percentages = self.data[target_col].value_counts(normalize=True) * 100
            
            print("Class Distribution:")
            for class_val in distribution.index:
                print(f"  Class {class_val}: {distribution[class_val]} ({percentages[class_val]:.2f}%)")
            
            # Calculate imbalance ratio
            class_counts = distribution.values
            if len(class_counts) == 2:
                imbalance_ratio = max(class_counts) / min(class_counts)
                print(f"\nImbalance Ratio: {imbalance_ratio:.2f}:1")
                
                self.assessment_report['target_distribution'] = {
                    'distribution': distribution.to_dict(),
                    'percentages': percentages.to_dict(),
                    'imbalance_ratio': float(imbalance_ratio)
                }
    
    def correlation_analysis(self):
        """Analyze feature correlations."""
        print_section("Feature Correlation Analysis")
        
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        corr_matrix = self.data[numeric_cols].corr()
        
        print("Correlation Matrix:")
        print(corr_matrix)
        
        # Find high correlations
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) > 0.7:  # Threshold for high correlation
                    high_corr_pairs.append({
                        'feature1': corr_matrix.columns[i],
                        'feature2': corr_matrix.columns[j],
                        'correlation': float(corr_val)
                    })
        
        if high_corr_pairs:
            print("\n⚠️  High Correlation Pairs (>0.7):")
            for pair in high_corr_pairs:
                print(f"  {pair['feature1']} <-> {pair['feature2']}: {pair['correlation']:.3f}")
        else:
            print("\n✅ No extremely high correlations detected")
        
        self.assessment_report['correlations'] = {
            'matrix': corr_matrix.to_dict(),
            'high_correlation_pairs': high_corr_pairs
        }
        
        return corr_matrix
    
    def visualize_missing_values(self, save_path: str = None):
        """Visualize missing values using missingno."""
        try:
            import missingno as msno
            
            print_section("Missing Values Visualization")
            
            # Prepare data for visualization (convert impossible zeros to NaN)
            viz_data = self.data.copy()
            zero_impossible = self.config['data'].get('zero_impossible_features', [])
            for col in zero_impossible:
                if col in viz_data.columns:
                    viz_data[col] = viz_data[col].replace(0, np.nan)
            
            # Matrix plot
            plt.figure(figsize=(12, 6))
            msno.matrix(viz_data)
            plt.title("Missing Values Matrix")
            if save_path:
                plt.savefig(f"{save_path}/missing_matrix.png", dpi=300, bbox_inches='tight')
                print(f"✅ Saved to {save_path}/missing_matrix.png")
            plt.show()
            
            # Bar plot
            plt.figure(figsize=(10, 6))
            msno.bar(viz_data)
            plt.title("Missing Values Bar Chart")
            if save_path:
                plt.savefig(f"{save_path}/missing_bar.png", dpi=300, bbox_inches='tight')
                print(f"✅ Saved to {save_path}/missing_bar.png")
            plt.show()
            
            # Heatmap
            plt.figure(figsize=(10, 6))
            msno.heatmap(viz_data)
            plt.title("Missing Values Correlation Heatmap")
            if save_path:
                plt.savefig(f"{save_path}/missing_heatmap.png", dpi=300, bbox_inches='tight')
                print(f"✅ Saved to {save_path}/missing_heatmap.png")
            plt.show()
            
        except ImportError:
            print("⚠️  missingno library not available. Install with: pip install missingno")
    
    def generate_assessment_report(self, save_path: str = None) -> Dict:
        """Generate comprehensive assessment report."""
        print_section("Generating Assessment Report")
        
        report = {
            'dataset_info': self.assessment_report.get('basic_info', {}),
            'missing_values': self.assessment_report.get('missing_values', {}),
            'type_inconsistencies': self.assessment_report.get('type_inconsistencies', {}),
            'target_distribution': self.assessment_report.get('target_distribution', {}),
            'summary_statistics': self.assessment_report.get('statistics', {}),
            'correlations': self.assessment_report.get('correlations', {})
        }
        
        if save_path:
            import json
            with open(f"{save_path}/initial_assessment_report.json", 'w') as f:
                json.dump(report, f, indent=4, default=str)
            print(f"✅ Report saved to {save_path}/initial_assessment_report.json")
        
        return report
    
    def run_full_exploration(self, save_reports: bool = True) -> pd.DataFrame:
        """Run complete data exploration pipeline."""
        print_section("PHASE 1: DATA COLLECTION & UNDERSTANDING")
        
        # Load data
        self.load_data()
        
        # Run all analyses
        self.basic_info()
        self.display_head_tail()
        self.missing_values_analysis()
        self.data_type_inconsistencies()
        self.statistical_summary()
        self.target_distribution()
        self.correlation_analysis()
        
        # Visualizations
        reports_dir = self.config.get('output', {}).get('reports_dir', 'reports')
        if save_reports:
            self.visualize_missing_values(reports_dir)
        
        # Generate report
        if save_reports:
            self.generate_assessment_report(reports_dir)
        
        print("\n✅ Phase 1 Complete: Initial Data Assessment")
        return self.data


