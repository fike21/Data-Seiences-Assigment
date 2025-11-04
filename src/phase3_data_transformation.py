"""
Phase 3: Data Transformation
Feature engineering, encoding, and scaling.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder
from typing import Dict, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

from src.utils import print_section, save_dataframe, load_config


class DataTransformer:
    """Class for transforming diabetes dataset."""
    
    def __init__(self, data: pd.DataFrame, config: Dict = None):
        """Initialize with data and configuration."""
        if config is None:
            config = load_config()
        self.config = config
        self.data = data.copy()
        self.scalers = {}
        self.encoders = {}
        self.transformation_log = []
        
    def create_age_groups(self):
        """Create age groups (young, middle-aged, senior, elderly)."""
        if not self.config['preprocessing'].get('create_age_groups', False):
            return self.data
        
        print_section("Creating Age Groups")
        
        age_bins = self.config['preprocessing'].get('age_group_bins', [0, 30, 50, 70, 100])
        age_labels = self.config['preprocessing'].get('age_group_labels', 
                                                      ["young", "middle-aged", "senior", "elderly"])
        
        self.data['Age_Group'] = pd.cut(self.data['Age'], 
                                        bins=age_bins, 
                                        labels=age_labels,
                                        include_lowest=True)
        
        print(f"Age groups created: {self.data['Age_Group'].value_counts().to_dict()}")
        
        self.transformation_log.append({
            'step': 'age_groups',
            'bins': age_bins,
            'labels': age_labels,
            'distribution': self.data['Age_Group'].value_counts().to_dict()
        })
        
        return self.data
    
    def create_bmi_categories(self):
        """Create BMI categories (underweight, normal, overweight, obese)."""
        if not self.config['preprocessing'].get('create_bmi_categories', False):
            return self.data
        
        print_section("Creating BMI Categories")
        
        bmi_bins = self.config['preprocessing'].get('bmi_bins', [0, 18.5, 25, 30, 100])
        bmi_labels = self.config['preprocessing'].get('bmi_labels', 
                                                      ["underweight", "normal", "overweight", "obese"])
        
        self.data['BMI_Category'] = pd.cut(self.data['BMI'], 
                                           bins=bmi_bins, 
                                           labels=bmi_labels,
                                           include_lowest=True)
        
        print(f"BMI categories created: {self.data['BMI_Category'].value_counts().to_dict()}")
        
        self.transformation_log.append({
            'step': 'bmi_categories',
            'bins': bmi_bins,
            'labels': bmi_labels,
            'distribution': self.data['BMI_Category'].value_counts().to_dict()
        })
        
        return self.data
    
    def create_glucose_categories(self):
        """Create glucose level categories."""
        if not self.config['preprocessing'].get('create_glucose_categories', False):
            return self.data
        
        print_section("Creating Glucose Categories")
        
        glucose_bins = self.config['preprocessing'].get('glucose_bins', [0, 100, 140, 200, 500])
        glucose_labels = self.config['preprocessing'].get('glucose_labels', 
                                                         ["normal", "prediabetic", "diabetic", "severe"])
        
        self.data['Glucose_Category'] = pd.cut(self.data['Glucose'], 
                                               bins=glucose_bins, 
                                               labels=glucose_labels,
                                               include_lowest=True)
        
        print(f"Glucose categories created: {self.data['Glucose_Category'].value_counts().to_dict()}")
        
        self.transformation_log.append({
            'step': 'glucose_categories',
            'bins': glucose_bins,
            'labels': glucose_labels,
            'distribution': self.data['Glucose_Category'].value_counts().to_dict()
        })
        
        return self.data
    
    def apply_label_encoding(self):
        """Apply label encoding to ordinal categorical features."""
        print_section("Label Encoding")
        
        # Get categorical columns (excluding target)
        categorical_cols = self.data.select_dtypes(include=['category', 'object']).columns
        target_col = self.config['data'].get('target_column', 'Class')
        if target_col in categorical_cols:
            categorical_cols = categorical_cols.drop(target_col)
        
        for col in categorical_cols:
            if self.data[col].dtype == 'category' or self.data[col].dtype == 'object':
                le = LabelEncoder()
                self.data[col + '_encoded'] = le.fit_transform(self.data[col].astype(str))
                self.encoders[col] = le
                
                print(f"  {col}: Encoded")
                print(f"    Mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")
        
        self.transformation_log.append({
            'step': 'label_encoding',
            'encoded_columns': list(categorical_cols)
        })
        
        return self.data
    
    def apply_onehot_encoding(self, columns: Optional[list] = None):
        """Apply one-hot encoding to nominal categorical features."""
        print_section("One-Hot Encoding")
        
        if columns is None:
            # For this project, we'll use label encoding as default
            # One-hot can be applied if needed
            categorical_cols = self.data.select_dtypes(include=['category', 'object']).columns
            target_col = self.config['data'].get('target_column', 'Class')
            if target_col in categorical_cols:
                categorical_cols = categorical_cols.drop(target_col)
            columns = list(categorical_cols)
        
        for col in columns:
            if col in self.data.columns:
                dummies = pd.get_dummies(self.data[col], prefix=col, drop_first=True)
                self.data = pd.concat([self.data, dummies], axis=1)
                print(f"  {col}: One-hot encoded into {len(dummies.columns)} columns")
        
        self.transformation_log.append({
            'step': 'onehot_encoding',
            'encoded_columns': columns
        })
        
        return self.data
    
    def compare_scalers(self, numeric_cols: list) -> Dict:
        """Compare StandardScaler vs MinMaxScaler."""
        print_section("Scaler Comparison: StandardScaler vs MinMaxScaler")
        
        comparison_data = self.data[numeric_cols].copy()
        
        # StandardScaler
        std_scaler = StandardScaler()
        std_scaled = std_scaler.fit_transform(comparison_data)
        
        # MinMaxScaler
        minmax_scaler = MinMaxScaler()
        minmax_scaled = minmax_scaler.fit_transform(comparison_data)
        
        # RobustScaler (bonus)
        robust_scaler = RobustScaler()
        robust_scaled = robust_scaler.fit_transform(comparison_data)
        
        comparison = {
            'StandardScaler': {
                'mean': np.mean(std_scaled, axis=0).tolist(),
                'std': np.std(std_scaled, axis=0).tolist(),
                'min': np.min(std_scaled, axis=0).tolist(),
                'max': np.max(std_scaled, axis=0).tolist(),
                'description': 'Normalizes to mean=0, std=1. Robust to outliers.'
            },
            'MinMaxScaler': {
                'mean': np.mean(minmax_scaled, axis=0).tolist(),
                'std': np.std(minmax_scaled, axis=0).tolist(),
                'min': np.min(minmax_scaled, axis=0).tolist(),
                'max': np.max(minmax_scaled, axis=0).tolist(),
                'description': 'Scales to range [0,1]. Sensitive to outliers.'
            },
            'RobustScaler': {
                'mean': np.mean(robust_scaled, axis=0).tolist(),
                'std': np.std(robust_scaled, axis=0).tolist(),
                'min': np.min(robust_scaled, axis=0).tolist(),
                'max': np.max(robust_scaled, axis=0).tolist(),
                'description': 'Uses median and IQR. Most robust to outliers.'
            }
        }
        
        print("Comparison Summary:")
        print(f"\nStandardScaler:")
        print(f"  Mean: ~0, Std: ~1")
        print(f"  Range: [{np.min(std_scaled):.2f}, {np.max(std_scaled):.2f}]")
        print(f"  Best for: Features with normal distribution")
        
        print(f"\nMinMaxScaler:")
        print(f"  Mean: varies, Std: varies")
        print(f"  Range: [0, 1]")
        print(f"  Best for: Neural networks, when bounds are important")
        
        print(f"\nRobustScaler:")
        print(f"  Uses median and IQR")
        print(f"  Best for: Data with outliers")
        
        self.transformation_log.append({
            'step': 'scaler_comparison',
            'comparison': comparison
        })
        
        return comparison
    
    def apply_scaling(self, method: Optional[str] = None):
        """Apply scaling to numerical features."""
        print_section("Applying Feature Scaling")
        
        if method is None:
            method = self.config['preprocessing'].get('scaling_method', 'standard')
        
        # Get numerical columns (excluding target)
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        target_col = self.config['data'].get('target_column', 'Class')
        if target_col in numeric_cols:
            numeric_cols = numeric_cols.drop(target_col)
        
        # Remove encoded categorical columns from scaling
        encoded_cols = [col for col in numeric_cols if '_encoded' in col]
        numeric_cols = numeric_cols.drop(encoded_cols, errors='ignore')
        
        # Compare scalers if configured
        if self.config['preprocessing'].get('scaler_comparison', False):
            self.compare_scalers(list(numeric_cols))
        
        # Apply chosen scaler
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        else:
            scaler = StandardScaler()
        
        # Fit and transform
        self.data[numeric_cols] = scaler.fit_transform(self.data[numeric_cols])
        self.scalers['numerical'] = scaler
        self.scalers['method'] = method
        self.scalers['columns'] = list(numeric_cols)
        
        print(f"✅ Applied {method.capitalize()}Scaler to {len(numeric_cols)} numerical features")
        print(f"   Scaled columns: {list(numeric_cols)}")
        
        self.transformation_log.append({
            'step': 'scaling',
            'method': method,
            'scaled_columns': list(numeric_cols)
        })
        
        return self.data
    
    def run_transformation_pipeline(self, save_processed: bool = True) -> pd.DataFrame:
        """Run complete data transformation pipeline."""
        print_section("PHASE 3: DATA TRANSFORMATION")
        
        print(f"Initial shape: {self.data.shape}")
        
        # Step 1: Feature Engineering
        self.create_age_groups()
        self.create_bmi_categories()
        self.create_glucose_categories()
        
        # Step 2: Encoding
        encoding_method = self.config['preprocessing'].get('encoding_method', 'label')
        if encoding_method == 'label':
            self.apply_label_encoding()
        elif encoding_method == 'onehot':
            categorical_cols = self.data.select_dtypes(include=['category', 'object']).columns
            target_col = self.config['data'].get('target_column', 'Class')
            if target_col in categorical_cols:
                categorical_cols = categorical_cols.drop(target_col)
            self.apply_onehot_encoding(list(categorical_cols))
        
        # Step 3: Scaling
        self.apply_scaling()
        
        print(f"\nFinal shape: {self.data.shape}")
        print("✅ Phase 3 Complete: Data Transformation")
        
        # Save processed data
        if save_processed:
            output_path = f"{self.config['data']['output_dir']}/diabetes_transformed.csv"
            save_dataframe(self.data, output_path)
        
        return self.data
    
    def get_transformation_log(self) -> list:
        """Get transformation operations log."""
        return self.transformation_log
    
    def get_scalers(self) -> Dict:
        """Get fitted scaler objects."""
        return self.scalers
    
    def get_encoders(self) -> Dict:
        """Get fitted encoder objects."""
        return self.encoders
